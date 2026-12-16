"""Which gradient is closer to the truth: the prototype's or tetvox's? (env `tetvox-dev`)

The arbiter is an independent float64 evaluation on the GPU with torch: unsnapped geometry,
exact barycentrics from a 3x3 solve per voxel, the closed-form gradient, and float64 scatter.
It takes voxel ownership from tetvox (the two rasterisers disagree on about a hundred voxels).

Cases: the real 7-class data; the same with low-mixture voxels masked out (there the gradient
is ~1/mixture and every implementation's last bits matter); the synthetic 44-class data.
"""

import bench_gpu
import inputs
import torch

CHUNK = 400_000


def exact(data: bench_gpu.Data, ids: torch.Tensor) -> tuple[float, torch.Tensor]:
    """Cost and (N, 3) gradient in float64 from the float32 inputs, unsnapped."""
    f64 = torch.float64
    positions = data.positions.to(f64)
    grad = torch.zeros_like(positions)
    cost = torch.zeros((), dtype=f64, device=positions.device)
    active = ((ids >= 0) & (data.mask != 0)).reshape(-1).nonzero()[:, 0]
    strides = torch.tensor([data.shape[1] * data.shape[2], data.shape[2], 1], device=ids.device)
    flat_ids = ids.reshape(-1)
    likelihoods = data.likelihoods.reshape(-1, data.num_channels)
    for start in range(0, active.numel(), CHUNK):
        voxel = active[start : start + CHUNK]
        corners = data.simplices[flat_ids[voxel].long()].long()  # (n, 4)
        v = positions[corners]  # (n, 4, 3)
        x = torch.stack(
            [(voxel // s) % n for s, n in zip(strides, data.shape, strict=True)], dim=1
        ).to(f64)
        edges = (v[:, 1:] - v[:, :1]).transpose(1, 2)  # columns are the edges
        inverse = torch.linalg.inv(edges)  # rows are the gradients of pi_1..pi_3
        pi = torch.einsum("nmd,nd->nm", inverse, x - v[:, 0])
        pi = torch.cat([1 - pi.sum(dim=1, keepdim=True), pi], dim=1)
        corner = torch.einsum(
            "nc,njc->nj", likelihoods[voxel].to(f64), data.alphas[corners].to(f64)
        )
        mixture = (pi * corner).sum(dim=1) + inputs.EVIDENCE_FLOOR
        cost -= torch.log(mixture).sum()
        slope = torch.einsum(
            "nm,nmd->nd", (corner[:, 1:] - corner[:, :1]) / mixture[:, None], inverse
        )
        contribution = pi[:, :, None] * slope[:, None, :]  # (n, 4, 3)
        grad.index_add_(0, corners.reshape(-1), contribution.reshape(-1, 3))
    return float(cost), grad


def report(name: str, cost: float, grad: torch.Tensor, ref_cost: float, ref: torch.Tensor) -> None:
    g = grad.to(torch.float64)
    rel = float(torch.linalg.norm(g - ref) / torch.linalg.norm(ref))
    cos = float((g * ref).sum() / torch.linalg.norm(g) / torch.linalg.norm(ref))
    per_vertex = torch.linalg.norm(g - ref, dim=1) / (
        torch.linalg.norm(ref, dim=1) + 1e-3 * ref.abs().max()
    )
    print(
        f"    {name:<22} cost {(cost - ref_cost) / ref_cost:+.2e}   grad rel L2 {rel:9.3e}   "
        f"cosine {cos:+.8f}   max abs {float((g - ref).abs().max()):9.3e}   "
        f"vertices off by >1%: {int((per_vertex > 1e-2).sum()):,}"
    )


def case(title: str, channels: int | None, mixture_floor: float) -> None:
    data = bench_gpu.Data(channels)
    proto = bench_gpu.Proto(data)
    tv = bench_gpu.Tetvox(data, fastmath=False)
    tv.raster()
    if mixture_floor > 0:
        tv.dense()
        tv.route(tv.generic_stages("f64"))()
        mixture = (data.likelihoods * tv.field).sum(dim=-1)
        data.mask *= mixture >= mixture_floor
        tv.field = tv.grad_field = None
    ref_cost, ref = exact(data, tv.ids)
    print(
        f"\n{title}: exact cost {ref_cost:.3f}, gradient norm {float(torch.linalg.norm(ref)):.4g}"
    )
    cost, grad = proto.evaluate()
    report("proto (meshing_cu)", cost, grad, ref_cost, ref)
    for name in ("f32_f32", "f32_f64", "f64_f64"):
        cost, grad = tv.route(tv.reduced_stages(name))()
        report(f"tetvox reduced/{name}", cost, grad, ref_cost, ref)
    del data, proto, tv
    torch.cuda.empty_cache()


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    case("real data, 7 classes, full mask", None, 0.0)
    case("real data, 7 classes, mixture >= 1e-2 only", None, 1e-2)
    case("synthetic likelihoods, 44 classes", 44, 0.0)


if __name__ == "__main__":
    main()
