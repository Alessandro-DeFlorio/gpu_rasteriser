"""Why the prototype's gradient differs from tetvox's at a few thousand vertices (env `tetvox-dev`).

Hypothesis: the difference comes only from voxels whose mixture is almost zero. There the
derivative of -log(mixture) is ~1/mixture, so the result depends on the last bits of the
barycentrics (snapped in tetvox, unsnapped float32 in the prototype) and on the evidence floor.

Checks:
 1. GPU kernels against tetvox's CPU ops on identical float32 inputs (same snapped geometry).
 2. Prototype against tetvox with the low-mixture voxels removed from the mask, at several
    thresholds. Agreement everywhere once they are removed confirms the hypothesis.
 3. The prototype's voxel coverage (its count-coverage op) against tetvox's ownership.
"""

import ctypes

import bench_cpu
import bench_gpu
import inputs
import numpy as np
import torch

import tetvox

# Half-width of the cube that must be fully owned by tetvox for a voxel to count as interior.
INTERIOR_MARGIN = 2


def report(name: str, a: np.ndarray, b: np.ndarray) -> None:
    rel = np.linalg.norm(a - b) / np.linalg.norm(b)
    cos = (a * b).sum() / np.linalg.norm(a) / np.linalg.norm(b)
    print(
        f"    {name:<34} rel L2 {rel:9.3e}   cosine {cos:+.9f}   max abs {np.abs(a - b).max():9.3e}"
    )


def main() -> None:
    raw = inputs.load()
    data = bench_gpu.Data(None)
    proto = bench_gpu.Proto(data)
    tv = bench_gpu.Tetvox(data, fastmath=False)
    tv.dense()

    print("1. GPU kernels against tetvox CPU ops (float32 inputs, double accumulation, C++ cost)")
    cpu = bench_cpu.Route(raw, np.float32, "native")
    for stage in cpu.stages().values():
        stage()
    print(f"    CPU cost {cpu.cost_value:.6f}")
    routes = {f"reduced/{n}": tv.reduced_stages(n) for n in ("f32_f32", "f32_f64", "f64_f64")}
    routes |= {f"generic/{a}": tv.generic_stages(a) for a in ("f32", "f64")}
    for name, stages in routes.items():
        cost, grad = tv.route(stages)()
        report(
            f"{name} (cost {cost - cpu.cost_value:+.3f})",
            grad.cpu().numpy().astype(np.float64),
            cpu.grad.astype(np.float64),
        )
    same_ids = np.array_equal(tv.ids.cpu().numpy(), cpu.ids)
    same_bary = np.array_equal(tv.bary.cpu().numpy(), cpu.bary)
    print(f"    raster identical on CPU and GPU: ids {same_ids}, bary {same_bary}")

    print("\n2. Prototype against tetvox reduced/f64_f64, low-mixture voxels masked out")
    tv.route(tv.generic_stages("f64"))()
    mixture = (data.likelihoods * tv.field).sum(dim=-1)
    active = (tv.ids >= 0) & (data.mask != 0)
    full_mask = data.mask.clone()
    print(
        f"    active voxels {int(active.sum()):,}; mixture below 1e-7: "
        f"{int((active & (mixture < 1e-7)).sum()):,}, below 1e-4: "
        f"{int((active & (mixture < 1e-4)).sum()):,}, below 1e-2: "
        f"{int((active & (mixture < 1e-2)).sum()):,}"
    )
    for threshold in (0.0, 1e-6, 1e-4, 1e-3, 1e-2):
        data.mask.copy_(full_mask * (mixture >= threshold))
        torch.cuda.synchronize()
        proto_cost, proto_grad = proto.evaluate()
        proto_grad = proto_grad.cpu().numpy().astype(np.float64)
        cost, grad = tv.route(tv.reduced_stages("f64_f64"))()
        kept = int(((tv.ids >= 0) & (data.mask != 0)).sum())
        report(
            f"mixture >= {threshold:g} ({kept:,} voxels)",
            proto_grad,
            grad.cpu().numpy().astype(np.float64),
        )
        print(
            f"        cost: prototype {proto_cost:.3f}, tetvox {cost:.3f}, "
            f"relative difference {(proto_cost - cost) / cost:+.2e}"
        )

    data.mask.copy_(full_mask)
    coverage(data, proto, tv)


def coverage(data: bench_gpu.Data, proto: bench_gpu.Proto, tv: bench_gpu.Tetvox) -> None:
    print("\n3. Prototype coverage against tetvox ownership")
    p, s = ctypes.c_void_p, ctypes.c_size_t
    count_coverage = proto.lib.rasterize_tetrahedra_csr_f32_i32
    count_coverage.argtypes = [p, s, p, p, s, p, ctypes.c_int, p, p, p, p, p, p, p]
    count = torch.zeros(data.num_samples, dtype=torch.int32, device=bench_gpu.DEVICE)
    torch.cuda.synchronize()
    with torch.cuda.stream(proto.stream):
        offsets, items = proto.build_cells()
        status = count_coverage(
            bench_gpu.ptr(data.simplices),
            data.num_simplices,
            bench_gpu.ptr(data.positions),
            bench_gpu.ptr(proto.quantized),
            data.num_vertices,
            bench_gpu.ptr(data.alphas),
            data.num_channels,
            proto.image_size_h,
            proto.cell_size_h,
            offsets,
            items,
            bench_gpu.ptr(count),
            bench_gpu.ptr(proto.error),
            proto.stream.cuda_stream,
        )
    proto.stream.synchronize()
    assert status == 0 and int(proto.error.item()) == 0
    count = count.view(data.shape)
    claims = tetvox.count_claims(tv.setup, data.shape)
    owned = tv.ids >= 0
    width = 2 * INTERIOR_MARGIN + 1
    interior = (
        torch.nn.functional.avg_pool3d(owned[None, None].float(), width, 1, INTERIOR_MARGIN)[0, 0]
        == 1
    )
    holes = owned & (count == 0)
    print(f"    tetvox claims per voxel (0, 1, ...): {torch.bincount(claims.reshape(-1)).tolist()}")
    print(
        f"    prototype covers per voxel (0, 1, ...): {torch.bincount(count.reshape(-1)).tolist()}"
    )
    print(
        f"    owned by tetvox, uncovered by the prototype: {int(holes.sum())}; of these with a "
        f"fully owned {width}^3 neighbourhood: {int((holes & interior).sum())}, and inside the "
        f"image mask: {int((holes & interior & (data.mask != 0)).sum())}"
    )
    print(f"    covered by the prototype, unowned by tetvox: {int((~owned & (count > 0)).sum())}")


if __name__ == "__main__":
    main()
