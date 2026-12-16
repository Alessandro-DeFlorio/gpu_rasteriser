"""GPU benchmark of the SAMSEG data term (cost and vertex-position gradient), env `tetvox-dev`.

Contenders, all float32 in and out, all on the same image-space mesh:
  proto          meshing_cu's prebuilt libsimplex_counts.so: cell lists + fused per-voxel kernel
  generic/<a>    tetvox setup + rasterize, then interpolate -> cost -> vjp_bary -> moments ->
                 vertex_grad kernels with arithmetic <a> (f32: float sums and float atomics for
                 the moments; f64: ADR 0015 widening and double atomics)
  generic/torch  as generic/f64 but the cost written with torch tensor ops
  reduced/<a>_<s>  tetvox setup + rasterize, then one reduced kernel -> vertex_grad

Usage: python bench_gpu.py [--channels 44] [--fastmath] [--reps 50]
`--channels 44` swaps the real 7-class data for the atlas's 44 classes with a synthetic
likelihood tensor (timing only).
"""

import argparse
import ctypes
import json
import time
from collections.abc import Callable
from pathlib import Path

import inputs
import numpy as np
import torch

import tetvox

PROTO_LIB = Path.home() / "git" / "samseg_standalone" / "meshing_cu" / "libsimplex_counts.so"
DEVICE = torch.device("cuda:0")
# Warm-up before any timing, as in benchmarks/k3_launchers.cu: the laptop GPU idles at a low clock.
WARM_UP_SECONDS = 1.5
# GPURasteriser's defaults.
PROTO_CELL = (4, 4, 4)
PROTO_ITEMS_CAP = 10_000_000

Evaluate = Callable[[], tuple[float, torch.Tensor]]
p = ctypes.c_void_p


def ptr(t: torch.Tensor) -> int:
    return t.data_ptr()


def sync() -> None:
    torch.cuda.synchronize(DEVICE)


class Data:
    """Device copies of the inputs, shared by every contender."""

    def __init__(self, channels: int | None) -> None:
        raw = inputs.load()
        alphas, likelihoods = raw.alphas, raw.likelihoods
        if channels is not None:
            atlas = np.load(inputs.SOURCE / "atlas" / "atlas_level2.npz")
            alphas = atlas["alphas"][:, :channels]
            rng = np.random.default_rng(0)
            likelihoods = rng.random((*raw.mask.shape, channels), dtype=np.float32)
            likelihoods[~raw.mask] = 0
        self.shape = raw.mask.shape
        self.num_samples = int(np.prod(self.shape))
        self.num_channels = alphas.shape[1]
        self.num_vertices = raw.positions.shape[0]
        self.num_simplices = raw.simplices.shape[0]
        f32 = dict(dtype=torch.float32, device=DEVICE)
        self.positions = torch.tensor(raw.positions, **f32)
        self.simplices = torch.tensor(raw.simplices, device=DEVICE)
        self.alphas = torch.tensor(alphas, **f32)
        self.likelihoods = torch.tensor(likelihoods, **f32)
        self.mask = torch.tensor(raw.mask, dtype=torch.uint8, device=DEVICE)


class Proto:
    """The data-term part of GPURasteriser._compute_from_deformation_field (no affine, no prior)."""

    def __init__(self, data: Data) -> None:
        self.data = data
        lib = ctypes.CDLL(str(PROTO_LIB))
        self.lib = lib
        s = ctypes.c_size_t
        lib.csr_int32_t_create.argtypes = [ctypes.POINTER(p)]
        lib.csr_int32_t_build_offsets.argtypes = [p, p, s, ctypes.POINTER(p), p]
        lib.csr_int32_t_get_items.argtypes = [p, ctypes.POINTER(p), ctypes.POINTER(s)]
        lib.csr_int32_t_ensure_items_capacity.argtypes = [p, s, p]
        lib.csr_int32_t_get_total_async.argtypes = [p, s, ctypes.POINTER(ctypes.c_int32), p]
        lib.count_tetrahedra_per_cell_f32_i32.argtypes = [p, s, p, s, p, p, p, p, p]
        lib.assign_tetrahedra_to_cells_f32_i32.argtypes = [p, s, p, s, p, p, p, p, s, p, s, p, p]
        self.kernel = (
            lib.rasterize_tetrahedra_csr_f32_i32_render_cost_likelihood_image_with_grad_masked
        )
        self.kernel.argtypes = [
            p,
            s,
            p,
            p,
            s,
            p,
            ctypes.c_int,
            p,
            p,
            p,
            p,
            p,
            p,
            p,
            p,
            p,
            p,
            p,
            p,
            p,
        ]

        cells = [(n + c - 1) // c for n, c in zip(data.shape, PROTO_CELL, strict=True)]
        self.num_cells = int(np.prod(cells))
        i32 = dict(dtype=torch.int32, device=DEVICE)
        self.image_size_d = torch.tensor(data.shape, **i32)
        self.cell_size_d = torch.tensor(PROTO_CELL, **i32)
        self.image_size_h = (ctypes.c_int * 3)(*data.shape)
        self.cell_size_h = (ctypes.c_int * 3)(*PROTO_CELL)
        self.counts = torch.zeros(self.num_cells, **i32)
        self.cursors = torch.zeros(self.num_cells, **i32)
        self.error = torch.zeros(1, **i32)
        self.quantized = torch.empty((data.num_vertices, 3), **i32)
        self.cost_img = torch.zeros(data.num_samples, dtype=torch.float32, device=DEVICE)
        self.grad = torch.zeros_like(data.positions)
        self.stream = torch.cuda.Stream(device=DEVICE)
        self.workspace = p()
        assert lib.csr_int32_t_create(ctypes.byref(self.workspace)) == 0
        assert (
            lib.csr_int32_t_ensure_items_capacity(
                self.workspace, PROTO_ITEMS_CAP, self.stream.cuda_stream
            )
            == 0
        )
        self.stream.synchronize()
        sync()

    def build_cells(self) -> tuple[p, p]:
        d, lib, sp = self.data, self.lib, self.stream.cuda_stream
        self.counts.zero_()
        self.cursors.zero_()
        self.error.zero_()
        mesh = (
            ptr(d.simplices),
            d.num_simplices,
            ptr(d.positions),
            d.num_vertices,
            ptr(self.image_size_d),
            ptr(self.cell_size_d),
        )
        assert (
            lib.count_tetrahedra_per_cell_f32_i32(*mesh, ptr(self.counts), ptr(self.error), sp) == 0
        )
        offsets, items, cap = p(), p(), ctypes.c_size_t(0)
        assert (
            lib.csr_int32_t_build_offsets(
                self.workspace, ptr(self.counts), self.num_cells, ctypes.byref(offsets), sp
            )
            == 0
        )
        assert (
            lib.csr_int32_t_get_items(self.workspace, ctypes.byref(items), ctypes.byref(cap)) == 0
        )
        assert (
            lib.assign_tetrahedra_to_cells_f32_i32(
                *mesh,
                offsets,
                items,
                cap.value,
                ptr(self.cursors),
                self.num_cells,
                ptr(self.error),
                sp,
            )
            == 0
        )
        return offsets, items

    def data_term(self, offsets: p, items: p) -> torch.Tensor:
        d = self.data
        self.cost_img.zero_()
        self.grad.zero_()
        assert (
            self.kernel(
                ptr(d.simplices),
                d.num_simplices,
                ptr(d.positions),
                ptr(self.quantized),
                d.num_vertices,
                ptr(d.alphas),
                d.num_channels,
                self.image_size_h,
                self.cell_size_h,
                offsets,
                items,
                ptr(d.likelihoods),
                ptr(d.mask),
                0,
                0,
                0,
                ptr(self.cost_img),
                ptr(self.grad),
                ptr(self.error),
                self.stream.cuda_stream,
            )
            == 0
        )
        return self.cost_img.sum(dtype=torch.float64)

    def evaluate(self) -> tuple[float, torch.Tensor]:
        with torch.cuda.stream(self.stream):
            cost = self.data_term(*self.build_cells())
        self.stream.synchronize()
        error = int(self.error.item())
        if error == 2:  # ERR_BUFFER_TOO_SMALL
            total = ctypes.c_int32(0)
            self.lib.csr_int32_t_get_total_async(
                self.workspace, self.num_cells, ctypes.byref(total), self.stream.cuda_stream
            )
            self.stream.synchronize()
            self.lib.csr_int32_t_ensure_items_capacity(
                self.workspace, int(total.value * 1.25) + 64, self.stream.cuda_stream
            )
            return self.evaluate()
        assert error in (0, 1), error
        return float(cost), self.grad

    def stages(self) -> dict[str, Callable[[], object]]:
        state: dict[str, tuple[p, p]] = {}

        def cells() -> None:
            with torch.cuda.stream(self.stream):
                state["cells"] = self.build_cells()
            self.stream.synchronize()

        def kernel() -> None:
            with torch.cuda.stream(self.stream):
                self.data_term(*state["cells"])
            self.stream.synchronize()

        return {"cell lists (count, offsets, assign)": cells, "fused raster + cost kernel": kernel}


class Tetvox:
    """tetvox's CUDA raster followed by the experiment kernels of samseg_kernels.cu."""

    def __init__(self, data: Data, fastmath: bool) -> None:
        self.data = d = data
        name = "libsamseg_bench_fastmath.so" if fastmath else "libsamseg_bench.so"
        self.lib = lib = ctypes.CDLL(str(inputs.OUT / name))
        i64, i32, f32c = ctypes.c_int64, ctypes.c_int, ctypes.c_float
        for a in ("f32", "f64"):
            getattr(lib, f"bench_interpolate_{a}").argtypes = [p, p, p, p, i64, i32, p, p]
            getattr(lib, f"bench_samseg_cost_{a}").argtypes = [p, p, p, p, i64, i32, f32c, p, p, p]
            getattr(lib, f"bench_vjp_bary_{a}").argtypes = [p, p, p, p, i64, i32, p, p]
            getattr(lib, f"bench_moments_{a}").argtypes = [p, p, p, i64, p, p]
            getattr(lib, f"bench_vertex_grad_{a}").argtypes = [p, p, p, p, p, i64, p, p]
        for name in ("f32_f32", "f32_f64", "f64_f64"):
            getattr(lib, f"bench_reduced_{name}").argtypes = [
                p,
                p,
                p,
                p,
                p,
                p,
                i64,
                i32,
                f32c,
                p,
                p,
                p,
            ]
        lib.bench_narrow.argtypes = [p, i64, p, p]

        f32 = dict(dtype=torch.float32, device=DEVICE)
        f64 = dict(dtype=torch.float64, device=DEVICE)
        self.setup = tetvox.setup_simplices(d.positions, d.simplices)
        self.ids = torch.empty(d.shape, dtype=torch.int32, device=DEVICE)
        self.bary = torch.empty((*d.shape, 3), **f32)
        self.field: torch.Tensor | None = None
        self.grad_field: torch.Tensor | None = None
        self.grad_bary = torch.empty((*d.shape, 3), **f32)
        self.moments = torch.empty((d.num_simplices, 4, 3), **f32)
        self.moment_sums = torch.empty((d.num_simplices, 4, 3), **f64)
        self.vertex_sums = torch.empty((d.num_vertices, 3), **f64)
        self.grad = torch.empty((d.num_vertices, 3), **f32)
        self.cost_slots = torch.empty(lib.bench_cost_slots(), **f64)
        self.floor = inputs.EVIDENCE_FLOOR
        sync()

    def dense(self) -> None:
        """Allocate the two (M, C) tensors only the generic route needs."""
        d = self.data
        shape = (*d.shape, d.num_channels)
        self.field = torch.empty(shape, dtype=torch.float32, device=DEVICE)
        self.grad_field = torch.empty(shape, dtype=torch.float32, device=DEVICE)

    # stages -----------------------------------------------------------------------------
    def setup_op(self) -> None:
        tetvox.setup_simplices(self.data.positions, self.data.simplices, out=self.setup)

    def raster(self) -> None:
        tetvox.rasterize(self.setup, self.data.shape, out=(self.ids, self.bary))

    def interpolate(self, a: str) -> None:
        d = self.data
        assert (
            getattr(self.lib, f"bench_interpolate_{a}")(
                ptr(self.ids),
                ptr(self.bary),
                ptr(d.simplices),
                ptr(d.alphas),
                d.num_samples,
                d.num_channels,
                ptr(self.field),
                0,
            )
            == 0
        )

    def cost(self, a: str) -> None:
        d = self.data
        self.cost_slots.zero_()
        assert (
            getattr(self.lib, f"bench_samseg_cost_{a}")(
                ptr(self.ids),
                ptr(d.mask),
                ptr(d.likelihoods),
                ptr(self.field),
                d.num_samples,
                d.num_channels,
                self.floor,
                ptr(self.grad_field),
                ptr(self.cost_slots),
                0,
            )
            == 0
        )

    def cost_torch(self) -> None:
        d = self.data
        active = (self.ids >= 0) & (d.mask.view(d.shape) != 0)
        mixture = (d.likelihoods * self.field).sum(dim=-1) + self.floor
        self.cost_slots.zero_()
        self.cost_slots[0] = -torch.log(mixture)[active].sum(dtype=torch.float64)
        torch.div(d.likelihoods, -mixture[..., None], out=self.grad_field)
        self.grad_field *= active[..., None]

    def vjp_bary(self, a: str) -> None:
        d = self.data
        assert (
            getattr(self.lib, f"bench_vjp_bary_{a}")(
                ptr(self.ids),
                ptr(d.simplices),
                ptr(d.alphas),
                ptr(self.grad_field),
                d.num_samples,
                d.num_channels,
                ptr(self.grad_bary),
                0,
            )
            == 0
        )

    def moments_op(self, a: str) -> None:
        d = self.data
        if a == "f32":
            self.moments.zero_()
            sums = self.moments
        else:
            self.moment_sums.zero_()
            sums = self.moment_sums
        assert (
            getattr(self.lib, f"bench_moments_{a}")(
                ptr(self.ids), ptr(self.bary), ptr(self.grad_bary), d.num_samples, ptr(sums), 0
            )
            == 0
        )
        if a == "f64":
            assert self.lib.bench_narrow(ptr(sums), sums.numel(), ptr(self.moments), 0) == 0

    def vertex_grad(self, moments: torch.Tensor) -> None:
        d, s = self.data, self.setup
        a = "f32" if moments.dtype == torch.float32 else "f64"
        self.vertex_sums.zero_()
        assert (
            getattr(self.lib, f"bench_vertex_grad_{a}")(
                ptr(s.normals),
                ptr(s.bary_scale),
                ptr(s.status),
                ptr(d.simplices),
                ptr(moments),
                d.num_simplices,
                ptr(self.vertex_sums),
                0,
            )
            == 0
        )
        assert (
            self.lib.bench_narrow(
                ptr(self.vertex_sums), self.vertex_sums.numel(), ptr(self.grad), 0
            )
            == 0
        )

    def reduced(self, name: str) -> None:
        d = self.data
        sums = self.moments if name.endswith("f32") else self.moment_sums
        sums.zero_()
        self.cost_slots.zero_()
        assert (
            getattr(self.lib, f"bench_reduced_{name}")(
                ptr(self.ids),
                ptr(self.bary),
                ptr(d.mask),
                ptr(d.simplices),
                ptr(d.alphas),
                ptr(d.likelihoods),
                d.num_samples,
                d.num_channels,
                self.floor,
                ptr(sums),
                ptr(self.cost_slots),
                0,
            )
            == 0
        )
        self.vertex_grad(sums)

    # routes -----------------------------------------------------------------------------
    def generic_stages(self, a: str, torch_cost: bool = False) -> dict[str, Callable[[], object]]:
        return {
            "setup_simplices": self.setup_op,
            "rasterize": self.raster,
            "interpolate": lambda: self.interpolate(a),
            "SAMSEG cost + grad_field": self.cost_torch if torch_cost else lambda: self.cost(a),
            "interpolate_vjp_bary": lambda: self.vjp_bary(a),
            "simplex_moments": lambda: self.moments_op(a),
            "vertex_grad": lambda: self.vertex_grad(self.moments),
        }

    def reduced_stages(self, name: str) -> dict[str, Callable[[], object]]:
        return {
            "setup_simplices": self.setup_op,
            "rasterize": self.raster,
            "reduced cost + moments, vertex_grad": lambda: self.reduced(name),
        }

    def route(self, stages: dict[str, Callable[[], object]]) -> Evaluate:
        def evaluate() -> tuple[float, torch.Tensor]:
            for stage in stages.values():
                stage()
            return float(self.cost_slots.sum()), self.grad

        return evaluate


def time_ms(fn: Callable[[], object], reps: int) -> list[float]:
    """Wall time of each call, with the device idle before and after."""
    start = time.perf_counter()
    while time.perf_counter() - start < WARM_UP_SECONDS:
        fn()
    sync()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        sync()
        times.append((time.perf_counter() - t0) * 1e3)
    return times


def compare(name: str, grad: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    diff = np.linalg.norm(grad - ref) / np.linalg.norm(ref)
    cosine = float((grad * ref).sum() / np.linalg.norm(grad) / np.linalg.norm(ref))
    worst = float(np.abs(grad - ref).max())
    print(f"    {name:<24} rel L2 {diff:9.3e}   cosine {cosine:+.9f}   max abs {worst:9.3e}")
    return {"rel_l2": float(diff), "cosine": cosine, "max_abs": worst}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--channels", type=int, default=None)
    parser.add_argument("--fastmath", action="store_true")
    parser.add_argument("--reps", type=int, default=50)
    args = parser.parse_args()

    data = Data(args.channels)
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(
        f"grid {data.shape} = {data.num_samples:,} voxels, {int(data.mask.sum()):,} in the mask, "
        f"C = {data.num_channels}, N = {data.num_vertices:,}, T = {data.num_simplices:,}"
        f"{', fast-math kernels' if args.fastmath else ''}"
    )

    proto = Proto(data)
    tv = Tetvox(data, args.fastmath)
    skipped = tetvox.count_skipped(tv.setup)
    tv.raster()
    owned = tv.ids >= 0
    active = owned & (data.mask.view(data.shape) != 0)
    print(
        f"tetvox: skipped {tuple(skipped)}, owned voxels {int(owned.sum()):,}, "
        f"active (owned and masked) {int(active.sum()):,}"
    )

    routes: dict[str, tuple[Evaluate, dict[str, Callable[[], object]]]] = {
        "proto (meshing_cu)": (proto.evaluate, proto.stages()),
    }
    for name in ("f32_f32", "f32_f64", "f64_f64"):
        stages = tv.reduced_stages(name)
        routes[f"tetvox reduced/{name}"] = (tv.route(stages), stages)
    generic: dict[str, dict[str, Callable[[], object]]] = {
        "tetvox generic/f32": tv.generic_stages("f32"),
        "tetvox generic/f64": tv.generic_stages("f64"),
        "tetvox generic/f64 torch cost": tv.generic_stages("f64", torch_cost=True),
    }
    for name, stages in generic.items():
        routes[name] = (tv.route(stages), stages)

    results: dict[str, dict[str, object]] = {}
    outputs: dict[str, tuple[float, np.ndarray]] = {}
    for name, (evaluate, stages) in routes.items():
        if name == "tetvox generic/f32":
            tv.dense()  # after the reduced and prototype timings, so they run without it
        cost, grad = evaluate()
        sync()
        outputs[name] = (cost, grad.cpu().numpy().astype(np.float64))
        total = inputs.summary(time_ms(evaluate, args.reps))
        breakdown = {}
        for stage, fn in stages.items():

            def run(fn: Callable[[], object] = fn) -> None:
                fn()
                sync()

            breakdown[stage] = inputs.summary(time_ms(run, args.reps))[0]
        results[name] = {
            "median_ms": total[0],
            "p95_ms": total[1],
            "stages_ms": breakdown,
            "cost": cost,
        }
        print(f"\n{name}: {total[0]:.2f} ms median, {total[1]:.2f} ms p95   cost {cost:.6f}")
        for stage, ms in breakdown.items():
            print(f"    {stage:<38} {ms:7.2f} ms")
    results["peak_torch_MiB"] = {"value": torch.cuda.max_memory_allocated() / 2**20}

    print("\nGradients against the tetvox float64 CPU reference (bench_cpu.py), where saved:")
    reference_path = inputs.OUT / "reference.npz"
    accuracy: dict[str, dict[str, float]] = {}
    if args.channels is None and reference_path.exists():
        reference = np.load(reference_path)
        print(f"    reference cost {float(reference['cost']):.6f}")
        for name, (cost, grad) in outputs.items():
            accuracy[name] = compare(name, grad, reference["grad"])
            accuracy[name]["cost_minus_reference"] = cost - float(reference["cost"])
    print("\nGradients against the prototype's:")
    for name, (_, grad) in outputs.items():
        if not name.startswith("proto"):
            compare(name, grad, outputs["proto (meshing_cu)"][1])

    tag = f"gpu_c{data.num_channels}{'_fastmath' if args.fastmath else ''}"
    (inputs.OUT / f"results_{tag}.json").write_text(
        json.dumps({"timings": results, "accuracy": accuracy}, indent=2)
    )
    np.savez(inputs.OUT / f"outputs_{tag}.npz", **{k: v[1] for k, v in outputs.items()})


if __name__ == "__main__":
    main()
