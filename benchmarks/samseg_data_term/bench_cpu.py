"""CPU benchmark of the SAMSEG data term with tetvox's native CPU ops, env `tetvox-dev`.

Routes (cost and vertex-position gradient from image-space positions):
  numpy cost   setup + rasterize + interpolate + examples/python/_costs.SamsegDataTerm (float64
               only, as written today) + interpolate_vjp_bary + simplex_moments + vertex_grad
  C++ cost     the same with samseg_cost_cpu.cpp (OpenMP) in place of the NumPy cost
  fused        setup + tetvox.accumulate_samseg + vertex_grad, without a raster or channel fields

Also writes reference.npz: cost and gradient of the float64 route with the evidence floor, the
reference the GPU script compares against.
Use --channels 44 for the synthetic GPU workload. This skips NumPy and writes separate files.
"""

import argparse
import ctypes
import json
import os
import sys
import time
from collections.abc import Callable

import inputs
import numpy as np
import numpy.typing as npt

import tetvox

sys.path.insert(0, str(inputs.REPO / "examples" / "python"))
from _costs import SamsegDataTerm

REPS = 10
WARM_UP = 2


class Route:
    """One dtype's buffers and stages."""

    def __init__(self, raw: inputs.Inputs, dtype: type, cost: str) -> None:
        self.dtype = dtype
        self.shape = raw.mask.shape
        self.positions = raw.positions.astype(dtype)
        self.simplices = raw.simplices
        self.alphas = raw.alphas.astype(dtype)
        self.likelihoods = raw.likelihoods.astype(dtype, copy=False)
        self.mask = raw.mask
        self.setup = tetvox.setup_simplices(self.positions, self.simplices)
        self.moments = np.empty((self.simplices.shape[0], 4, 3), dtype)
        self.grad = np.empty((self.positions.shape[0], 3), dtype)
        self.cost_value = float("nan")
        self.cost = cost
        if self.cost == "fused":
            return
        self.mask_u8 = raw.mask.astype(np.uint8)
        self.ids, self.bary = tetvox.rasterize(self.setup, self.shape)
        channels = self.alphas.shape[1]
        self.field = np.empty((*self.shape, channels), dtype)
        self.grad_field = np.empty((*self.shape, channels), dtype)
        self.grad_bary = np.empty((*self.shape, 3), dtype)
        self.numpy_term = SamsegDataTerm(self.likelihoods)
        lib = ctypes.CDLL(str(inputs.OUT / "libsamseg_cost_cpu.so"))
        self.native = lib.samseg_cost_f32 if dtype is np.float32 else lib.samseg_cost_f64
        p = ctypes.c_void_p
        self.native.argtypes = [p, p, p, p, ctypes.c_int64, ctypes.c_int, ctypes.c_double, p]
        self.native.restype = ctypes.c_double

    def cost_numpy(self) -> None:
        active = self.mask & (self.ids >= 0)
        value, grad = self.numpy_term.value_and_grad(self.field, active)
        assert grad is not None
        self.cost_value, self.grad_field = value, grad

    def accumulate_samseg(self) -> None:
        self.cost_value, _ = tetvox.accumulate_samseg(
            self.setup,
            self.simplices,
            self.alphas,
            self.likelihoods,
            mask=self.mask,
            evidence_floor=inputs.EVIDENCE_FLOOR,
            out=self.moments,
        )

    def cost_native(self) -> None:
        self.cost_value = self.native(
            self.ids.ctypes.data,
            self.mask_u8.ctypes.data,
            self.likelihoods.ctypes.data,
            self.field.ctypes.data,
            self.ids.size,
            self.field.shape[-1],
            inputs.EVIDENCE_FLOOR,
            self.grad_field.ctypes.data,
        )

    def stages(self) -> dict[str, Callable[[], object]]:
        stages: dict[str, Callable[[], object]] = {
            "setup_simplices": lambda: tetvox.setup_simplices(
                self.positions, self.simplices, out=self.setup
            ),
        }
        if self.cost == "fused":
            stages["accumulate_samseg"] = self.accumulate_samseg
        else:
            stages.update(self.generic_stages())
        stages["vertex_grad"] = lambda: tetvox.vertex_grad(
            self.setup,
            self.simplices,
            self.moments,
            num_vertices=self.positions.shape[0],
            out=self.grad,
        )
        return stages

    def generic_stages(self) -> dict[str, Callable[[], object]]:
        return {
            "rasterize": lambda: tetvox.rasterize(
                self.setup, self.shape, out=(self.ids, self.bary)
            ),
            "interpolate": lambda: tetvox.interpolate(
                self.ids, self.bary, self.simplices, self.alphas, out=self.field
            ),
            "SAMSEG cost + grad_field": {"numpy": self.cost_numpy, "native": self.cost_native}[
                self.cost
            ],
            "interpolate_vjp_bary": lambda: tetvox.interpolate_vjp_bary(
                self.ids, self.simplices, self.alphas, self.grad_field, out=self.grad_bary
            ),
            "simplex_moments": lambda: tetvox.simplex_moments(
                self.setup, self.ids, self.bary, self.grad_bary, out=self.moments
            ),
        }


def run(stages: dict[str, Callable[[], object]]) -> tuple[list[float], dict[str, list[float]]]:
    totals: list[float] = []
    per_stage: dict[str, list[float]] = {name: [] for name in stages}
    for rep in range(WARM_UP + REPS):
        start = time.perf_counter()
        for name, stage in stages.items():
            t0 = time.perf_counter()
            stage()
            if rep >= WARM_UP:
                per_stage[name].append((time.perf_counter() - t0) * 1e3)
        if rep >= WARM_UP:
            totals.append((time.perf_counter() - start) * 1e3)
    return totals, per_stage


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channels", type=int, choices=(7, 44), default=7)
    args = parser.parse_args()
    raw = inputs.load()
    suffix = ""
    if args.channels == 44:
        # Match bench_gpu.Data, including generating in float32 before widening.
        with np.load(inputs.SOURCE / "atlas" / "atlas_level2.npz") as atlas:
            alphas = np.ascontiguousarray(atlas["alphas"], dtype=np.float64)
        likelihoods = np.random.default_rng(0).random((*raw.mask.shape, 44), dtype=np.float32)
        likelihoods[~raw.mask] = 0
        raw = raw._replace(alphas=alphas, likelihoods=likelihoods.astype(np.float64))
        del likelihoods
        suffix = "_c44"
    print(
        f"OpenMP threads: {os.environ.get('OMP_NUM_THREADS', 'default')} of {os.cpu_count()} CPUs"
    )
    results: dict[str, object] = {}
    reference: tuple[float, npt.NDArray[np.float64]] | None = None
    native_grad = None
    for label, dtype, cost in (
        ("tetvox CPU f64, NumPy cost (today)", np.float64, "numpy"),
        ("tetvox CPU f64, C++ cost", np.float64, "native"),
        ("tetvox CPU f64, fused", np.float64, "fused"),
        ("tetvox CPU f32, C++ cost", np.float32, "native"),
        ("tetvox CPU f32, fused", np.float32, "fused"),
    ):
        if cost == "numpy" and args.channels == 44:
            continue
        route = Route(raw, dtype, cost)
        totals, per_stage = run(route.stages())
        median, p95 = inputs.summary(totals)
        breakdown = {name: inputs.summary(times)[0] for name, times in per_stage.items()}
        summary: dict[str, object] = {
            "median_ms": median,
            "p95_ms": p95,
            "stages_ms": breakdown,
            "cost": route.cost_value,
        }
        results[label] = summary
        print(f"\n{label}: {median:.1f} ms median, {p95:.1f} ms p95   cost {route.cost_value:.6f}")
        for name, ms in breakdown.items():
            print(f"    {name:<28} {ms:8.2f} ms")
        if cost == "native":
            native_grad = route.grad.copy()
            if dtype is np.float64:
                reference = (route.cost_value, native_grad)
        elif cost == "fused":
            assert native_grad is not None
            error = np.linalg.norm(route.grad - native_grad) / np.linalg.norm(native_grad)
            summary["gradient_relative_l2"] = float(error)
            print(f"    gradient relative L2 vs native {error:.3g}")
    assert reference is not None
    np.savez(inputs.OUT / f"reference{suffix}.npz", cost=reference[0], grad=reference[1])
    (inputs.OUT / f"results_cpu{suffix}.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
