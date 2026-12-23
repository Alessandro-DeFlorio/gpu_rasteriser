"""Times CUDA `accumulate_samseg` in complete evaluations of the SAMSEG data term.

A complete evaluation is what an optimiser calls per step with positions in voxel space:
`setup_simplices`, `accumulate_samseg` (cost on the host) and `vertex_grad`, through the public
Python API with reused outputs. The contenders of a session run in random order within each round,
so that they share the state of the GPU (the laptop changes clock with its load). Compare only
numbers of one session, and run nothing else on the GPU.

    python benchmarks/samseg_data_term/bench_accumulate.py time [cases]      default snapshot7
    python benchmarks/samseg_data_term/bench_accumulate.py large [cases]     1 mm against 0.5 mm
    python benchmarks/samseg_data_term/bench_accumulate.py accuracy [cases]  against the CPU
    python benchmarks/samseg_data_term/bench_accumulate.py peak [cases]      pool memory

Cases are the keys of cases.py. Options: --channels-first, --float64, --fine (half the voxel
size, for time, accuracy and peak) and --rounds. The meshing_cu prototype (bench_gpu.py) takes part
on the snapshot in float32 with channels last. In 1D and 2D the contender is the chain of the
generic operations.
"""

import argparse
import ctypes
import random
import time
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import inputs
import numpy as np
import numpy.typing as npt
import torch
from cases import DEVICE, Case, make_case

import tetvox

ROUNDS = 50
WARM_UP_SECONDS = 1.5
ORDER_SEED = 1
# CU_MEMPOOL_ATTR_USED_MEM_HIGH of <cuda.h>: most bytes of a memory pool in use at once so far.
POOL_USED_HIGH = 8

Times = dict[str, tuple[float, float]]


def sync() -> None:
    torch.cuda.synchronize(DEVICE)


class Evaluation:
    """The public operations on one case, writing into buffers made once."""

    def __init__(self, case: Case) -> None:
        self.case = case
        count, corners = case.simplices.shape
        self.positions = torch.empty_like(case.template)
        self.transform()
        self.setup = tetvox.setup_simplices(self.positions, case.simplices)
        self.moments = case.alphas.new_empty((count, corners, corners - 1))
        self.grad = torch.empty_like(self.positions)
        self.template_grad = torch.empty_like(self.positions)
        self.cost = 0.0

    def transform(self) -> None:
        """x = A x_template + b for every vertex."""
        matrix, offset = self.case.affine[:, :-1], self.case.affine[:, -1]
        torch.addmm(offset, self.case.template, matrix.T, out=self.positions)

    def setup_op(self) -> None:
        tetvox.setup_simplices(self.positions, self.case.simplices, out=self.setup)

    def data_term(self) -> None:
        case = self.case
        self.cost, _ = tetvox.accumulate_samseg(
            self.setup,
            case.simplices,
            case.alphas,
            case.likelihoods,
            mask=case.mask,
            evidence_floor=case.evidence_floor,
            channel_axis=case.channel_axis,
            out=self.moments,
        )

    def vertex_grad_op(self) -> None:
        tetvox.vertex_grad(
            self.setup,
            self.case.simplices,
            self.moments,
            num_vertices=self.positions.shape[0],
            out=self.grad,
        )

    def pull_back(self) -> None:
        """The gradient for the template positions, A^T g per vertex."""
        torch.mm(self.grad, self.case.affine[:, :-1], out=self.template_grad)

    def evaluate(self) -> None:
        """One complete evaluation, from positions in voxel space to their gradient."""
        self.setup_op()
        self.data_term()
        self.vertex_grad_op()

    def evaluate_template(self) -> None:
        """The same from and to template space, which an optimiser also pays for."""
        self.transform()
        self.evaluate()
        self.pull_back()

    def stages(self) -> dict[str, Callable[[], None]]:
        return {
            "affine": self.transform,
            "setup": self.setup_op,
            "data term": self.data_term,
            "vertex_grad": self.vertex_grad_op,
            "pull-back": self.pull_back,
        }


class Chain(Evaluation):
    """The same evaluation as a chain of the generic operations with the cost in torch."""

    def __init__(self, case: Case) -> None:
        super().__init__(case)
        self.raster = tetvox.rasterize(self.setup, case.grid)
        self.field = torch.empty_like(case.likelihoods)
        self.grad_bary = torch.empty_like(self.raster[1])

    def data_term(self) -> None:
        case, axis = self.case, self.case.channel_axis
        simplex_id, bary = tetvox.rasterize(self.setup, case.grid, out=self.raster)
        tetvox.interpolate(
            simplex_id, bary, case.simplices, case.alphas, channel_axis=axis, out=self.field
        )
        active = simplex_id >= 0
        if case.mask is not None:
            active &= case.mask
        mixture = (case.likelihoods * self.field).sum(dim=axis) + case.evidence_floor
        scale = torch.where(active, -1 / mixture, 0).unsqueeze(axis)
        grad_field = torch.mul(case.likelihoods, scale, out=self.field)
        tetvox.interpolate_vjp_bary(
            simplex_id,
            case.simplices,
            case.alphas,
            grad_field,
            channel_axis=axis,
            out=self.grad_bary,
        )
        tetvox.simplex_moments(self.setup, simplex_id, bary, self.grad_bary, out=self.moments)
        self.cost = -float(torch.where(active, mixture.log(), 0).sum(dtype=torch.float64))


class Prototype:
    """meshing_cu's cell lists and fused kernel on the arrays of a snapshot case."""

    def __init__(self, evaluation: Evaluation) -> None:
        import bench_gpu

        case = evaluation.case
        data: Any = SimpleNamespace(
            shape=case.grid,
            num_samples=int(np.prod(case.grid)),
            num_channels=case.alphas.shape[1],
            num_vertices=case.template.shape[0],
            num_simplices=case.simplices.shape[0],
            positions=evaluation.positions,
            simplices=case.simplices,
            alphas=case.alphas,
            likelihoods=case.likelihoods,
            mask=case.mask.to(torch.uint8) if case.mask is not None else None,
        )
        self.proto = bench_gpu.Proto(data)
        self.cost = 0.0
        self.grad = self.proto.grad

    def evaluate(self) -> None:
        self.cost, _ = self.proto.evaluate()


def runs_prototype(key: str, case: Case) -> bool:
    return (
        key.startswith("snapshot")
        and case.channel_axis == -1
        and case.alphas.dtype == torch.float32
    )


def interleaved(functions: dict[str, Callable[[], None]], rounds: int) -> Times:
    """Median and 95th percentile wall time in ms of each function, one call per round."""
    names = list(functions)
    order = random.Random(ORDER_SEED)
    start = time.perf_counter()
    while time.perf_counter() - start < WARM_UP_SECONDS:
        for name in names:
            functions[name]()
    sync()
    times: dict[str, list[float]] = {name: [] for name in names}
    for _ in range(rounds):
        order.shuffle(names)
        for name in names:
            begin = time.perf_counter()
            functions[name]()
            sync()
            times[name].append((time.perf_counter() - begin) * 1e3)
    return {name: inputs.summary(times[name]) for name in functions}


def print_times(title: str, times: Times) -> None:
    print(f"\n{title}: median / p95 ms")
    for name, (median, p95) in times.items():
        print(f"  {name:32s} {median:9.3f} {p95:9.3f}")


def describe(case: Case) -> str:
    layout = "first" if case.channel_axis == 0 else "last"
    grid = " x ".join(str(extent) for extent in case.grid)
    return f"{case.name}, {case.alphas.dtype}, channels {layout}, grid {grid}"


def time_case(key: str, options: dict[str, Any], rounds: int) -> None:
    """Complete evaluations of the operation and of the contender of the case."""
    evaluation = Evaluation(make_case(key, **options))
    functions = {"accumulate_samseg": evaluation.evaluate}
    if runs_prototype(key, evaluation.case):
        functions["prototype"] = Prototype(evaluation).evaluate
    if evaluation.case.template.shape[1] < 3:
        functions["generic chain"] = Chain(evaluation.case).evaluate
    print_times(describe(evaluation.case), interleaved(functions, rounds))


def selected_voxels(evaluation: Evaluation) -> int:
    """Owned voxels that the mask selects, after checking that no voxel has two owners."""
    case = evaluation.case
    skipped = tetvox.count_skipped(evaluation.setup)
    claims = tetvox.count_claims(evaluation.setup, case.grid)
    if any(skipped) or int(claims.max()) > 1:
        raise RuntimeError(f"{case.name}: {skipped}, up to {int(claims.max())} claims per voxel")
    owned = claims > 0
    return int((owned if case.mask is None else owned & case.mask).sum())


def large_case(key: str, options: dict[str, Any], rounds: int) -> None:
    """One mesh on its 1 mm grid and at half the voxel size, interleaved."""
    sizes = {"1 mm": False, "0.5 mm": True}
    evaluations = {
        size: Evaluation(make_case(key, **{**options, "fine": fine}))
        for size, fine in sizes.items()
    }
    functions: dict[str, Callable[[], None]] = {}
    for size, evaluation in evaluations.items():
        functions[f"{size} evaluation"] = evaluation.evaluate
        functions[f"{size} with affine and pull-back"] = evaluation.evaluate_template
        for stage, function in evaluation.stages().items():
            functions[f"{size} {stage}"] = function
        if runs_prototype(key, evaluation.case):
            functions[f"{size} prototype"] = Prototype(evaluation).evaluate
    times = interleaved(functions, rounds)
    for size, evaluation in evaluations.items():
        voxels = selected_voxels(evaluation)
        rows = {
            name.removeprefix(size + " "): value
            for name, value in times.items()
            if name.startswith(size + " ")
        }
        print_times(f"{describe(evaluation.case)}, {voxels} selected voxels", rows)
        print(f"  {rows['evaluation'][0] / voxels * 1e6:.3f} ns per selected voxel")
    print("\n  0.5 mm / 1 mm")
    for name in functions:
        if name.startswith("1 mm "):
            part = name.removeprefix("1 mm ")
            print(f"  {part:32s} {times['0.5 mm ' + part][0] / times[name][0]:9.2f}")


def relative_l2(value: npt.NDArray[Any], reference: npt.NDArray[Any]) -> float:
    reference = reference.astype(np.float64)
    return float(np.linalg.norm(value - reference) / np.linalg.norm(reference))


def accuracy_case(key: str, options: dict[str, Any]) -> None:
    """Cost, moments and gradient against the CPU operation on identical arrays."""
    evaluation = Evaluation(make_case(key, **options))
    case = evaluation.case
    voxels = selected_voxels(evaluation)
    evaluation.evaluate()
    simplices = case.simplices.cpu().numpy()
    positions = evaluation.positions.cpu().numpy()
    setup = tetvox.setup_simplices(positions, simplices)
    cost, moments = tetvox.accumulate_samseg(
        setup,
        simplices,
        case.alphas.cpu().numpy(),
        case.likelihoods.cpu().numpy(),
        mask=None if case.mask is None else case.mask.cpu().numpy(),
        evidence_floor=case.evidence_floor,
        channel_axis=case.channel_axis,
    )
    grad = tetvox.vertex_grad(setup, simplices, moments, num_vertices=len(positions))
    print(f"\n{describe(case)}: {voxels} selected voxels, none claimed twice, none skipped")
    print(f"  cost {cost!r} on the CPU, difference {evaluation.cost - cost:+.3e}")
    for name, value, reference in (
        ("moments", evaluation.moments, moments),
        ("gradient", evaluation.grad, grad),
    ):
        array = value.cpu().numpy()
        print(
            f"  {name}: relative L2 {relative_l2(array, reference):.2e}, "
            f"largest difference {np.abs(array.astype(np.float64) - reference).max():.2e} "
            f"of {np.abs(reference).max():.2e}"
        )


def pool_high_bytes() -> int:
    """The most bytes of the device's default memory pool in use at once in this process."""
    driver = ctypes.CDLL("libcuda.so.1")
    device, pool, used = ctypes.c_int(), ctypes.c_void_p(), ctypes.c_uint64()
    for status in (
        driver.cuDeviceGet(ctypes.byref(device), DEVICE.index),
        driver.cuDeviceGetDefaultMemPool(ctypes.byref(pool), device),
        driver.cuMemPoolGetAttribute(pool, POOL_USED_HIGH, ctypes.byref(used)),
    ):
        if status != 0:
            raise RuntimeError(f"CUDA driver error {status}")
    return used.value


def peak_case(key: str, options: dict[str, Any]) -> None:
    """Pool memory of evaluations so far: run one case per process, the mark never falls."""
    evaluation = Evaluation(make_case(key, **options))
    evaluation.evaluate()
    sync()
    print(f"{describe(evaluation.case)}: at most {pool_high_bytes() / 2**20:.1f} MiB of the pool")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("part", choices=("time", "large", "accuracy", "peak"))
    parser.add_argument("cases", nargs="*", default=["snapshot7"])
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--channels-first", action="store_true")
    parser.add_argument("--float64", action="store_true")
    parser.add_argument("--fine", action="store_true", help="half the voxel size")
    args = parser.parse_args()
    options = {
        "channel_axis": 0 if args.channels_first else -1,
        "dtype": torch.float64 if args.float64 else torch.float32,
        "fine": args.fine,
    }
    print(torch.cuda.get_device_name(DEVICE))
    for key in args.cases:
        if args.part == "time":
            time_case(key, options, args.rounds)
        elif args.part == "large":
            large_case(key, options, args.rounds)
        elif args.part == "accuracy":
            accuracy_case(key, options)
        else:
            peak_case(key, options)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
