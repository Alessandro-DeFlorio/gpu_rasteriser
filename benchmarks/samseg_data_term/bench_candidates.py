"""Phase 5A of brief I5: complete evaluations of the CUDA accumulate_samseg candidates.

A complete evaluation is the public `setup_simplices` from the current positions, the candidate
(skipped simplices, data term, moments in the public format, cost on the host) and the public
`vertex_grad`, each allocating its own buffers from the default pool. Candidates are interleaved
in random order within a round, so that they share the state of the GPU (the laptop changes
clock with its load, and separate runs differ by up to 15 %).

Run (after build.sh):
    python benchmarks/samseg_data_term/bench_candidates.py              # everything
    python benchmarks/samseg_data_term/bench_candidates.py time adult7  # one part, some cases
Parts: verify, time, stages, counts, accuracy, properties, spread, evidence, peak.
"""

import argparse
import ctypes
import json
import random
import subprocess
import sys
import time
from collections.abc import Callable
from typing import Any

import bench_gpu
import candidates as cd
import inputs
import numpy as np
import numpy.typing as npt
import torch

import tetvox

ROUNDS = 50
WARM_UP_SECONDS = 1.5
PROFILED_CALLS = 30
SPREAD_LAUNCHES = 20
ORDER_SEED = 1
RESULTS = inputs.OUT / "results_candidates.json"

# The candidates timed as complete evaluations; the rest of candidates.cu are ablations.
TIMED = ("R", "R_fast", "M_fast", "F1_row", "F2_sync", "F3", "F")
RASTER_STAGES = (
    "skip check (wait)",
    "allocate raster",
    "raster",
    "zero sums and slots",
    "voxel kernel",
    "narrow",
    "read cost (wait)",
)
FUSED_STAGES = ("zero sums and slots", "traversal", "narrow", "read cost (wait)")
COUNT_NAMES = (
    "rows solved",
    "rows with a selected voxel",
    "owned voxels",
    "selected voxels",
    "voxel warp steps",
    "row-start warp steps",
    "flushes (12 atomics each)",
    "claims (F2) or row-solve warp steps (F3)",
)
# Likelihood scales and floors of the low-evidence table. 1e-300 is positive in double and
# zero in float32; 1e-45 rounds to the smallest float32 subnormal.
EVIDENCE_SCALES = (1.0, 1e-20, 1e-30, 1e-38, 1e-42)
EVIDENCE_FLOORS = (0.0, 1e-300, 1e-45, inputs.EVIDENCE_FLOOR)
# Positions of the exactness checks of the fast row solver: jitter in voxels, and scales that
# make boxes of hundreds of voxels.
JITTER_SEEDS = (0, 1, 2)
JITTER_VOXELS = 0.3
POSITION_SCALES = (0.25, 3.0)

CASES: dict[str, Callable[[], cd.Case]] = {
    "snapshot7": lambda: cd.snapshot_case(None),
    "snapshot44": lambda: cd.snapshot_case(44),
    "snapshot7_nomask": lambda: cd.snapshot_case(None, "none"),
    "snapshot7_emptymask": lambda: cd.snapshot_case(None, "empty"),
    "adult7": lambda: cd.adult_case(7),
    "adult44": lambda: cd.adult_case(44),
    "coarse6": lambda: cd.coarse_case(1, 7),
    "coarse48": lambda: cd.coarse_case(2, 7),
}
# The prototype reads the snapshot itself, with its mask.
PROTOTYPE_CHANNELS: dict[str, int | None] = {"snapshot7": None, "snapshot44": 44}


def sync() -> None:
    torch.cuda.synchronize(cd.DEVICE)


def interleaved(
    functions: dict[str, Callable[[], object]], rounds: int
) -> dict[str, dict[str, float]]:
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
    return {
        name: dict(zip(("median_ms", "p95_ms"), inputs.summary(values), strict=True))
        for name, values in times.items()
    }


def time_case(key: str, rounds: int) -> dict[str, Any]:
    """Complete evaluations of every timed candidate, and of the prototype where it runs."""
    session = cd.Candidates(CASES[key]())
    functions: dict[str, Callable[[], object]] = {
        name: (lambda name=name: session.evaluate(name)) for name in TIMED
    }
    functions["setup + vertex_grad only"] = lambda: (session.setup_op(), session.vertex_grad_op())
    if key == "snapshot7":
        # What the wait for the skip check costs R, and the mixture in double.
        for name in ("R_no_skip_check", "R_fast_zd", "F_zd"):
            functions[name] = lambda name=name: session.evaluate(name)
    if key in PROTOTYPE_CHANNELS:
        prototype = bench_gpu.Proto(bench_gpu.Data(PROTOTYPE_CHANNELS[key]))
        functions["prototype"] = prototype.evaluate
    result = interleaved(functions, rounds)
    print(f"\n{session.case.name}: complete evaluation, median / p95 ms over {rounds} rounds")
    for name, stats in result.items():
        print(f"  {name:26s} {stats['median_ms']:8.3f} {stats['p95_ms']:8.3f}")
    return result


def time_float64(rounds: int) -> dict[str, Any]:
    """The 7-class snapshot in float64."""
    session = cd.Candidates(cd.snapshot_case(None).to(torch.float64))
    names = ("R_f64", "R_fast_f64", "F_f64")
    result = interleaved(
        {name: (lambda name=name: session.evaluate(name)) for name in names}, rounds
    )
    print("\nsnapshot, 7 classes, float64: complete evaluation, median / p95 ms")
    for name, stats in result.items():
        print(f"  {name:26s} {stats['median_ms']:8.3f} {stats['p95_ms']:8.3f}")
    return result


def stages_case(key: str) -> dict[str, dict[str, float]]:
    """Median device ms between the stream events of each stage, profiled calls interleaved."""
    session = cd.Candidates(CASES[key]())
    names = list(TIMED)
    order = random.Random(ORDER_SEED)
    device: dict[str, list[list[float]]] = {name: [] for name in names}
    for call in range(PROFILED_CALLS + 5):
        order.shuffle(names)
        for name in names:
            _, device_ms = session.stage_times(name)
            if call >= 5:
                device[name].append(device_ms)
    print(f"\n{session.case.name}: device ms per stage (CUDA events, median)")
    result = {}
    for name in TIMED:
        labels = RASTER_STAGES if name[0] in "RM" else FUSED_STAGES
        medians = np.median(np.array(device[name]), axis=0)
        result[name] = dict(zip(labels, (float(value) for value in medians), strict=True))
        print(
            f"  {name:8s} " + ", ".join(f"{label} {ms:.3f}" for label, ms in result[name].items())
        )
    return result


def counts_case(key: str) -> dict[str, dict[str, float]]:
    """The in-kernel counters of F2 without and with the warp vote, and of F3."""
    session = cd.Candidates(CASES[key]())
    function = session.lib.fused_counts
    function.argtypes = [
        ctypes.POINTER(cd.SamsegCall),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
    ]
    function.restype = ctypes.c_double
    out = (ctypes.c_double * session.lib.count_capacity())()
    result = {}
    print(f"\n{session.case.name}: in-kernel counts")
    for which, name in enumerate(("F2", "F2_sync", "F3")):
        function(ctypes.byref(session.call), which, out)
        result[name] = dict(zip(COUNT_NAMES, (float(value) for value in out), strict=True))
        print(
            f"  {name:8s} "
            + ", ".join(f"{label} {value:.0f}" for label, value in result[name].items())
        )
    return result


class Reference:
    """CPU `accumulate_samseg` and `vertex_grad` on the arrays of a case."""

    def __init__(self, case: cd.Case) -> None:
        self.positions = case.positions.cpu().numpy()
        self.simplices = case.simplices.cpu().numpy()
        self.alphas = case.alphas.cpu().numpy()
        self.mask = None if case.mask is None else case.mask.cpu().numpy()
        self.setup = tetvox.setup_simplices(self.positions, self.simplices)

    def evaluate(
        self, likelihoods: npt.NDArray[Any], evidence_floor: float
    ) -> tuple[float, npt.NDArray[Any], npt.NDArray[Any]]:
        """Cost, moments (S, 4, 3) and position gradient (N, 3)."""
        cost, moments = tetvox.accumulate_samseg(
            self.setup,
            self.simplices,
            self.alphas,
            likelihoods,
            evidence_floor=evidence_floor,
            mask=self.mask,
        )
        gradient = tetvox.vertex_grad(
            self.setup, self.simplices, moments, num_vertices=self.positions.shape[0]
        )
        return float(cost), moments, gradient


def relative_l2(value: npt.NDArray[Any], reference: npt.NDArray[Any]) -> float:
    reference = reference.astype(np.float64)
    norm = float(np.linalg.norm(reference))
    return float(np.linalg.norm(value.astype(np.float64) - reference)) / norm if norm > 0 else 0.0


def against_reference(
    session: cd.Candidates, name: str, reference: tuple[float, npt.NDArray[Any], npt.NDArray[Any]]
) -> dict[str, float]:
    """One complete evaluation of a candidate against the CPU result."""
    cost_cpu, moments_cpu, gradient_cpu = reference
    cost = session.evaluate(name)
    moments = session.moments.cpu().numpy()
    gradient = session.grad.cpu().numpy()
    return {
        "cost": cost,
        "cost_minus_cpu": cost - cost_cpu,
        "moments_rel_l2": relative_l2(moments, moments_cpu),
        "moments_max_abs": float(np.abs(moments.astype(np.float64) - moments_cpu).max()),
        "gradient_rel_l2": relative_l2(gradient, gradient_cpu),
        "gradient_max_abs": float(np.abs(gradient.astype(np.float64) - gradient_cpu).max()),
    }


def accuracy(key: str, dtype: torch.dtype, names: tuple[str, ...]) -> dict[str, Any]:
    """Every candidate against CPU `accumulate_samseg` on identical inputs."""
    case = CASES[key]().to(dtype)
    session = cd.Candidates(case)
    reference = Reference(case).evaluate(case.likelihoods.cpu().numpy(), case.evidence_floor)
    print(f"\n{case.name}, {dtype}: against CPU accumulate_samseg (cost {reference[0]:.9f})")
    result: dict[str, Any] = {"cpu_cost": reference[0]}
    for name in names:
        row = against_reference(session, name, reference)
        result[name] = row
        print(
            f"  {name:12s} cost - cpu {row['cost_minus_cpu']:+.3e}, moments rel L2 "
            f"{row['moments_rel_l2']:.2e} max abs {row['moments_max_abs']:.2e}, gradient rel L2 "
            f"{row['gradient_rel_l2']:.2e} max abs {row['gradient_max_abs']:.2e}"
        )
    return result


def spread(key: str, names: tuple[str, ...]) -> dict[str, dict[str, float]]:
    """How far repeated launches of a candidate differ: atomics commute, their rounding does not."""
    session = cd.Candidates(CASES[key]())
    result = {}
    print(f"\n{session.case.name}: spread over {SPREAD_LAUNCHES} launches")
    for name in names:
        costs, moments = [], []
        for _ in range(SPREAD_LAUNCHES):
            costs.append(session.evaluate(name))
            moments.append(session.moments.cpu().numpy().astype(np.float64))
        stack = np.stack(moments)
        result[name] = {
            "cost_range": max(costs) - min(costs),
            "moments_max_range": float((stack.max(axis=0) - stack.min(axis=0)).max()),
            "moments_elements_that_vary": int((stack.max(axis=0) != stack.min(axis=0)).sum()),
        }
        print(f"  {name:8s} " + ", ".join(f"{k} {v:.3e}" for k, v in result[name].items()))
    return result


def evidence() -> list[dict[str, Any]]:
    """Low mixtures: the float32 mixture (F) and the double one (F_zd) against the CPU.

    The likelihoods of the real snapshot are scaled down in float32, so that the mixture of
    every selected voxel approaches and then passes the float32 range.
    """
    case = cd.snapshot_case(None)
    session = cd.Candidates(case)
    reference = Reference(case)
    original = case.likelihoods.clone()
    rows = []
    print("\nlow evidence: likelihood scale, floor -> cost and gradient rel L2 against the CPU")
    for scale in EVIDENCE_SCALES:
        case.likelihoods.copy_(original * scale)
        likelihoods = case.likelihoods.cpu().numpy()
        for floor in EVIDENCE_FLOORS:
            cpu = reference.evaluate(likelihoods, floor)
            session.call = session.make_call(floor)
            row: dict[str, Any] = {"scale": scale, "floor": floor, "cpu_cost": cpu[0]}
            for name in ("F", "F_zd"):
                result = against_reference(session, name, cpu)
                row[name] = {key: result[key] for key in ("cost", "gradient_rel_l2")}
            rows.append(row)
            print(
                f"  scale {scale:7.0e} floor {floor:9.2e}: cpu {cpu[0]:.6e}, "
                f"float mixture {row['F']['cost']:.6e} "
                f"(gradient {row['F']['gradient_rel_l2']:.1e}), "
                f"double mixture {row['F_zd']['cost']:.6e} "
                f"(gradient {row['F_zd']['gradient_rel_l2']:.1e})"
            )
    return rows


def verify(keys: list[str]) -> dict[str, float]:
    """Rows and weights the fast path gets wrong on the cases and on distorted snapshots."""
    result = {}

    def check(name: str, case: cd.Case) -> None:
        session = cd.Candidates(case)
        function = session.lib.compare_fast_path
        function.argtypes = [ctypes.POINTER(cd.SamsegCall)]
        function.restype = ctypes.c_double
        result[name] = float(function(ctypes.byref(session.call)))
        skipped = int((session.setup.status != 0).sum())
        print(f"  {name:28s} mismatches {result[name]:.0f} ({skipped} simplices skipped)")

    print("\nfast row solver and weights against row_span and barycentric")
    for key in keys:
        if "mask" not in key and key != "snapshot44":
            check(key, CASES[key]())
    if "snapshot7" not in keys:
        return result
    case = cd.snapshot_case(None)
    original = case.positions.clone()
    for seed in JITTER_SEEDS:
        generator = torch.Generator(device=cd.DEVICE).manual_seed(seed)
        noise = torch.rand(original.shape, generator=generator, device=cd.DEVICE) - 0.5
        case.positions = original + 2 * JITTER_VOXELS * noise
        check(f"snapshot, jitter seed {seed}", case)
    for scale in POSITION_SCALES:
        case.positions = original * scale
        check(f"snapshot, positions x {scale}", case)
    return result


def properties() -> dict[str, Any]:
    """Rejected trials, and two simplices claiming every voxel (the precondition of ADR 0014)."""
    case = cd.snapshot_case(None)
    session = cd.Candidates(case)
    single = {name: session.evaluate(name) for name in ("R", "F")}
    single_moments = session.moments.cpu().numpy().astype(np.float64)
    result: dict[str, Any] = {"rejection": {}, "overlap": {}}

    # One inverted tetrahedron: every candidate must return +inf and zero moments.
    flipped = case.simplices.clone()
    flipped[0, :2] = case.simplices[0, :2].flip(0)
    inverted = cd.Candidates(cd.Case(**{**vars(case), "simplices": flipped}))
    print("\none inverted tetrahedron: cost, nonzero moments")
    for name in TIMED:
        inverted.moments.fill_(1)
        cost = inverted.evaluate(name)
        nonzero = int(torch.count_nonzero(inverted.moments))
        result["rejection"][name] = {"cost": cost, "nonzero_moments": nonzero}
        print(f"  {name:8s} {cost} {nonzero}")

    # Every tetrahedron twice. A fused traversal adds both claims; a raster keeps one racing
    # owner per voxel, so its split between the copies changes from launch to launch.
    twice = cd.Candidates(cd.Case(**{**vars(case), "simplices": case.simplices.repeat(2, 1)}))
    count = case.num_simplices
    print("\nevery tetrahedron twice: cost / single cost, copies against the single mesh")
    for name in ("R", "F"):
        costs, copies = [], []
        for _ in range(SPREAD_LAUNCHES):
            costs.append(twice.evaluate(name))
            copies.append(twice.moments.cpu().numpy().astype(np.float64))
        stack = np.stack(copies)
        result["overlap"][name] = {
            "cost_ratio": costs[0] / single[name],
            "cost_range": max(costs) - min(costs),
            "first_copy_rel_l2": relative_l2(stack[0, :count], single_moments),
            "second_copy_rel_l2": relative_l2(stack[0, count:], single_moments),
            "sum_of_copies_rel_l2": relative_l2(
                stack[0, :count] + stack[0, count:], single_moments
            ),
            "moments_elements_that_vary": int((stack.max(axis=0) != stack.min(axis=0)).sum()),
        }
        print(
            f"  {name:3s} " + ", ".join(f"{k} {v:.3e}" for k, v in result["overlap"][name].items())
        )
    return result


def peak(key: str, name: str) -> float:
    """Peak bytes of the default pool over complete evaluations, in this process."""
    session = cd.Candidates(CASES[key]())
    for _ in range(3):
        if name == "none":
            session.setup_op()
            session.vertex_grad_op()
            sync()
        else:
            session.evaluate(name)
    function = session.lib.pool_high_bytes
    function.restype = ctypes.c_double
    return float(function())


def peaks(key: str) -> dict[str, float]:
    """One process per candidate: the pool's high-water mark cannot be reset."""
    result = {}
    print(f"\n{key}: peak of the default pool, MiB")
    for name in ("none", *TIMED):
        output = subprocess.run(
            [sys.executable, __file__, "peak-one", key, "--candidate", name],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        result[name] = float(output.strip().splitlines()[-1]) / 2**20
        print(f"  {name:8s} {result[name]:8.1f}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("part", nargs="?", default="all")
    parser.add_argument("cases", nargs="*", default=list(CASES))
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--candidate", default="none")
    args = parser.parse_args()
    if args.part == "peak-one":
        print(peak(args.cases[0], args.candidate))
        return
    results: dict[str, Any] = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    wanted = lambda part: args.part in ("all", part)  # noqa: E731
    snapshot = "snapshot7" in args.cases
    if wanted("verify"):
        results.setdefault("verify", {}).update(verify(args.cases))
    if wanted("time"):
        results.setdefault("time", {}).update(
            {key: time_case(key, args.rounds) for key in args.cases}
        )
        if snapshot:
            results["time"]["snapshot7_float64"] = time_float64(args.rounds)
    if wanted("stages"):
        results.setdefault("stages", {}).update({key: stages_case(key) for key in args.cases})
    if wanted("counts"):
        results.setdefault("counts", {}).update({key: counts_case(key) for key in args.cases})
    if wanted("accuracy"):
        for key in args.cases:
            names = (*TIMED, "R_fast_zd", "F_zd") if key == "snapshot7" else TIMED
            results.setdefault("accuracy", {})[key] = accuracy(key, torch.float32, names)
        if snapshot:
            results["accuracy"]["snapshot7_float64"] = accuracy(
                "snapshot7", torch.float64, ("R_f64", "R_fast_f64", "F_f64")
            )
    if wanted("properties") and snapshot:
        results["properties"] = properties()
    if wanted("spread") and snapshot:
        results["spread"] = spread("snapshot7", TIMED)
    if wanted("evidence") and snapshot:
        results["evidence"] = evidence()
    if wanted("peak"):
        results.setdefault("peak_mib", {}).update({key: peaks(key) for key in args.cases})
    RESULTS.write_text(json.dumps(results, indent=1))
    print(f"\nwrote {RESULTS}")


if __name__ == "__main__":
    main()
