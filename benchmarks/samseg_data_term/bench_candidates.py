"""Phases 5A and 5A.1 of brief I5: complete evaluations of the CUDA accumulate_samseg candidates.

A complete evaluation is the public `setup_simplices` from the current positions, the candidate
(skipped simplices, data term, moments in the public format, cost on the host) and the public
`vertex_grad`, each allocating its own buffers from the default pool. Candidates are interleaved
in random order within a round, so that they share the state of the GPU (the laptop changes
clock with its load, and separate runs differ by up to 15 %).

Run (after build.sh):
    python benchmarks/samseg_data_term/bench_candidates.py              # everything
    python benchmarks/samseg_data_term/bench_candidates.py time adult7  # one part, some cases
Parts of Phase 5A: verify, time, stages, counts, accuracy, properties, spread, evidence, peak.
Parts of Phase 5A.1: layouts, classes, float64, ablation, resources.
Cases: snapshot<C> and adult<C> for C classes (snapshot7 is the real one, snapshot<C> elsewhere
synthetic), snapshot7_nomask, snapshot7_emptymask, coarse6, coarse48, long3.
Exits with status 1 if a check of verify or properties fails.
"""

import argparse
import ctypes
import json
import random
import re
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

# The candidates timed as complete evaluations; the rest of candidates.cu are variants and
# ablations.
TIMED = ("R", "R_fast", "M_fast", "F1_row", "F2_sync", "F3", "F", "F3s_p8")


def both_layouts(*names: str) -> tuple[str, ...]:
    """The names, and those of the same candidates with channels-first likelihoods."""
    return (*names, *(re.sub(r"(_f64)?$", r"_first\1", name, count=1) for name in names))


# Phase 5A.1. Interleaved within a case, both layouts together.
LAYOUT_NAMES = both_layouts("R", "R_fast", "F3", "F3_h0", "F3s_h0", "F3s_p8")
CLASS_NAMES = (
    *("R_fast", "F3", "F3_h0", "F3_c12", "F3_c16", "F3s_h0", "F3s_p8", "F3s_c12", "F3s_c16"),
    *("R_fast_first", "F3s_h0_first", "F3s_p8_first", "F3s_c12_first"),
)
CLASS_COUNTS = (7, 8, 9, 12, 16, 24, 32, 44)
FLOAT64_NAMES = both_layouts(
    *("R_fast_f64", "F3_f64", "F3_h4_f64", "F3_p4_f64", "F3_h0_f64"),
    *("F3s_p8_f64", "F3s_p4_f64", "F3s_h0_f64"),
)
ABLATION_NAMES = (
    *("F3", "F3s_p8", "F3s_pad800", "F3s_pad8192"),
    *("F3_first", "F3_one_class_first", "F3_window_first"),
    *("F3s_p8_first", "F3s_pad800_first", "F3s_pad8192_first"),
)
RESOURCE_NAMES = (
    *("F3", "F3_h0", "F3_p8", "F3_c8", "F3_c12", "F3_c16"),
    *("F3s_h0", "F3s_p8", "F3s_c8", "F3s_c12", "F3s_c16", "F3s_pad800", "F3s_pad8192"),
    *("F3_first", "F3_h0_first", "F3s_h0_first", "F3s_p8_first", "F3s_c12_first"),
    *(name for name in FLOAT64_NAMES if not name.startswith("R")),
)
# Checked against the CPU, for rejection and for their spread.
CHECKED = both_layouts("R", "R_fast", "F3", "F3_h0", "F3s_h0", "F3s_p8", "F3s_c8", "F3s_c12")
CHECKED_F64 = both_layouts("R_fast_f64", "F3_f64", "F3_h0_f64", "F3s_p4_f64", "F3s_h0_f64")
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
# Random rows per dimension for the comparison of the solvers (solver_check.hpp), and what each
# call counts there.
RANDOM_ROWS = 1 << 26
RANDOM_ROW_SEED = 0
TALLY_NAMES = (
    "mismatches",
    "scalar mismatches",
    "span checksum",
    "nonempty rows",
    "fallback rows",
    "long boxes",
    "wide operands",
    "saturated quotients",
    "ends next to 2^19",
)

CASES: dict[str, Callable[[], cd.Case]] = {
    "snapshot7": lambda: cd.snapshot_case(None),
    "snapshot44": lambda: cd.snapshot_case(44),
    "snapshot7_nomask": lambda: cd.snapshot_case(None, "none"),
    "snapshot7_emptymask": lambda: cd.snapshot_case(None, "empty"),
    "adult7": lambda: cd.adult_case(7),
    "adult44": lambda: cd.adult_case(44),
    "coarse6": lambda: cd.coarse_case(1, 7),
    "coarse48": lambda: cd.coarse_case(2, 7),
    "long3": lambda: cd.long_case(3),
}
# The cases of Phase 5A, and the default ones of the parts of Phase 5A.1.
TIMED_CASES = tuple(key for key in CASES if key != "long3")
LAYOUT_CASES = ("snapshot7", "snapshot8", "snapshot44", "adult8", "adult44")
CLASS_MESHES = ("snapshot", "adult")
ABLATION_CASES = ("snapshot7", "snapshot44", "adult8")
# The prototype reads the snapshot itself, with its mask.
PROTOTYPE_CHANNELS: dict[str, int | None] = {"snapshot7": None, "snapshot44": 44}


# Checks that failed in this run. The run goes on and exits with status 1.
FAILURES: list[str] = []


def expect(condition: bool, what: str) -> None:
    if not condition:
        FAILURES.append(what)
        print(f"  FAILED: {what}")


def make_case(key: str) -> cd.Case:
    """A named case, or snapshot<C> or adult<C> with C synthetic classes."""
    if key in CASES:
        return CASES[key]()
    match = re.fullmatch(r"(snapshot|adult)(\d+)", key)
    if match is None:
        raise SystemExit(f"unknown case {key}")
    channels = int(match.group(2))
    return cd.snapshot_case(channels) if match.group(1) == "snapshot" else cd.adult_case(channels)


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


def print_times(title: str, result: dict[str, dict[str, float]]) -> None:
    print(f"\n{title}: complete evaluation, median / p95 ms")
    for name, stats in result.items():
        print(f"  {name:26s} {stats['median_ms']:8.3f} {stats['p95_ms']:8.3f}")


def time_names(case: cd.Case, names: tuple[str, ...], rounds: int) -> dict[str, dict[str, float]]:
    """Complete evaluations of the named candidates in one interleaved session."""
    session = cd.Candidates(case)
    functions: dict[str, Callable[[], object]] = {
        name: (lambda name=name: session.evaluate(name)) for name in names
    }
    result = interleaved(functions, rounds)
    print_times(f"{case.name}, {case.positions.dtype}, {rounds} rounds", result)
    return result


def time_classes(mesh: str, counts: tuple[int, ...], rounds: int) -> dict[str, Any]:
    """The class sweep of one mesh, one session per class count.

    Beyond its cache a `c` candidate launches the kernel of `h0`, so it is not timed there.
    """
    result = {}
    for channels in counts:
        names = tuple(
            name
            for name in CLASS_NAMES
            if (cache := re.search(r"_c(\d+)", name)) is None or channels <= int(cache.group(1))
        )
        result[f"{mesh}{channels}"] = time_names(make_case(f"{mesh}{channels}"), names, rounds)
    return result


def resources() -> dict[str, dict[str, int]]:
    """Registers, memory and resident blocks of the F3 kernels on this device."""
    session = cd.Candidates(cd.coarse_case(1, 1))
    labels = ("registers", "local bytes", "shared bytes", "blocks per multiprocessor")
    print(f"\nkernels on {torch.cuda.get_device_name(cd.DEVICE)}: " + ", ".join(labels))
    result = {}
    for name in RESOURCE_NAMES:
        values = session.resources(name)
        result[name] = dict(zip(labels, values, strict=True))
        print(f"  {name:22s} " + " ".join(f"{value:7d}" for value in values))
    return result


def time_case(key: str, rounds: int) -> dict[str, Any]:
    """Complete evaluations of every timed candidate, and of the prototype where it runs."""
    session = cd.Candidates(make_case(key))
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
    print_times(f"{session.case.name}, {rounds} rounds", result)
    return result


def stages_case(key: str) -> dict[str, dict[str, float]]:
    """Median device ms between the stream events of each stage, profiled calls interleaved."""
    session = cd.Candidates(make_case(key))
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
    session = cd.Candidates(make_case(key))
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
        self, likelihoods: npt.NDArray[Any], evidence_floor: float, channel_axis: int = -1
    ) -> tuple[float, npt.NDArray[Any], npt.NDArray[Any]]:
        """Cost, moments (S, 4, 3) and position gradient (N, 3)."""
        cost, moments = tetvox.accumulate_samseg(
            self.setup,
            self.simplices,
            self.alphas,
            likelihoods,
            evidence_floor=evidence_floor,
            mask=self.mask,
            channel_axis=channel_axis,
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
    """The named candidates against CPU `accumulate_samseg` on identical inputs and layout."""
    case = make_case(key).to(dtype)
    session = cd.Candidates(case)
    cpu = Reference(case)
    result: dict[str, Any] = {}
    print(f"\n{case.name}, {dtype}: against CPU accumulate_samseg")
    for first in (False, True):
        chosen = [name for name in names if cd.is_channels_first(name) == first]
        if not chosen:
            continue
        likelihoods = session.likelihoods_first if first else case.likelihoods
        reference = cpu.evaluate(
            likelihoods.cpu().numpy(), case.evidence_floor, channel_axis=0 if first else -1
        )
        layout = "channels first" if first else "channels last"
        result[f"cpu_cost {layout}"] = reference[0]
        print(f"  {layout}, cost {reference[0]:.9f}")
        for name in chosen:
            row = against_reference(session, name, reference)
            result[name] = row
            print(
                f"  {name:18s} cost - cpu {row['cost_minus_cpu']:+.3e}, moments rel L2 "
                f"{row['moments_rel_l2']:.2e} max abs {row['moments_max_abs']:.2e}, gradient "
                f"rel L2 {row['gradient_rel_l2']:.2e} max abs {row['gradient_max_abs']:.2e}"
            )
    return result


def spread(key: str, dtype: torch.dtype, names: tuple[str, ...]) -> dict[str, dict[str, float]]:
    """How far repeated launches of a candidate differ: atomics commute, their rounding does not."""
    session = cd.Candidates(make_case(key).to(dtype))
    result = {}
    print(f"\n{session.case.name}, {dtype}: spread over {SPREAD_LAUNCHES} launches")
    for name in names:
        costs, moments = [], []
        for _ in range(SPREAD_LAUNCHES):
            costs.append(session.evaluate(name))
            moments.append(session.moments.cpu().numpy().astype(np.float64))
        stack = np.stack(moments)
        difference = stack.max(axis=0) - stack.min(axis=0)
        largest = float(np.abs(stack).max())
        result[name] = {
            "cost_range": max(costs) - min(costs),
            "moments_max_range": float(difference.max()),
            "moments_max_range_of_largest": float(difference.max()) / largest,
            "moments_elements_that_vary": int((difference != 0).sum()),
        }
        print(f"  {name:18s} " + ", ".join(f"{k} {v:.3e}" for k, v in result[name].items()))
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


def verify_random_rows(rows: int) -> dict[str, dict[str, int]]:
    """fast_row_span against row_span on random rows of 1D to 3D, on the device and on the host.

    Both check the same rows. The host library aborts on undefined behaviour.
    """
    result = {}
    print(f"\nfast row solver against row_span on {rows} random rows per dimension")
    for dim in (1, 2, 3):
        for where, library in cd.SOLVER_CHECK_LIBRARIES.items():
            function = ctypes.CDLL(str(library)).solver_check
            function.argtypes = [
                ctypes.c_int,
                ctypes.c_uint64,
                ctypes.c_int64,
                ctypes.POINTER(ctypes.c_uint64),
            ]
            out = (ctypes.c_uint64 * len(TALLY_NAMES))()
            expect(function(dim, RANDOM_ROW_SEED, rows, out) == 0, "the check runs")
            tallies = dict(zip(TALLY_NAMES, out, strict=True))
            result[f"{dim}D {where}"] = tallies
            print(f"  {dim}D {where:6s} " + ", ".join(f"{k} {v}" for k, v in tallies.items()))
            expect(tallies["mismatches"] == 0, f"{dim}D spans on the {where}")
            expect(tallies["scalar mismatches"] == 0, f"{dim}D operands on the {where}")
        same = result[f"{dim}D device"] == result[f"{dim}D host"]
        expect(same, f"{dim}D host and device agree on every count and on the spans")
    return result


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
        expect(result[name] == 0, f"fast rows and weights on {name}")

    print("\nfast row solver and weights against row_span and barycentric")
    for key in keys:
        if "mask" not in key and key != "snapshot44":
            check(key, make_case(key))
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


def expect_rejected(session: cd.Candidates, name: str, what: str) -> dict[str, float]:
    """A rejected trial returns +inf and clears moments that held something."""
    session.moments.fill_(1)
    cost = session.evaluate(name)
    nonzero = int(torch.count_nonzero(session.moments))
    expect(cost == float("inf") and nonzero == 0, f"{name} rejects {what}")
    return {"cost": cost, "nonzero_moments": nonzero}


def empty_grids(case: cd.Case, inverted: cd.Case) -> dict[str, Any]:
    """Grids without voxels: cost 0, or +inf with a skipped simplex, and zero moments.

    As CPU `accumulate_samseg` (ADR 0018, decision 4), which is evaluated too.
    """
    result: dict[str, Any] = {}
    channels = case.alphas.shape[1]
    print("\ngrids without voxels: cost, then cost with an inverted tetrahedron")
    for axis in range(3):
        shape = [8, 8, 8]
        shape[axis] = 0
        likelihoods = torch.empty((*shape, channels), device=cd.DEVICE)
        for source, wanted in ((case, 0.0), (inverted, float("inf"))):
            empty = cd.Case(**{**vars(source), "likelihoods": likelihoods, "mask": None})
            session = cd.Candidates(empty)
            reference = Reference(empty).evaluate(likelihoods.cpu().numpy(), empty.evidence_floor)
            expect(reference[0] == wanted and not reference[1].any(), f"CPU on grid {shape}")
            for name in CHECKED:
                session.moments.fill_(1)
                cost = session.evaluate(name)
                nonzero = int(torch.count_nonzero(session.moments))
                result.setdefault(name, []).append([shape, wanted, cost, nonzero])
                expect(cost == wanted and nonzero == 0, f"{name} on grid {shape}, not {wanted}")
    for name, rows in result.items():
        print(f"  {name:18s} " + ", ".join(f"{cost}" for _, _, cost, _ in rows))
    return result


def properties() -> dict[str, Any]:
    """Rejected trials, empty grids, and two simplices claiming every voxel (ADR 0014)."""
    case = cd.snapshot_case(None)
    session = cd.Candidates(case)
    overlapping = ("R", "F", "F3s_p8")
    single = {name: session.evaluate(name) for name in overlapping}
    single_moments = session.moments.cpu().numpy().astype(np.float64)
    result: dict[str, Any] = {"rejection": {}, "overlap": {}}

    # One inverted tetrahedron: every candidate must return +inf and zero moments.
    flipped = case.simplices.clone()
    flipped[0, :2] = case.simplices[0, :2].flip(0)
    inverted = cd.Case(**{**vars(case), "simplices": flipped})
    rejecting = cd.Candidates(inverted)
    print("\none inverted tetrahedron: cost, nonzero moments")
    for name in dict.fromkeys((*TIMED, *CHECKED)):
        row = expect_rejected(rejecting, name, "an inverted tetrahedron")
        result["rejection"][name] = row
        print(f"  {name:18s} {row['cost']} {row['nonzero_moments']}")
    del rejecting
    # The snapshot has voxels whose mixture is zero, so it is rejected without a floor.
    unfloored = cd.Candidates(cd.Case(**{**vars(case), "evidence_floor": 0.0}))
    for name in CHECKED:
        expect_rejected(unfloored, name, "a zero mixture")
    del unfloored
    result["empty_grids"] = empty_grids(case, inverted)

    # Every tetrahedron twice. A fused traversal adds both claims; a raster keeps one racing
    # owner per voxel, so its split between the copies changes from launch to launch.
    twice = cd.Candidates(cd.Case(**{**vars(case), "simplices": case.simplices.repeat(2, 1)}))
    count = case.num_simplices
    print("\nevery tetrahedron twice: cost / single cost, copies against the single mesh")
    for name in overlapping:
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
            f"  {name:6s} " + ", ".join(f"{k} {v:.3e}" for k, v in result["overlap"][name].items())
        )
    return result


def peak(key: str, name: str) -> float:
    """Peak bytes of the default pool over complete evaluations, in this process."""
    session = cd.Candidates(make_case(key))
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
    parser.add_argument("cases", nargs="*", help="default: the cases of the part")
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--random-rows", type=int, default=RANDOM_ROWS, help="per dimension")
    parser.add_argument("--names", nargs="+", default=(*CHECKED, *CHECKED_F64), help="accuracy")
    parser.add_argument("--candidate", default="none")
    args = parser.parse_args()
    if args.part == "peak-one":
        print(peak(args.cases[0], args.candidate))
        return
    results: dict[str, Any] = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}

    def wanted(part: str) -> bool:
        return args.part in ("all", part)

    cases = args.cases or TIMED_CASES
    snapshot = "snapshot7" in cases
    if wanted("verify"):
        results["verify_random_rows"] = verify_random_rows(args.random_rows)
        results.setdefault("verify", {}).update(verify(cases))
    if wanted("time"):
        results.setdefault("time", {}).update({key: time_case(key, args.rounds) for key in cases})
    if wanted("layouts"):
        results.setdefault("layouts", {}).update(
            {
                key: time_names(make_case(key), LAYOUT_NAMES, args.rounds)
                for key in args.cases or LAYOUT_CASES
            }
        )
    if wanted("classes"):
        for key in args.cases or CLASS_MESHES:
            mesh, count = re.fullmatch(r"([a-z]+)(\d*)", key).groups()  # type: ignore[union-attr]
            counts = (int(count),) if count else CLASS_COUNTS
            results.setdefault("classes", {}).update(time_classes(mesh, counts, args.rounds))
    if wanted("float64"):
        results.setdefault("float64", {}).update(
            {
                key: time_names(make_case(key).to(torch.float64), FLOAT64_NAMES, args.rounds)
                for key in args.cases or ["snapshot7"]
            }
        )
    if wanted("ablation"):
        results.setdefault("ablation", {}).update(
            {
                key: time_names(make_case(key), ABLATION_NAMES, args.rounds)
                for key in args.cases or ABLATION_CASES
            }
        )
    if wanted("resources"):
        results["resources"] = resources()
    if wanted("stages"):
        results.setdefault("stages", {}).update({key: stages_case(key) for key in cases})
    if wanted("counts"):
        results.setdefault("counts", {}).update({key: counts_case(key) for key in cases})
    if wanted("accuracy"):
        table = results.setdefault("accuracy", {})
        names = tuple(name for name in args.names if not name.endswith("_f64"))
        names_f64 = tuple(name for name in args.names if name.endswith("_f64"))
        for key in args.cases or CASES:
            if names:
                table.setdefault(key, {}).update(accuracy(key, torch.float32, names))
            if names_f64:
                table.setdefault(f"{key}_float64", {}).update(
                    accuracy(key, torch.float64, names_f64)
                )
    if wanted("properties") and snapshot:
        results["properties"] = properties()
    if wanted("spread") and snapshot:
        results["spread"] = spread("snapshot7", torch.float32, CHECKED)
        results["spread_float64"] = spread("snapshot7", torch.float64, CHECKED_F64)
    if wanted("evidence") and snapshot:
        results["evidence"] = evidence()
    if wanted("peak"):
        results.setdefault("peak_mib", {}).update({key: peaks(key) for key in cases})
    RESULTS.write_text(json.dumps(results, indent=1))
    print(f"\nwrote {RESULTS}")
    if FAILURES:
        raise SystemExit("failed checks: " + "; ".join(FAILURES))


if __name__ == "__main__":
    main()
