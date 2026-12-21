"""ctypes bindings of the Phase 5A candidates (candidates.cu) and the benchmark cases.

Every candidate has the arguments of ADR 0018: a setup, a grid, connectivity, alphas,
likelihoods, an optional mask, the evidence floor and the moments to write. It returns the
cost as a host double after waiting for the stream.
"""

import ctypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import inputs
import numpy as np
import numpy.typing as npt
import torch

import tetvox

DEVICE = torch.device("cuda:0")
LIBRARY = inputs.OUT / "libsamseg_candidates.so"
ADULT_ATLAS = inputs.REPO / "atlases" / "adult_template" / "atlas_adult.npz"
# Seed of every synthetic likelihood tensor, as in bench_gpu.py.
LIKELIHOOD_SEED = 0
# The coarse cases of the K3 benchmark (benchmarks/k3_launchers.cu): Kuhn cubes covering 256^3.
COARSE_EXTENT = 256

_p = ctypes.c_void_p


class SamsegCall(ctypes.Structure):
    """Mirror of `SamsegCall` in candidates_common.cuh."""

    _fields_ = (
        ("num_simplices", ctypes.c_int64),
        ("normals", _p),
        ("offsets", _p),
        ("fractions", _p),
        ("bary_scale", _p),
        ("box_lo", _p),
        ("box_hi", _p),
        ("status", _p),
        ("shape", ctypes.c_int64 * 3),
        ("simplices", _p),
        ("num_vertices", ctypes.c_int64),
        ("alphas", _p),
        ("likelihoods", _p),
        ("num_channels", ctypes.c_int64),
        ("mask", _p),
        ("evidence_floor", ctypes.c_double),
        ("moments", _p),
        ("stream", _p),
    )


class StageTimes(ctypes.Structure):
    """Mirror of `StageTimes` in candidates_common.cuh."""

    _fields_ = (
        ("count", ctypes.c_int),
        ("host_ms", ctypes.c_double * 12),
        ("device_ms", ctypes.c_double * 12),
    )


@dataclass
class Case:
    """Device inputs of one workload: N vertices, S tetrahedra, C classes, grid (X, Y, Z)."""

    name: str
    positions: torch.Tensor  # (N, 3) real, image voxel space
    simplices: torch.Tensor  # (S, 4) int32
    alphas: torch.Tensor  # (N, C) real
    likelihoods: torch.Tensor  # (X, Y, Z, C) real
    mask: torch.Tensor | None  # (X, Y, Z) bool
    evidence_floor: float

    @property
    def shape(self) -> tuple[int, int, int]:
        x, y, z, _ = self.likelihoods.shape
        return x, y, z

    @property
    def num_vertices(self) -> int:
        return int(self.positions.shape[0])

    @property
    def num_simplices(self) -> int:
        return int(self.simplices.shape[0])

    def to(self, dtype: torch.dtype) -> "Case":
        """The same case with real arrays of another dtype."""
        return Case(
            self.name,
            self.positions.to(dtype),
            self.simplices,
            self.alphas.to(dtype),
            self.likelihoods.to(dtype),
            self.mask,
            self.evidence_floor,
        )


def _device(array: npt.NDArray[Any], dtype: torch.dtype) -> torch.Tensor:
    return torch.tensor(array, dtype=dtype, device=DEVICE)


def synthetic_likelihoods(
    shape: tuple[int, ...], channels: int, mask: npt.NDArray[np.bool_] | None
) -> npt.NDArray[np.float32]:
    """Uniform random float32 likelihoods, zero outside the mask (timing and conditioning only)."""
    rng = np.random.default_rng(LIKELIHOOD_SEED)
    likelihoods = rng.random((*shape, channels), dtype=np.float32)
    if mask is not None:
        likelihoods[~mask] = 0
    return likelihoods


def snapshot_case(channels: int | None, mask: str = "image") -> Case:
    """The real snapshot (local only): 7 real classes, or `channels` synthetic ones.

    mask: "image" for the snapshot's mask, "none" for no mask, "empty" for an all-false one.
    """
    raw = inputs.load()
    alphas, likelihoods = raw.alphas, raw.likelihoods
    if channels is not None:
        atlas = np.load(inputs.SOURCE / "atlas" / "atlas_level2.npz")
        alphas = atlas["alphas"][:, :channels]
        likelihoods = synthetic_likelihoods(raw.mask.shape, channels, raw.mask)
    selected = {"image": raw.mask, "none": None, "empty": np.zeros_like(raw.mask)}[mask]
    f32 = torch.float32
    name = f"snapshot, {alphas.shape[1]} classes{'' if channels is None else ' (synthetic)'}"
    return Case(
        name if mask == "image" else f"{name}, {mask} mask",
        _device(raw.positions, f32),
        torch.tensor(raw.simplices, device=DEVICE),
        _device(alphas, f32),
        _device(likelihoods, f32),
        None if selected is None else torch.tensor(selected, device=DEVICE),
        inputs.EVIDENCE_FLOOR,
    )


def merged_alphas(alphas: npt.NDArray[np.float32], channels: int) -> npt.NDArray[np.float32]:
    """Sum consecutive groups of classes, so that rows still add up to one."""
    groups = np.array_split(np.arange(alphas.shape[1]), channels)
    return np.stack([alphas[:, group].sum(axis=1) for group in groups], axis=1)


def adult_case(channels: int, atlas: Path = ADULT_ATLAS) -> Case:
    """The adult template on its own grid, no mask, synthetic likelihoods."""
    mesh = tetvox.load_atlas_npz(atlas).mesh
    shape = tuple(int(np.floor(extent)) + 1 for extent in mesh.positions.max(axis=0))
    f32 = torch.float32
    return Case(
        f"adult template, {channels} classes (synthetic)",
        _device(mesh.positions, f32),
        torch.tensor(mesh.simplices.astype(np.int32), device=DEVICE),
        _device(merged_alphas(mesh.values, channels), f32),
        _device(synthetic_likelihoods(shape, channels, None), f32),
        None,
        inputs.EVIDENCE_FLOOR,
    )


def coarse_case(cells: int, channels: int) -> Case:
    """`cells`^3 Kuhn cubes (6 tetrahedra each) covering 256^3 voxels, random alphas."""
    points = cells + 1
    grid = np.indices((points,) * 3).reshape(3, -1).T
    positions = np.ascontiguousarray(grid, dtype=np.float32) * (COARSE_EXTENT / cells)
    index = np.arange(points**3).reshape((points,) * 3)
    simplices = []
    for corner in np.indices((cells,) * 3).reshape(3, -1).T:
        for order in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
            path = [corner.copy()]
            for axis in order:
                path.append(path[-1].copy())
                path[-1][axis] += 1
            tet = [index[tuple(vertex)] for vertex in path]
            odd = sum(order[a] > order[b] for a in range(3) for b in range(a + 1, 3)) % 2 == 1
            if odd:
                tet[0], tet[1] = tet[1], tet[0]
            simplices.append(tet)
    rng = np.random.default_rng(LIKELIHOOD_SEED)
    alphas = rng.random((points**3, channels), dtype=np.float32)
    alphas /= alphas.sum(axis=1, keepdims=True)
    shape = (COARSE_EXTENT,) * 3
    return Case(
        f"{len(simplices)} tetrahedra on 256^3, {channels} classes (synthetic)",
        _device(positions, torch.float32),
        torch.tensor(np.array(simplices, dtype=np.int32), device=DEVICE),
        _device(alphas, torch.float32),
        _device(synthetic_likelihoods(shape, channels, None), torch.float32),
        None,
        inputs.EVIDENCE_FLOOR,
    )


class Candidates:
    """The candidate library and the buffers of one case."""

    def __init__(self, case: Case, library: Path = LIBRARY) -> None:
        self.case = case
        self.lib = ctypes.CDLL(str(library))
        self.setup = tetvox.setup_simplices(_array(case.positions), _array(case.simplices))
        dtype = case.positions.dtype
        self.suffix = "" if dtype == torch.float32 else "_f64"
        self.moments = torch.empty((case.num_simplices, 4, 3), dtype=dtype, device=DEVICE)
        self.grad = torch.empty((case.num_vertices, 3), dtype=dtype, device=DEVICE)
        # Kept alive here: the call record only holds addresses.
        self.mask = None if case.mask is None else case.mask.to(torch.uint8)
        self.call = self.make_call(case.evidence_floor)

    def make_call(self, evidence_floor: float) -> SamsegCall:
        case, s = self.case, self.setup
        call = SamsegCall()
        call.num_simplices = case.num_simplices
        for field in (
            "normals",
            "offsets",
            "fractions",
            "bary_scale",
            "box_lo",
            "box_hi",
            "status",
        ):
            setattr(call, field, getattr(s, field).data_ptr())
        call.shape = (ctypes.c_int64 * 3)(*case.shape)
        call.simplices = case.simplices.data_ptr()
        call.num_vertices = case.num_vertices
        call.alphas = case.alphas.data_ptr()
        call.likelihoods = case.likelihoods.data_ptr()
        call.num_channels = case.alphas.shape[1]
        call.mask = None if self.mask is None else self.mask.data_ptr()
        call.evidence_floor = evidence_floor
        call.moments = self.moments.data_ptr()
        call.stream = None
        return call

    def function(self, name: str) -> Any:  # noqa: ANN401
        function = getattr(self.lib, f"candidate_{name}")
        function.argtypes = [ctypes.POINTER(SamsegCall), ctypes.POINTER(StageTimes)]
        function.restype = ctypes.c_double
        return function

    def setup_op(self) -> None:
        """Step 1 of an evaluation: the public setup from the current positions."""
        case = self.case
        tetvox.setup_simplices(_array(case.positions), _array(case.simplices), out=self.setup)

    def vertex_grad_op(self) -> None:
        """Step 4 of an evaluation: the public position gradient, queued."""
        tetvox.vertex_grad(
            self.setup,
            _array(self.case.simplices),
            _array(self.moments),
            num_vertices=self.case.num_vertices,
            out=_array(self.grad),
        )

    def data_term(self, name: str, call: SamsegCall | None = None) -> float:
        """Steps 2 and 3: the candidate alone. Waits for the stream."""
        return float(self.function(name)(ctypes.byref(call or self.call), None))

    def evaluate(self, name: str) -> float:
        """One complete evaluation: from positions to the cost on the host and the gradient."""
        self.setup_op()
        cost = self.data_term(name)
        self.vertex_grad_op()
        torch.cuda.synchronize(DEVICE)
        return cost

    def stage_times(self, name: str) -> tuple[list[float], list[float]]:
        """Host and device milliseconds of each stage of one profiled call."""
        times = StageTimes()
        self.function(name)(ctypes.byref(self.call), ctypes.byref(times))
        return list(times.host_ms[: times.count]), list(times.device_ms[: times.count])


def _array(tensor: torch.Tensor) -> npt.NDArray[Any]:
    """Describe a tensor to tetvox's NumPy-typed wrappers (ADR 0009), without copying."""
    return tensor  # type: ignore[return-value]
