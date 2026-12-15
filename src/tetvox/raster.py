"""Rasterisation ops (ADR 0009, 0010): per-simplex setup, then ownership and barycentrics.

Each function wraps the C++ op of the same name. Arrays are passed through without conversion; a
wrong dtype, layout, device or number of array dimensions raises `TypeError`, and invalid values
(including shapes that disagree with the simplex dimension) raise `ValueError` (ADR 0008). With
`out=None` the outputs are allocated for numpy arrays and for torch tensors, on the device of the
input; other frameworks pass `out=`.

Every op works for D = 1, 2 and 3 (segments, triangles, tetrahedra); D is read from the arrays.
Grids are in voxel index space: voxel (i_0, ..., i_{D-1}) has its centre at that integer point, and
position column d is grid axis d (C order, the last axis fastest; ADR 0007, 0010).

The backend follows the arrays (ADR 0012). CUDA arrays must share one device (`ValueError`
otherwise). Results agree bit for bit on inputs supported by both backends.

CUDA `locate` and `rasterize` require at most one claim per voxel centre after snapping and
skipping. Holes are allowed. The tie-break resolves shared faces of a valid tiling. Multiple
claims cause concurrent writes and are unsupported. No winner, agreement between IDs and
weights, or CPU/GPU parity is guaranteed. To check for overlap, call `count_claims` directly
on the setup before requesting owners.

A CUDA op queues work on `stream`, a raw `cudaStream_t` handle. For torch tensors, `None` uses
the device's current stream (following `with torch.cuda.stream(s):`). Other frameworks default
to stream 0. CPU ops ignore `stream`. On CUDA, `locate`, `rasterize` and `count_claims` return
without waiting. `setup_simplices` and `barycentrics` wait for validation before queuing writes.
`count_skipped` waits for the counts. Read outputs on the same stream or synchronise it first.
A CUDA failure raises `RuntimeError`.

The ops record no autograd graph. A torch tensor that requires grad raises `TypeError`. Pass
`tensor.detach()`. With an explicit CUDA stream, tetvox still allocates torch outputs on the
device's current stream. A different writer waits on the device for earlier uses of that
storage (`wait_stream`). Each output records the writer (`Tensor.record_stream`) to prevent
later reuse if dropped before the write finishes. Callers must order access to their inputs
and `out=` buffers and keep them alive until the stream finishes using them.

Writes to torch `out=` buffers bypass PyTorch's version counters. Do not overwrite storage
needed for backward, including through detached aliases. Tensors with a lazy negative flag
(`tensor.is_neg()`) are unsupported. Use `tensor.resolve_neg()` for inputs and a regular
writable tensor for `out=`.
"""

import sys
from dataclasses import dataclass
from enum import IntEnum
from types import ModuleType
from typing import Any, Final, Generic, NamedTuple

import numpy as np
import numpy.typing as npt

from tetvox import _core
from tetvox._typing import F

DEFAULT_SNAP_BITS: Final[int] = _core.default_snap_bits
"""k of ADR 0006: vertices are snapped to multiples of 2**-k voxel."""

MAX_SNAP_BITS: Final[int] = _core.max_snap_bits
"""Largest accepted `snap_bits` (ADR 0009)."""


class SimplexStatus(IntEnum):
    """Classification of a simplex by `setup_simplices` (ADR 0008)."""

    OK = 0
    INVERTED = 1
    OUTSIDE_WINDOW = 2


class SkippedSimplices(NamedTuple):
    """Number of simplices of each skipped status."""

    inverted: int
    outside_window: int


@dataclass(frozen=True)
class SimplexSetup(Generic[F]):
    """Per-simplex record written by `setup_simplices` (ADR 0009, 0010): T simplices of dimension D.

    For a simplex whose status is not OK, every field other than `status` is unspecified.

    Attributes:
        normals: (T, D + 1, D) int64 inward face normals n_j, in lattice units of 2**-k voxel.
        offsets: (T, D + 1) int64 plane offsets c_j, with the ownership tie-break folded in.
        fractions: (T, D + 1) F, f_j in [0, 1].
        bary_scale: (T,) F, 2**k / D; n_j * bary_scale is the gradient of pi_j in voxel units.
        box_lo: (T, D) int64 integer origin O = ceil(min q / 2**k), not clipped to any grid.
        box_hi: (T, D) int64 floor(max q / 2**k).
        status: (T,) uint8 `SimplexStatus` values.
    """

    normals: npt.NDArray[np.int64]
    offsets: npt.NDArray[np.int64]
    fractions: npt.NDArray[F]
    bary_scale: npt.NDArray[F]
    box_lo: npt.NDArray[np.int64]
    box_hi: npt.NDArray[np.int64]
    status: npt.NDArray[np.uint8]


_SetupArrays = tuple[
    npt.NDArray[np.int64],
    npt.NDArray[np.int64],
    npt.NDArray[F],
    npt.NDArray[F],
    npt.NDArray[np.int64],
    npt.NDArray[np.int64],
    npt.NDArray[np.uint8],
]


def _arrays(setup: SimplexSetup[F]) -> _SetupArrays[F]:
    """The fields of `setup` in declaration order, as the C++ ops take them."""
    s = setup
    return (s.normals, s.offsets, s.fractions, s.bary_scale, s.box_lo, s.box_hi, s.status)


def _torch_of(array: object) -> ModuleType | None:
    """The torch module if `array` is a torch tensor, else None.

    torch is optional and never imported here: a tensor can only come from a caller who has
    imported it.
    """
    torch = sys.modules.get("torch")
    return torch if torch is not None and isinstance(array, torch.Tensor) else None


def _empty(
    like: npt.NDArray[Any], shape: tuple[int, ...], dtype: npt.DTypeLike | None = None
) -> npt.NDArray[Any]:
    """An uninitialised output in the framework of `like` and on its device: numpy or torch.

    `dtype` is a numpy dtype; `None` means the dtype of `like`.
    """
    if isinstance(like, np.ndarray):
        return np.empty(shape, dtype=like.dtype if dtype is None else dtype)
    torch = _torch_of(like)
    if torch is None:
        raise TypeError(f"cannot allocate outputs for {type(like).__name__}; pass out=")
    torch_dtype = like.dtype if dtype is None else getattr(torch, np.dtype(dtype).name)
    out: npt.NDArray[Any] = torch.empty(shape, dtype=torch_dtype, device=like.device)
    return out


def _torch_cuda_of(array: npt.NDArray[Any]) -> ModuleType | None:
    """The torch module if `array` is a torch tensor on a CUDA device, else None."""
    torch = _torch_of(array)
    on_cuda = torch is not None and array.is_cuda  # type: ignore[attr-defined]  # a tensor
    return torch if on_cuda else None


def _stream(like: npt.NDArray[Any], stream: int | None) -> int:
    """The `cudaStream_t` handle of a call (ADR 0012): `stream` if given, else the current stream
    of the device of a torch CUDA tensor, else the default stream 0."""
    if stream is not None:
        return stream
    torch = _torch_cuda_of(like)
    if torch is not None:
        handle: int = torch.cuda.current_stream(like.device).cuda_stream
        return handle
    return 0


def _prepare_outputs(stream: int | None, *outputs: npt.NDArray[Any]) -> None:
    """Order explicit CUDA writes to newly allocated torch outputs against storage reuse.

    The allocator may recycle blocks with writes still pending on torch's current stream.
    Make the writer wait once for those earlier uses, even for write-only outputs. Recording
    each output separately keeps torch from reusing it later while the writer is still busy.
    """
    torch = _torch_cuda_of(outputs[0])
    if stream is None or torch is None:
        return
    device = outputs[0].device
    # Handle 0 is the default stream; ExternalStream(0) would make a new stream instead.
    writer = (
        torch.cuda.default_stream(device)
        if stream == 0
        else torch.cuda.ExternalStream(stream, device=device)
    )
    allocation_stream = torch.cuda.current_stream(device)
    if writer.cuda_stream != allocation_stream.cuda_stream:
        writer.wait_stream(allocation_stream)
    for output in outputs:
        output.record_stream(writer)  # type: ignore[attr-defined]  # a tensor


def _reject_grad(what: str, *arrays: npt.NDArray[Any]) -> None:
    """Raises `TypeError` if a torch tensor among `arrays` requires grad (ADR 0012).

    The ops record no autograd graph, and without this check such a tensor would be read as if it
    were detached: nanobind exports it through `to_dlpack`, which does not refuse it.
    """
    for array in arrays:
        if _torch_of(array) is not None and array.requires_grad:  # type: ignore[attr-defined]
            raise TypeError(f"{what} requires grad; pass tensor.detach()")


def _dim(setup: SimplexSetup[F]) -> int:
    """The simplex dimension D of `setup`."""
    return int(setup.box_lo.shape[1])


def setup_simplices(
    positions: npt.NDArray[F],
    simplices: npt.NDArray[np.int32],
    *,
    snap_bits: int = DEFAULT_SNAP_BITS,
    out: SimplexSetup[F] | None = None,
    stream: int | None = None,
) -> SimplexSetup[F]:
    """Snap the vertices to 2**-snap_bits voxel, classify every simplex and compute its record.

    Args:
        positions: (N, D) float32 or float64 vertex positions in voxel index space, D in 1, 2, 3.
        simplices: (T, D + 1) int32 vertex indices; simplices must be positively oriented,
            det[v_1 - v_0, ..., v_D - v_0] > 0 in axis order.
        snap_bits: k, in [0, MAX_SNAP_BITS]. Ownership and barycentrics use the snapped mesh, so
            an interpolated field is off by at most ||grad g||_1 * 2**-(k+1) at a voxel (see
            docs/knowledge/snapping-and-interpolation-error.md); a larger k shrinks the error and
            the window of voxels a simplex may span (ADR 0008, 0010).
        out: a `SimplexSetup` for T simplices of dimension D, of the dtype of `positions`, to write
            into.
        stream: the CUDA stream of the call (module docstring); the same for every op.

    Returns:
        The record (`out` if given). Nonpositive snapped determinants are flagged as inverted.
        `count_skipped` reports skipped simplices. Even with zero skips, two identical
        positively oriented simplices can claim the same voxel centres.
    """
    _reject_grad("positions", positions)
    _reject_grad("simplices", simplices)
    if out is None:
        num, dim = simplices.shape[0], positions.shape[1]
        out = SimplexSetup(
            normals=_empty(positions, (num, dim + 1, dim), np.int64),
            offsets=_empty(positions, (num, dim + 1), np.int64),
            fractions=_empty(positions, (num, dim + 1)),
            bary_scale=_empty(positions, (num,)),
            box_lo=_empty(positions, (num, dim), np.int64),
            box_hi=_empty(positions, (num, dim), np.int64),
            status=_empty(positions, (num,), np.uint8),
        )
        _prepare_outputs(stream, *_arrays(out))
    else:
        _reject_grad("a field of out", *_arrays(out))
    _core.setup_simplices(
        positions, simplices, snap_bits, *_arrays(out), _stream(positions, stream)
    )
    return out


def count_skipped(setup: SimplexSetup[F], *, stream: int | None = None) -> SkippedSimplices:
    """Number of inverted (or degenerate) and out-of-window simplices in `setup`."""
    _reject_grad("a field of setup", *_arrays(setup))
    inverted, outside_window = _core.count_skipped(setup.status, _stream(setup.status, stream))
    return SkippedSimplices(inverted, outside_window)


def locate(
    setup: SimplexSetup[F],
    shape: tuple[int, ...],
    *,
    out: npt.NDArray[np.int32] | None = None,
    stream: int | None = None,
) -> npt.NDArray[np.int32]:
    """The simplex owning each voxel centre: `shape` (D extents) int32, -1 where none does.

    CUDA requires at most one claim per centre after snapping and skipping. If in doubt,
    check `count_claims(setup, shape)` first. Multiple writers race.
    """
    _reject_grad("a field of setup", *_arrays(setup))
    if out is None:
        out = _empty(setup.status, shape, np.int32)
        _prepare_outputs(stream, out)
    else:
        _reject_grad("out", out)
    _core.locate(*_arrays(setup), out, _stream(setup.status, stream))
    return out


def barycentrics(
    setup: SimplexSetup[F],
    simplex_id: npt.NDArray[np.int32],
    *,
    out: npt.NDArray[F] | None = None,
    stream: int | None = None,
) -> npt.NDArray[F]:
    """Barycentrics pi_1..pi_D of each voxel centre in the simplex `simplex_id` names.

    Returns:
        (*simplex_id.shape, D) in the dtype of `setup`; 0 where `simplex_id` is -1. Pass
        `simplex_id` from `locate`.
    """
    _reject_grad("a field of setup", *_arrays(setup))
    _reject_grad("simplex_id", simplex_id)
    if out is None:
        out = _empty(setup.fractions, (*simplex_id.shape, _dim(setup)))
        _prepare_outputs(stream, out)
    else:
        _reject_grad("out", out)
    _core.barycentrics(*_arrays(setup), simplex_id, out, _stream(setup.status, stream))
    return out


def rasterize(
    setup: SimplexSetup[F],
    shape: tuple[int, ...],
    *,
    out: tuple[npt.NDArray[np.int32], npt.NDArray[F]] | None = None,
    stream: int | None = None,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[F]]:
    """`locate` and `barycentrics` in one pass, equal to them bit for bit on supported inputs.

    CUDA requires at most one claim per centre after snapping and skipping. If in doubt,
    check `count_claims(setup, shape)` first. Racing writes can mix IDs and weights.

    Returns:
        simplex_id `shape` int32, -1 where unowned, and bary (*shape, D) pi_1..pi_D in the dtype
        of `setup`, 0 where unowned.
    """
    _reject_grad("a field of setup", *_arrays(setup))
    if out is None:
        out = (
            _empty(setup.status, shape, np.int32),
            _empty(setup.fractions, (*shape, _dim(setup))),
        )
        _prepare_outputs(stream, *out)
    else:
        _reject_grad("a tensor of out", *out)
    _core.rasterize(*_arrays(setup), *out, _stream(setup.status, stream))
    return out


def count_claims(
    setup: SimplexSetup[F],
    shape: tuple[int, ...],
    *,
    out: npt.NDArray[np.int32] | None = None,
    stream: int | None = None,
) -> npt.NDArray[np.int32]:
    """Count claims at each voxel centre (`shape` int32), including overlaps.

    A tiling gives 1, a hole gives 0. Check for counts above 1 before CUDA `locate` or
    `rasterize` when unique ownership is uncertain.
    """
    _reject_grad("a field of setup", *_arrays(setup))
    if out is None:
        out = _empty(setup.status, shape, np.int32)
        _prepare_outputs(stream, out)
    else:
        _reject_grad("out", out)
    _core.count_claims(*_arrays(setup), out, _stream(setup.status, stream))
    return out
