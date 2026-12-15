"""CPU interpolation of per-vertex values on a supplied raster (ADR 0015)."""

from typing import Any

import numpy as np
import numpy.typing as npt

from tetvox import _core
from tetvox._typing import F
from tetvox.raster import _empty, _reject_grad, _stream, _torch_cuda_of, _torch_of

_DLPACK_CUDA = 2  # DLDeviceType.kDLCUDA. Pinned host memory has a distinct device type.


def _is_cuda(array: npt.NDArray[Any]) -> bool:
    """Check the device without exporting the input or importing its framework."""
    if isinstance(array, np.ndarray):
        return False
    if _torch_of(array) is not None:
        return _torch_cuda_of(array) is not None
    return hasattr(array, "__dlpack_device__") and array.__dlpack_device__()[0] == _DLPACK_CUDA


def interpolate(
    simplex_id: npt.NDArray[np.int32],
    bary: npt.NDArray[F],
    simplices: npt.NDArray[np.int32],
    values: npt.NDArray[F],
    *,
    channel_axis: int = -1,
    out: npt.NDArray[F] | None = None,
    stream: int | None = None,
) -> npt.NDArray[F]:
    """Interpolate vertex values at the supplied samples, with zeros where unowned.

    Args:
        simplex_id: (*G,) int32 owner IDs or -1. G has rank 1 through D, so the samples
            can also be a slice or a gathered vector from a raster.
        bary: (*G, D) stored weights pi_1..pi_D for the same samples in the same order.
        simplices: (S, D + 1) int32 connectivity used to compute the raster.
        values: (N, C) vertex values, float32 or float64 like bary. C may be zero.
        channel_axis: -1 for (*G, C) or 0 for (C, *G). All arrays must be C-contiguous.
        out: writable field of the requested shape and dtype, disjoint from all inputs.
        stream: ignored on CPU.

    Returns:
        The field in the dtype of values. Returns out itself when supplied, otherwise
        allocates like values (NumPy or torch). Other CPU DLPack arrays can pass out.
        Use detached tensors only. This operation records no autograd graph.

    The CPU reconstructs pi_0 as one minus the sum of the stored weights in their
    dtype, without clamping. Weighted sums use double precision before the final cast.
    """
    _reject_grad("simplex_id", simplex_id)
    _reject_grad("bary", bary)
    _reject_grad("simplices", simplices)
    _reject_grad("values", values)
    if out is None:
        # Reject invalid layouts and CUDA inputs before allocating a potentially large field.
        if channel_axis not in (-1, 0):
            raise ValueError("channel_axis must be -1 or 0")
        if any(_is_cuda(a) for a in (simplex_id, bary, simplices, values)):
            raise TypeError("interpolate requires CPU arrays")
        # Slice so the binding can report an invalid rank even for scalar values.
        channels: tuple[int, ...] = values.shape[1:2]
        shape = (
            (*channels, *simplex_id.shape) if channel_axis == 0 else (*simplex_id.shape, *channels)
        )
        out = _empty(values, shape)
    else:
        _reject_grad("out", out)
    _core.interpolate(
        simplex_id, bary, simplices, values, channel_axis, out, _stream(values, stream)
    )
    return out
