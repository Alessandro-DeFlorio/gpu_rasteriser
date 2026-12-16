"""CPU interpolation and its independent gradients on a supplied raster (ADR 0015).

Both gradients hold ownership fixed. An unowned sample or an entirely zero upstream
vector contributes zero even with nonfinite data. Otherwise every channel participates
in ordinary floating-point arithmetic, including individually zero components.
"""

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


def _check_allocation(op: str, channel_axis: int, *inputs: npt.NDArray[Any]) -> None:
    """Reject invalid layouts and CUDA inputs before allocating a potentially large output."""
    if channel_axis not in (-1, 0):
        raise ValueError("channel_axis must be -1 or 0")
    if any(_is_cuda(a) for a in inputs):
        raise TypeError(f"{op} requires CPU arrays")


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
        _check_allocation("interpolate", channel_axis, simplex_id, bary, simplices, values)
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


def interpolate_vjp_values(
    simplex_id: npt.NDArray[np.int32],
    bary: npt.NDArray[F],
    simplices: npt.NDArray[np.int32],
    grad_field: npt.NDArray[F],
    *,
    num_vertices: int,
    channel_axis: int = -1,
    out: npt.NDArray[F] | None = None,
    stream: int | None = None,
) -> npt.NDArray[F]:
    """Sum each sample's weighted field gradient into its incident vertex rows.

    Args:
        simplex_id: (*G,) int32 owner IDs or -1. G has rank 1 through D.
        bary: (*G, D) stored weights pi_1..pi_D for the same samples.
        simplices: (S, D + 1) int32 connectivity used to compute the raster.
        grad_field: (*G, C) or (C, *G) upstream gradients, float32 or float64 like bary.
        num_vertices: N including unused vertices. Required even with out.
        channel_axis: -1 for (*G, C) or 0 for (C, *G). All arrays must be C-contiguous.
        out: writable (N, C) array of the same dtype, disjoint from all inputs.
        stream: ignored on CPU.

    Returns:
        The (N, C) gradient, with zeros for unused vertices. Returns out itself when
        supplied, otherwise allocates like grad_field (NumPy or torch). Other CPU
        DLPack arrays can pass out. Use detached tensors only.

    Reconstructs pi_0 in the input dtype and sums in double precision before the final
    cast. Parallel addition order can affect the last bits. Each call overwrites out.
    """
    _reject_grad("simplex_id", simplex_id)
    _reject_grad("bary", bary)
    _reject_grad("simplices", simplices)
    _reject_grad("grad_field", grad_field)
    if out is None:
        _check_allocation(
            "interpolate_vjp_values", channel_axis, simplex_id, bary, simplices, grad_field
        )
        if num_vertices < 0:
            raise ValueError("num_vertices is negative")
        if len(grad_field.shape) != len(simplex_id.shape) + 1:
            raise ValueError("grad_field must have one channel axis in addition to the samples")
        out = _empty(grad_field, (num_vertices, grad_field.shape[channel_axis]))
    else:
        _reject_grad("out", out)
    _core.interpolate_vjp_values(
        simplex_id,
        bary,
        simplices,
        grad_field,
        num_vertices,
        channel_axis,
        out,
        _stream(grad_field, stream),
    )
    return out


def interpolate_vjp_bary(
    simplex_id: npt.NDArray[np.int32],
    simplices: npt.NDArray[np.int32],
    values: npt.NDArray[F],
    grad_field: npt.NDArray[F],
    *,
    channel_axis: int = -1,
    out: npt.NDArray[F] | None = None,
    stream: int | None = None,
) -> npt.NDArray[F]:
    """Differentiate the interpolated field with respect to the D stored weights.

    Args:
        simplex_id: (*G,) int32 owner IDs or -1. G has rank 1 through D.
        simplices: (S, D + 1) int32 connectivity used to compute the raster.
        values: (N, C) vertex values, float32 or float64.
        grad_field: (*G, C) or (C, *G) upstream gradients of the same dtype as values.
        channel_axis: -1 for (*G, C) or 0 for (C, *G). All arrays must be C-contiguous.
        out: writable (*G, D) array of the same dtype, disjoint from all inputs.
        stream: ignored on CPU.

    Returns:
        The (*G, D) gradient, zero where unowned and for C = 0. Returns out itself when
        supplied, otherwise allocates like grad_field (NumPy or torch). Other CPU
        DLPack arrays can pass out. Use detached tensors only.

    Each component is the dot product of values[m] - values[0] in local simplex order
    with the upstream gradient. Differences and sums use double precision. This
    operation reads no weights.
    """
    _reject_grad("simplex_id", simplex_id)
    _reject_grad("simplices", simplices)
    _reject_grad("values", values)
    _reject_grad("grad_field", grad_field)
    if out is None:
        _check_allocation(
            "interpolate_vjp_bary", channel_axis, simplex_id, simplices, values, grad_field
        )
        if len(simplices.shape) != 2:
            raise TypeError("simplices must be a matrix")
        dim = simplices.shape[1] - 1
        if dim not in (1, 2, 3):
            raise ValueError("the simplex dimension D must be 1, 2 or 3")
        out = _empty(grad_field, (*simplex_id.shape, dim))
    else:
        _reject_grad("out", out)
    _core.interpolate_vjp_bary(
        simplex_id, simplices, values, grad_field, channel_axis, out, _stream(grad_field, stream)
    )
    return out
