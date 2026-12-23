"""Interpolation and its gradients, with the fused SAMSEG cost.

Every operation runs on CPU or CUDA, where the arrays are.

The gradients hold ownership fixed. An unowned sample or an entirely zero upstream
vector contributes zero even with nonfinite data. Otherwise every channel participates
in ordinary floating-point arithmetic, including individually zero components.

The CUDA calls need all arrays on one device. They are asynchronous, except that
`accumulate_samseg` waits for its cost. They trust simplex_id in [-1, S) and simplices in
[0, N). In simplex_moments every nonnegative owner must name an OK simplex. Invalid device
indices are unchecked and may read or write out of bounds. Order and keep inputs and a
supplied out alive until the stream finishes. Float64 scatter results are unspecified if
finite terms can overflow in some addition order.
"""

import sys
from typing import Any

import numpy as np
import numpy.typing as npt

from tetvox import _core
from tetvox._typing import F
from tetvox.raster import (
    SimplexSetup,
    _arrays,
    _empty,
    _prepare_outputs,
    _reject_grad,
    _stream,
    _torch_cuda_of,
    _torch_of,
)

_DLPACK_CUDA = 2  # DLDeviceType.kDLCUDA. Pinned host memory has a distinct device type.


def _cuda_device(array: npt.NDArray[Any]) -> int | None:
    """Read the CUDA ordinal without exporting DLPack or importing the framework."""
    if isinstance(array, np.ndarray):
        return None
    if _torch_of(array) is not None:
        if _torch_cuda_of(array) is None:
            return None
        return int(array.get_device())
    if hasattr(array, "__dlpack_device__"):
        kind, index = array.__dlpack_device__()
        if kind == _DLPACK_CUDA:
            return int(index)
    return None


def _check_allocation(op: str, channel_axis: int, *inputs: npt.NDArray[Any]) -> None:
    """Reject incompatible inputs before allocating a potentially large output."""
    if channel_axis not in (-1, 0):
        raise ValueError("channel_axis must be -1 or 0")
    if not _core.cuda_enabled:
        _require_cpu(op, *inputs)
        return
    devices = {_cuda_device(a) for a in inputs}
    if len(devices) > 1:
        if None in devices:
            raise TypeError("cannot mix CPU and CUDA arrays")
        raise ValueError("the arrays are on different CUDA devices")


def _require_cpu(op: str, *inputs: npt.NDArray[Any]) -> None:
    if any(_cuda_device(a) is not None for a in inputs):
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
        stream: CUDA stream handle, defaulting to the current torch stream for torch
            CUDA values and stream 0 otherwise. Ignored on CPU.

    Returns:
        The field in the dtype of values. Returns out itself when supplied, otherwise
        allocates like values (NumPy or torch). Other DLPack arrays can pass out.
        Use detached tensors only. This operation records no autograd graph.

    Both backends reconstruct pi_0 in the input dtype without clamping. CPU weighted
    sums use double precision. CUDA uses the input dtype and may contract multiply-adds.

    CUDA is asynchronous. All arrays must be on the same device. The caller must
    ensure simplex_id is in [-1, S) and simplices in [0, N). Invalid device indices
    are unchecked and may read out of bounds. Use matching raster and mesh data.
    Order and keep inputs and supplied out alive until the stream finishes.
    """
    _reject_grad("simplex_id", simplex_id)
    _reject_grad("bary", bary)
    _reject_grad("simplices", simplices)
    _reject_grad("values", values)
    if out is None:
        _check_allocation(
            "interpolate",
            channel_axis,
            simplex_id,
            bary,
            simplices,
            values,
        )
        # Slice so the binding can report an invalid rank even for scalar values.
        channels: tuple[int, ...] = values.shape[1:2]
        shape = (
            (*channels, *simplex_id.shape) if channel_axis == 0 else (*simplex_id.shape, *channels)
        )
        out = _empty(values, shape)
        _prepare_outputs(stream, out)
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
        stream: CUDA stream handle, defaulting to the current torch stream for a torch
            CUDA grad_field and stream 0 otherwise. Ignored on CPU.

    Returns:
        The (N, C) gradient, with zeros for unused vertices. Returns out itself when
        supplied, otherwise allocates like grad_field (NumPy or torch). Other DLPack
        arrays can pass out. Use detached tensors only.

    Reconstructs pi_0 in the input dtype and sums in double precision before the final
    cast. Parallel addition order can affect the last bits. Each call overwrites out.

    CUDA is asynchronous under the module's index precondition. It widens each weight
    and upstream component before multiplying and adds atomically in double. A float32
    call uses a temporary of N * C doubles on the device.
    """
    _reject_grad("simplex_id", simplex_id)
    _reject_grad("bary", bary)
    _reject_grad("simplices", simplices)
    _reject_grad("grad_field", grad_field)
    if out is None:
        _check_allocation(
            "interpolate_vjp_values",
            channel_axis,
            simplex_id,
            bary,
            simplices,
            grad_field,
        )
        if num_vertices < 0:
            raise ValueError("num_vertices is negative")
        if len(grad_field.shape) != len(simplex_id.shape) + 1:
            raise ValueError("grad_field must have one channel axis in addition to the samples")
        out = _empty(grad_field, (num_vertices, grad_field.shape[channel_axis]))
        _prepare_outputs(stream, out)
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
        stream: CUDA stream handle, defaulting to the current torch stream for a torch
            CUDA grad_field and stream 0 otherwise. Ignored on CPU.

    Returns:
        The (*G, D) gradient, zero where unowned and for C = 0. Returns out itself when
        supplied, otherwise allocates like grad_field (NumPy or torch). Other DLPack
        arrays can pass out. Use detached tensors only.

    Each component is the dot product of values[m] - values[0] in local simplex order
    with the upstream gradient. This operation reads no weights. The CPU computes
    differences, products and sums in double precision.

    CUDA is asynchronous under the module's index precondition. It computes in the
    input dtype and may contract multiply-adds, so float32 results can differ from the
    CPU near cancellation. Repeated calls give identical bits. Use float64 arrays when
    the difference matters.
    """
    _reject_grad("simplex_id", simplex_id)
    _reject_grad("simplices", simplices)
    _reject_grad("values", values)
    _reject_grad("grad_field", grad_field)
    if out is None:
        _check_allocation(
            "interpolate_vjp_bary",
            channel_axis,
            simplex_id,
            simplices,
            values,
            grad_field,
        )
        if len(simplices.shape) != 2:
            raise TypeError("simplices must be a matrix")
        dim = simplices.shape[1] - 1
        if dim not in (1, 2, 3):
            raise ValueError("the simplex dimension D must be 1, 2 or 3")
        out = _empty(grad_field, (*simplex_id.shape, dim))
        _prepare_outputs(stream, out)
    else:
        _reject_grad("out", out)
    _core.interpolate_vjp_bary(
        simplex_id, simplices, values, grad_field, channel_axis, out, _stream(grad_field, stream)
    )
    return out


def _geometry_shape(setup: SimplexSetup[F]) -> tuple[int, int, int]:
    """Check the setup metadata used to size a new geometry output."""
    if len(setup.box_lo.shape) != 2 or len(setup.status.shape) != 1:
        raise TypeError("setup.box_lo must be a matrix and setup.status a vector")
    dim = setup.box_lo.shape[1]
    if dim not in (1, 2, 3):
        raise ValueError("the simplex dimension D must be 1, 2 or 3")
    count = setup.status.shape[0]
    if count > np.iinfo(np.int32).max:
        raise ValueError("num_simplices must lie in [0, 2^31 - 1]")
    shape = (count, dim + 1, dim)
    expected = (shape, (count, dim + 1), (count, dim + 1), (count,), (count, dim), (count, dim))
    arrays: tuple[npt.NDArray[Any], ...] = _arrays(setup)
    for array, axes in zip(arrays[:-1], expected, strict=True):
        if len(array.shape) != len(axes):
            raise TypeError("invalid SimplexSetup array rank")
        if array.shape != axes:
            raise ValueError("the SimplexSetup arrays disagree on the number of simplices or D")
    return shape


def simplex_moments(
    setup: SimplexSetup[F],
    simplex_id: npt.NDArray[np.int32],
    bary: npt.NDArray[F],
    grad_bary: npt.NDArray[F],
    *,
    out: npt.NDArray[F] | None = None,
    stream: int | None = None,
) -> npt.NDArray[F]:
    """Sum weighted barycentric gradients into (S, D + 1, D) corner moments.

    Args:
        setup: S simplex records from the same forward pass as the samples.
        simplex_id: (*G,) int32 owners or -1, with G of rank 1 through D.
        bary: (*G, D) stored weights, float32 or float64 like setup.
        grad_bary: (*G, D) upstream gradients in the same dtype.
        out: writable, disjoint (S, D + 1, D) output. All arrays must be C-contiguous.
        stream: CUDA stream handle, defaulting to the current torch stream for torch
            CUDA grad_bary and stream 0 otherwise. Ignored on CPU.

    Returns:
        The overwritten out or a new array like grad_bary (NumPy or detached torch).
        Other DLPack arrays can pass out. Empty and skipped simplex rows are zero.

    CPU rejects owners naming skipped records even for zero gradients. Unowned samples and
    entirely zero gradients contribute nothing. Reconstructs pi_0 in storage precision
    and widens both factors before multiplying and summing in double. Parallel summation
    can affect the last bits. CUDA is asynchronous under the module's owner precondition
    and uses a temporary of S * (D + 1) * D doubles for nonempty float32 reductions.
    """
    arrays = _arrays(setup)
    _reject_grad("setup", *arrays)
    _reject_grad("simplex_id", simplex_id)
    _reject_grad("bary", bary)
    _reject_grad("grad_bary", grad_bary)
    if out is None:
        _check_allocation(
            "simplex_moments",
            -1,
            *arrays,
            simplex_id,
            bary,
            grad_bary,
        )
        shape = _geometry_shape(setup)
        dim = shape[-1]
        if not 1 <= len(simplex_id.shape) <= dim:
            raise ValueError("simplex_id must have rank 1 through D")
        if bary.shape != (*simplex_id.shape, dim) or grad_bary.shape != bary.shape:
            raise ValueError("bary and grad_bary must have shape (*simplex_id.shape, D)")
        out = _empty(grad_bary, shape)
        _prepare_outputs(stream, out)
    else:
        _reject_grad("out", out)
    _core.simplex_moments(*arrays, simplex_id, bary, grad_bary, out, _stream(grad_bary, stream))
    return out


def accumulate_samseg(
    setup: SimplexSetup[F],
    simplices: npt.NDArray[np.int32],
    alphas: npt.NDArray[F],
    likelihoods: npt.NDArray[F],
    *,
    evidence_floor: float,
    mask: npt.NDArray[np.bool_] | None = None,
    channel_axis: int = -1,
    out: npt.NDArray[F] | None = None,
    stream: int | None = None,
) -> tuple[float, npt.NDArray[F]]:
    """Evaluate the SAMSEG cost and position-gradient moments during rasterisation.

    Each owned, selected voxel contributes -log(evidence_floor + sum_j pi_j * (alpha_j @ l)).
    Pass 0.0 for the unfloored objective. The finite nonnegative floor is added once per voxel.
    No raster, channel fields or value gradients are produced. Requires at most one owner per
    voxel, unchecked. If in doubt, check `count_claims(setup, grid)` first. The setup and
    simplices must describe the same mesh.

    Args:
        setup: S simplex records in dimension D, from setup_simplices.
        simplices: (S, D + 1) int32 vertex indices.
        alphas: (N, C) vertex values. Real arrays share the setup dtype, float32 or float64.
        likelihoods: (*grid, C) class likelihoods, or (C, *grid) for channel_axis=0.
        evidence_floor: nonnegative scalar added to the mixture before taking the logarithm.
        mask: optional boolean array of shape grid, selecting voxels for evaluation.
        channel_axis: -1 or 0. All arrays must be C-contiguous.
        out: writable (S, D + 1, D) moments, disjoint from the inputs.
        stream: CUDA stream handle, defaulting to the current torch stream for torch
            CUDA alphas and stream 0 otherwise. Ignored on CPU.

    Returns:
        The double cost and moments for vertex_grad. Returns out itself when given, otherwise
        allocates like alphas (NumPy or detached torch). Skipped simplices or nonpositive
        or nonfinite active evidence yield +inf and zero moments. Reject such trials before
        calling vertex_grad. Sums use double precision. Parallel reduction can change low bits.

    CUDA waits for the stream, because the cost is a Python float. It trusts simplices in
    [0, N) and that no voxel has two owners, which would count twice. Arithmetic per voxel
    uses the input dtype, where the CPU widens to double. A positive floor that is infinite
    or zero in that dtype raises ValueError (1e39 or 1e-300 with float32). With many classes
    channel_axis=-1 is faster. The call needs one double per moment and 8 KiB on the device,
    for float32 inputs, and only the 8 KiB for float64.
    """
    arrays = _arrays(setup)
    _reject_grad("setup", *arrays)
    _reject_grad("simplices", simplices)
    _reject_grad("alphas", alphas)
    _reject_grad("likelihoods", likelihoods)
    masks = () if mask is None else (mask,)
    _reject_grad("mask", *masks)
    if out is None:
        _check_allocation(
            "accumulate_samseg",
            channel_axis,
            *arrays,
            simplices,
            alphas,
            likelihoods,
            *masks,
        )
        out = _empty(alphas, _geometry_shape(setup))
        _prepare_outputs(stream, out)
    else:
        _reject_grad("out", out)
    cost = _core.accumulate_samseg(
        *arrays,
        simplices,
        alphas,
        likelihoods,
        mask,
        evidence_floor,
        channel_axis,
        out,
        _stream(alphas, stream),
    )
    return cost, out


def vertex_grad(
    setup: SimplexSetup[F],
    simplices: npt.NDArray[np.int32],
    moments: npt.NDArray[F],
    *,
    num_vertices: int,
    out: npt.NDArray[F] | None = None,
    stream: int | None = None,
) -> npt.NDArray[F]:
    """Apply the snapped inverse transpose and scatter to vertex positions.

    Args:
        setup: S simplex records from the same forward pass as the moments.
        simplices: (S, D + 1) int32 vertex indices, including valid indices for skipped rows.
        moments: (S, D + 1, D) corner moments, float32 or float64 like setup.
        num_vertices: N including unused vertices. Required even with out.
        out: writable, disjoint (N, D) output. All arrays must be C-contiguous.
        stream: CUDA stream handle, defaulting to the current torch stream for torch
            CUDA moments and stream 0 otherwise. Ignored on CPU.

    Returns:
        The overwritten out or a new array like moments (NumPy or detached torch).
        Other DLPack arrays can pass out. Unused vertex rows are zero.

    Each active corner contributes -A^-T m. Skipped simplices and entirely zero corner
    rows contribute nothing. Products and sums use double precision. Parallel summation
    can affect the last bits. CUDA is asynchronous under the module's index precondition
    and uses a temporary of N * D doubles for nonempty float32 reductions.
    """
    arrays = _arrays(setup)
    _reject_grad("setup", *arrays)
    _reject_grad("simplices", simplices)
    _reject_grad("moments", moments)
    if out is None:
        _check_allocation("vertex_grad", -1, *arrays, simplices, moments)
        shape = _geometry_shape(setup)
        dim = shape[-1]
        if num_vertices < 0:
            raise ValueError("num_vertices is negative")
        if num_vertices > sys.maxsize // np.dtype(np.float64).itemsize // dim:
            raise ValueError("array size overflow")
        if len(simplices.shape) != 2 or len(moments.shape) != 3:
            raise TypeError("simplices must be a matrix and moments must have rank 3")
        if simplices.shape != shape[:2] or moments.shape != shape:
            raise ValueError("simplices and moments must agree with setup on num_simplices and D")
        out = _empty(moments, (num_vertices, dim))
        _prepare_outputs(stream, out)
    else:
        _reject_grad("out", out)
    _core.vertex_grad(*arrays, simplices, moments, num_vertices, out, _stream(moments, stream))
    return out
