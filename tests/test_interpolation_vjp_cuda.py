"""Asynchronous CUDA interpolation gradients against the CPU and the NumPy oracle (ADR 0017).

Op 8 scatters widened products with double atomics, so repeated launches can differ in their
last bits. Op 9 computes in the input dtype and is deterministic.
"""

import math
from pathlib import Path
from typing import NamedTuple, cast
from unittest.mock import patch

import _common
import numpy as np
import pytest
from conftest import kuhn_grid
from test_interpolation import ATLAS_SAMPLES, DIMS, SEED
from test_interpolation_cpu import AXES, DTYPES, Array, DLPackArray, Indices
from test_interpolation_cuda import (
    LANE_CHANNELS,
    LANE_SAMPLES,
    REPEATS,
    lane_gather,
    native_bound,
)
from test_interpolation_vjp_cpu import (
    CANCELLATION_SCALE,
    FAN_IN,
    Case,
    make_case,
    oracle,
    reduction_interval,
)
from test_raster_cuda import active_bytes, collect_dropped_blocks, keep_busy, to_gpu, to_host

import tetvox

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(
    not (tetvox.cuda_enabled and torch.cuda.is_available()),
    reason="needs a CUDA build of tetvox and a CUDA device",
)

# ADR 0017 D5: a vertex row above its noise floor keeps an L1 ratio of at least 1 - 1e-5.
L1_RATIO_SLACK = 1e-5
# Additional per-launch float64 regression check for the 44-channel 3D grid and
# the sampled adult atlas only. Phase 3D measured at most 2.15e-16 across three GPUs.
GRID_ATLAS_L2 = 1e-15


class Guards(NamedTuple):
    """Scatter metrics and limits derived from the elementwise interval."""

    rows_above_floor: int
    l1_ratio: float  # Smallest over the rows above their noise floor.
    rel_l2: float
    rel_l2_limit: float
    cosine_gap: float  # 1 - cosine of the angle to the reference.
    cosine_gap_limit: float
    signed_bias: float
    signed_bias_limit: float


def aggregate_guards(result: Array, reference: Array, lower: Array, upper: Array) -> Guards:
    """Derive every aggregate guard of ADR 0017 D5 from the elementwise interval.

    Let e be the largest deviation from the unrounded reference that the interval allows.
    Each limit below follows from |result - reference| <= e, so none needs its own tolerance.
    The fixture must carry signal: a row above its noise floor and ||e|| < ||reference||.
    """
    wide = result.astype(np.float64)
    d = wide - reference
    e = np.maximum(upper.astype(np.float64) - reference, reference - lower.astype(np.float64))

    # The two L1 norms of a row differ by at most the row sum of e. Dividing that sum by
    # the slack gives the noise floor above which the ratio must hold.
    reference_l1, result_l1 = np.abs(reference).sum(axis=1), np.abs(wide).sum(axis=1)
    above = reference_l1 > e.sum(axis=1) / L1_RATIO_SLACK
    assert above.any()
    ratios = np.minimum(reference_l1, result_l1)[above] / np.maximum(reference_l1, result_l1)[above]
    assert (ratios >= 1 - L1_RATIO_SLACK).all()

    rr, dd, ee, rd = (
        float(np.sum(a * b)) for a, b in ((reference, reference), (d, d), (e, e), (reference, d))
    )
    assert dd <= ee < rr
    # Seen from the origin, a ball of radius ||e|| around the reference subtends
    # sin(angle) <= ||e|| / ||reference||. Lagrange's identity gives sin^2 from the small
    # difference d. Forming the cosine from the two vectors would cancel to rounding noise.
    sin2 = max(rr * dd - rd * rd, 0.0) / (rr * (rr + 2 * rd + dd))
    sin2_limit = ee / rr
    assert sin2 <= sin2_limit
    reference_sum = float(np.abs(reference).sum())
    bias, bias_limit = float(d.sum()) / reference_sum, float(e.sum()) / reference_sum
    assert abs(bias) <= bias_limit
    return Guards(
        int(above.sum()),
        float(ratios.min()),
        math.sqrt(dd / rr),
        math.sqrt(sin2_limit),
        sin2 / (1 + math.sqrt(1 - sin2)),
        sin2_limit / (1 + math.sqrt(1 - sin2_limit)),
        bias,
        bias_limit,
    )


class Measured(NamedTuple):
    """What a fixture measured, for docs/knowledge/rasteriser-cuda.md."""

    guards: Guards | None  # Of the last launch.
    spread: float  # Op 8: largest elementwise max - min over the launches.
    values_error: float  # Largest |op 8 - reference|.
    bary_error: float  # Largest |op 9 - reference|.


def positive_zeros(array: Array) -> bool:
    return not array.tobytes().strip(b"\0")


def check_vjps(
    ids: Indices,
    bary: Array,
    simplices: Indices,
    values: Array,
    upstream: Array,
    axis: int,
    *,
    signal: bool = True,
    float64_limit: float | None = None,
) -> Measured:
    """Launch both ops REPEATS times and apply the layers of ADR 0017 D5.

    upstream is (*G, C). signal selects the aggregate guards, which need rows above
    their noise floor.
    """
    n, channels = values.shape
    expected = oracle(ids, bary, simplices, values, upstream, axis)
    grad = expected.grad
    lower, upper = reduction_interval(
        expected.values, expected.value_scale, expected.fan_in, grad.dtype
    )
    cpu_values = tetvox.interpolate_vjp_values(
        ids, bary, simplices, grad, num_vertices=n, channel_axis=axis
    )
    cpu_bary = tetvox.interpolate_vjp_bary(ids, simplices, values, grad, channel_axis=axis)
    assert ((lower <= cpu_values) & (cpu_values <= upper)).all()

    g_ids, g_bary, g_simplices, g_values, g_grad = (
        to_gpu(a) for a in (ids, bary, simplices, values, grad)
    )
    unused = expected.fan_in[:, 0] == 0
    low: Array | None = None
    high: Array | None = None
    first_bary: Array | None = None
    gv: Array | None = None
    gb: Array | None = None
    guards = None
    for _ in range(REPEATS):
        # The first launch allocates. Later ones must overwrite poisoned outputs.
        for out in (gv, gb):
            if out is not None:
                torch.as_tensor(out).fill_(torch.nan)
        new_values = tetvox.interpolate_vjp_values(
            g_ids, g_bary, g_simplices, g_grad, num_vertices=n, channel_axis=axis, out=gv
        )
        new_bary = tetvox.interpolate_vjp_bary(
            g_ids, g_simplices, g_values, g_grad, channel_axis=axis, out=gb
        )
        assert isinstance(new_values, torch.Tensor) and isinstance(new_bary, torch.Tensor)
        assert new_values.device == new_bary.device == torch.as_tensor(g_grad).device
        assert (gv is None or new_values is gv) and (gb is None or new_bary is gb)
        gv, gb = new_values, new_bary

        result = to_host(gv)
        assert result.shape == (n, channels) and result.dtype == grad.dtype
        assert ((lower <= result) & (result <= upper)).all()
        assert positive_zeros(result[unused])
        low = result if low is None else np.minimum(low, result)
        high = result if high is None else np.maximum(high, result)
        if signal:
            guards = aggregate_guards(result, expected.values, lower, upper)
            if grad.dtype == np.float64 and float64_limit is not None:
                assert guards.rel_l2 <= float64_limit

        steps = to_host(gb)
        assert steps.shape == bary.shape and steps.dtype == grad.dtype
        first_bary = steps if first_bary is None else first_bary
        assert steps.tobytes() == first_bary.tobytes()

    assert low is not None and high is not None and first_bary is not None
    assert positive_zeros(first_bary[ids < 0])
    assert np.isfinite(low).all() and np.isfinite(high).all() and np.isfinite(first_bary).all()
    # A difference, a product and at most C - 1 additions per path, all in the input dtype.
    bound = native_bound(expected.bary_scale, channels + 1, grad.dtype)
    actual = first_bary.astype(np.float64)
    for target in (expected.bary, cpu_bary):
        assert (np.abs(actual - target) <= bound).all()
    deviation = np.maximum(high - expected.values, expected.values - low)
    return Measured(
        guards,
        float(np.max(high.astype(np.float64) - low, initial=0)),
        float(np.max(deviation, initial=0)),
        float(np.max(np.abs(actual - expected.bary), initial=0)),
    )


@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("channels", [0, 1, 7, 44])
def test_grid(dim: int, dtype: type[np.floating], axis: int, channels: int) -> None:
    # Shared faces, repeated owners, unowned layers, zero upstream slabs and an unused vertex.
    positions, simplices = kuhn_grid(2, dim)
    setup = tetvox.setup_simplices((positions * 3).astype(dtype), simplices)
    ids, bary = tetvox.rasterize(setup, (7,) * dim)
    rng = np.random.default_rng(SEED)
    values = rng.uniform(-1, 1, (len(positions) + 1, channels)).astype(dtype)
    grad = rng.uniform(-1, 1, (*ids.shape, channels)).astype(dtype)
    grad[::2] = 0
    limit = GRID_ATLAS_L2 if dim == 3 and channels == 44 else None
    check_vjps(ids, bary, simplices, values, grad, axis, signal=channels > 0, float64_limit=limit)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("channels", LANE_CHANNELS)
def test_lane_dispatch_boundaries(dtype: type[np.floating], axis: int, channels: int) -> None:
    # Too few samples for the aggregate guards. The elementwise interval, the op 9 bound and
    # the repeated launches still apply.
    rng = np.random.default_rng(SEED)
    for samples in LANE_SAMPLES:
        ids, bary, simplices, vertices = lane_gather(dtype, samples)
        values = rng.uniform(-1, 1, (vertices, channels)).astype(dtype)
        grad = rng.uniform(-1, 1, (samples, channels)).astype(dtype)
        grad[2::3] = 0  # Inactive samples between the active ones of a warp.
        check_vjps(ids, bary, simplices, values, grad, axis, signal=False)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("axis", AXES)
def test_slice_and_gather(dtype: type[np.floating], axis: int) -> None:
    positions, simplices = _common.kuhn_grid(2, 3, scale=3, jitter=0.5, seed=SEED)
    setup = tetvox.setup_simplices(positions.astype(dtype), simplices)
    ids, bary = tetvox.rasterize(setup, (7, 6, 5))
    rng = np.random.default_rng(SEED)
    values = rng.normal(size=(len(positions), 4)).astype(dtype)
    grad = rng.normal(size=(*ids.shape, 4)).astype(dtype)
    check_vjps(ids[2], bary[2], simplices, values, grad[2], axis)
    # Unordered samples with a repeat and an unowned one.
    take = [4, 0, 4, -1]
    check_vjps(
        ids.ravel()[take],
        bary.reshape(-1, 3)[take],
        simplices,
        values,
        grad.reshape(-1, 4)[take],
        axis,
    )


@pytest.mark.parametrize("dtype", DTYPES)
def test_adult_atlas(adult_atlas: Path, dtype: type[np.floating]) -> None:
    mesh = tetvox.load_atlas_npz(adult_atlas, dtype=dtype).mesh
    setup = tetvox.setup_simplices(mesh.positions, mesh.simplices)
    ids, bary = tetvox.rasterize(setup, tuple(int(v) for v in mesh.positions.max(axis=0)))
    rng = np.random.default_rng(SEED)
    take = rng.choice(ids.size, ATLAS_SAMPLES, replace=False)
    grad = rng.uniform(-1, 1, (ATLAS_SAMPLES, mesh.values.shape[1])).astype(dtype)
    for axis in AXES:
        check_vjps(
            ids.ravel()[take],
            bary.reshape(-1, 3)[take],
            mesh.simplices,
            mesh.values,
            grad,
            axis,
            float64_limit=GRID_ATLAS_L2,
        )


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("axis", AXES)
def test_cancellation_and_high_fan_in(dtype: type[np.floating], axis: int) -> None:
    # Both results cancel to rounding noise, far below the noise floor of the aggregate
    # guards. The elementwise interval and the launch spread still apply.
    rng = np.random.default_rng(SEED)
    ids = np.zeros(FAN_IN, np.int32)
    simplices = np.array([[0, 1]], np.int32)
    half = FAN_IN // 2
    bary = np.tile(rng.random((half, 1)).astype(dtype), (2, 1))
    u = rng.uniform(-1, 1, (half, 3)).astype(dtype) * CANCELLATION_SCALE
    grad = np.concatenate((u, -u))
    check_vjps(ids, bary, simplices, np.ones((2, 3), dtype), grad, axis, signal=False)
    # The same cancellation across channels instead of samples.
    values = np.tile(rng.uniform(-1, 1, (2, half)).astype(dtype), (1, 2))
    across = grad[:, 0][None, :]
    check_vjps(ids[:1], bary[:1], simplices, values, across, axis, signal=False)
    # Several samples of that width, one of them inactive, ending inside a warp.
    rows = np.tile(across, (5, 1)) * np.array([[1], [-2], [0], [0.5], [3]], dtype)
    check_vjps(ids[:5], bary[:5], simplices, values, rows, axis, signal=False)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("shape", [(3, 0), (0,), (2, 4)])
@pytest.mark.parametrize("vertices", [0, 3])
def test_empty_and_unowned(
    shape: tuple[int, ...], vertices: int, axis: int, dtype: type[np.floating]
) -> None:
    ids = np.full(shape, -1, np.int32)
    bary = np.full((*shape, 2), np.nan, dtype)
    values = np.full((vertices, 3), np.nan, dtype)
    grad = np.full((*shape, 3), np.nan, dtype)
    measured = check_vjps(ids, bary, np.empty((0, 3), np.int32), values, grad, axis, signal=False)
    assert measured.spread == measured.values_error == measured.bary_error == 0


def test_empty_tensor_with_large_leading_extents() -> None:
    shape = (2**31, 2**32, 0)  # Leading product overflows int64 before the zero extent.
    ids = torch.empty(shape, dtype=torch.int32, device="cuda")
    bary = torch.empty((*shape, 3), device="cuda")
    simplices = torch.empty((0, 4), dtype=torch.int32, device="cuda")
    grad = torch.empty((*shape, 2), device="cuda")
    out = torch.full((2, 2), torch.nan, device="cuda")
    df = tetvox.interpolate_vjp_values(ids, bary, simplices, grad, num_vertices=2, out=out)
    assert positive_zeros(to_host(df))
    assert tetvox.interpolate_vjp_bary(ids, simplices, df, grad).shape == (*shape, 3)


def test_scatter_widens_and_bary_is_native() -> None:
    eps = np.finfo(np.float32).eps
    tiny = np.finfo(np.float32).smallest_subnormal
    ids = to_gpu(np.zeros(4, np.int32))
    segments = to_gpu(np.array([[0, 1]], np.int32))

    # pi_0 rounds to zero on the first sample and goes negative on the second.
    bary = np.array([[0.5, 0.5, eps / 4], [0.5, 0.5, eps]], np.float32)
    gv = to_host(
        tetvox.interpolate_vjp_values(
            ids[:2],
            to_gpu(bary),
            to_gpu(np.array([[0, 1, 2, 3]], np.int32)),
            to_gpu(np.eye(2, dtype=np.float32)),
            num_vertices=4,
        )
    )
    np.testing.assert_array_equal(gv[0], [0, -eps])
    np.testing.assert_array_equal(gv[1:], bary.T)

    # Op 8 keeps the low bits of (1 + eps)^2 and four quarter subnormals, as on the CPU.
    weights = to_gpu(np.array([[1 + eps], [1]], np.float32))
    u = np.array([[1 + eps], [-(1 + 2 * eps)]], np.float32)
    gv = to_host(
        tetvox.interpolate_vjp_values(ids[:2], weights, segments, to_gpu(u), num_vertices=2)
    )
    assert gv[1, 0] == eps * eps
    quarters = to_gpu(np.full((4, 1), 0.25, np.float32))
    smallest = to_gpu(np.full((4, 1), tiny, np.float32))
    gv = to_host(tetvox.interpolate_vjp_values(ids, quarters, segments, smallest, num_vertices=2))
    assert gv[1, 0] == tiny

    # Op 9 rounds each float32 difference, product and sum. The CPU widens first and keeps
    # eps^2, the 1 of (2^24 - (-1)) - 2^24 and the four quarter subnormals. Float64 inputs
    # recover all three on CUDA.
    cases = [
        (np.array([[0, 0], [1 + eps, 1]], np.float32), u.T, eps * eps),
        (np.array([[-1, 0], [2**24, -(2**24)]], np.float32), np.ones((1, 2), np.float32), 1),
        (np.array([[0] * 4, [tiny] * 4], np.float32), np.full((1, 4), 0.25, np.float32), tiny),
    ]
    for values, grad, widened in cases:
        cpu = tetvox.interpolate_vjp_bary(to_host(ids[:1]), to_host(segments), values, grad)
        np.testing.assert_array_equal(cpu, [[widened]])
        for dtype, native in ((np.float32, 0), (np.float64, widened)):
            gb = tetvox.interpolate_vjp_bary(
                ids[:1], segments, to_gpu(values.astype(dtype)), to_gpu(grad.astype(dtype))
            )
            np.testing.assert_array_equal(to_host(gb), [[native]])


@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_nonfinite_masking(dtype: type[np.floating], axis: int) -> None:
    # The NumPy formula evaluates owned samples even with zero upstream. Test this rule alone.
    ids = np.array([-1, 0, 1, 2], np.int32)
    simplices = np.arange(6, dtype=np.int32).reshape(3, 2)
    bary = np.array([[np.nan], [np.nan], [np.inf], [0.5]], dtype)
    values = np.array([[0, 0], [np.nan, np.inf], [0, 0], [np.inf, 1], [1, 0], [2, 3]], dtype)
    u = np.array([[np.inf, np.nan], [0, -0.0], [0, 1], [np.nan, 0]], dtype)
    grad = to_gpu(np.ascontiguousarray(np.moveaxis(u, -1, axis)))
    gv = to_host(
        tetvox.interpolate_vjp_values(
            to_gpu(ids), to_gpu(bary), to_gpu(simplices), grad, num_vertices=6, channel_axis=axis
        )
    )
    gb = to_host(
        tetvox.interpolate_vjp_bary(
            to_gpu(ids), to_gpu(simplices), to_gpu(values), grad, channel_axis=axis
        )
    )
    assert positive_zeros(gv[:2])
    np.testing.assert_array_equal(
        gv[2:], [[np.nan, -np.inf], [np.nan, np.inf], [np.nan, 0], [np.nan, 0]]
    )
    assert positive_zeros(gb[:2])
    assert np.isnan(gb[2:]).all()


@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_nonfinite_masking_across_lanes(dtype: type[np.floating], axis: int) -> None:
    # At this width float32 op 9 shares a sample between four lanes. The whole upstream
    # vector must decide, also when its only nonzero component is on another lane than the
    # nonfinite value. Fifteen samples end inside a warp.
    channels, high = 24, 23  # Channel 0 is on the first lane and channel 23 on the last.
    simplices = np.array([[0, 1], [2, 3]], np.int32)
    values = np.zeros((4, channels), dtype)
    values[1, 0] = np.inf
    values[3] = np.arange(1, channels + 1)
    # Zero vector over infinite data, a nonzero and a NaN far from it, and an unowned sample.
    ids = np.tile(np.array([0, 0, 1, 1, -1], np.int32), 3)
    bary = np.tile(np.array([[np.nan], [0.25], [0.25], [0.25], [np.nan]], dtype), (3, 1))
    pattern = np.zeros((5, channels), dtype)
    pattern[0, 5] = -0.0
    pattern[1, high] = pattern[2, high] = 2
    pattern[3, high] = np.nan
    pattern[4] = np.nan
    grad = to_gpu(np.ascontiguousarray(np.moveaxis(np.tile(pattern, (3, 1)), -1, axis)))
    gb = to_host(
        tetvox.interpolate_vjp_bary(
            to_gpu(ids), to_gpu(simplices), to_gpu(values), grad, channel_axis=axis
        )
    ).reshape(3, 5)
    assert positive_zeros(gb[:, [0, 4]])
    # The zero component over the infinite difference gives NaN once the vector is nonzero.
    assert np.isnan(gb[:, [1, 3]]).all()
    np.testing.assert_array_equal(gb[:, 2], 2 * (high + 1))
    gv = to_host(
        tetvox.interpolate_vjp_values(
            to_gpu(ids), to_gpu(bary), to_gpu(simplices), grad, num_vertices=4, channel_axis=axis
        )
    )
    assert positive_zeros(gv[:, :high])
    np.testing.assert_array_equal(gv[:, high], [4.5, 1.5, np.nan, np.nan])


@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_weights_overflowing_to_infinite_pi0(dtype: type[np.floating], axis: int) -> None:
    # Finite stored weights whose sum overflows give pi_0 = -inf. A zero component of a
    # nonzero upstream vector must then add NaN at vertex 0 only, and nothing for a zero vector.
    huge = np.finfo(dtype).max
    ids = np.array([0, 0], np.int32)
    bary = np.array([[huge, huge], [huge, huge]], dtype)
    simplices = np.array([[0, 1, 2]], np.int32)
    u = np.array([[0, 1], [-0.0, 0]], dtype)
    grad = np.ascontiguousarray(np.moveaxis(u, -1, axis))
    cpu = tetvox.interpolate_vjp_values(
        ids, bary, simplices, grad, num_vertices=3, channel_axis=axis
    )
    np.testing.assert_array_equal(cpu, [[np.nan, -np.inf], [0, huge], [0, huge]])
    gpu = tetvox.interpolate_vjp_values(
        *(to_gpu(a) for a in (ids, bary, simplices, grad)), num_vertices=3, channel_axis=axis
    )
    np.testing.assert_array_equal(to_host(gpu), cpu)


@pytest.fixture(
    params=[("values", np.float32), ("values", np.float64), ("bary", np.float32)],
    ids=lambda param: f"{param[0]}-{param[1].__name__}",
)
def case(request: pytest.FixtureRequest) -> Case:
    """The exact CPU segment on the device. Float32 op 8 also exercises its double temporary."""
    name, dtype = request.param
    op, inputs, expected = make_case(name)
    arrays = [to_gpu(a if a.dtype == np.int32 else a.astype(dtype)) for a in inputs]
    return op, arrays, expected.astype(dtype)


def new_out(expected: Array, fill: float = 7) -> Array:
    return to_gpu(np.full_like(expected, fill))


def test_validation_before_writing(case: Case) -> None:
    op, inputs, expected = case
    out = new_out(expected)
    grad = torch.as_tensor(inputs[-1])
    with pytest.raises(ValueError, match="channel_axis"):
        op(*inputs, channel_axis=1, out=out)
    with pytest.raises(ValueError, match="grad_field"):
        op(*inputs, channel_axis=0, out=out)
    for bad_grad in (grad[:2], grad.reshape(2, 3), grad.reshape(-1)):
        with pytest.raises(ValueError, match="grad_field"):
            op(*inputs[:-1], bad_grad, out=out)
    with pytest.raises(ValueError, match="simplex_id"):
        op(torch.as_tensor(inputs[0])[:, None], *inputs[1:], out=out)
    with pytest.raises(ValueError, match=r"grad_values|grad_bary"):
        op(*inputs, out=torch.as_tensor(out).reshape(-1)[:2].reshape(2, 1))
    narrow = [
        torch.as_tensor(a)[:, :1].contiguous() if a.dtype == torch.int32 and a.ndim == 2 else a
        for a in map(torch.as_tensor, inputs)
    ]
    with pytest.raises(ValueError, match="dimension"):
        op(*narrow, out=out)
    with pytest.raises(TypeError):
        op(*inputs[:-1], grad.to(torch.float16), out=out)
    with pytest.raises(TypeError):
        op(*inputs[:-1], grad.T.contiguous().T, out=out)
    for array in (grad, torch.as_tensor(out)):
        array.requires_grad_()
        with pytest.raises(TypeError, match="requires grad"):
            op(*inputs, out=out)
        array.requires_grad_(False)
    np.testing.assert_array_equal(to_host(out), 7)
    assert op(*inputs[:-1], grad.clone().requires_grad_().detach(), out=out) is out
    np.testing.assert_array_equal(to_host(out), expected)


def test_num_vertices_is_required_and_checked() -> None:
    _, inputs, expected = make_case("values")
    arrays = [to_gpu(a) for a in inputs]
    out = new_out(expected)
    with pytest.raises(TypeError, match="num_vertices"):
        tetvox.interpolate_vjp_values(*arrays, out=out)  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="num_vertices"):
        tetvox.interpolate_vjp_values(*arrays, num_vertices=4, out=out)
    with pytest.raises(ValueError, match="num_vertices"):
        tetvox.interpolate_vjp_values(*arrays, num_vertices=-1)
    np.testing.assert_array_equal(to_host(out), 7)


def test_overlapping_and_adjacent_storage(case: Case) -> None:
    op, inputs, expected = case
    grad = torch.as_tensor(inputs[-1])
    before = to_host(grad).tobytes()
    # The float64 scatter would otherwise zero an input before reading it. Place each input
    # in turn at the start of one buffer, with an output that starts in its last element.
    for k, array in enumerate(map(torch.as_tensor, inputs)):
        size = array.numel() * array.element_size()
        start = (size - 1) // expected.itemsize * expected.itemsize
        buffer = torch.zeros(start + expected.nbytes, dtype=torch.uint8, device="cuda")
        source = buffer[:size].view(array.dtype).reshape(array.shape).copy_(array)
        alias = buffer[start:].view(grad.dtype).reshape(expected.shape)
        original = to_host(buffer).tobytes()
        with pytest.raises(ValueError, match="overlap"):
            op(*inputs[:k], source, *inputs[k + 1 :], out=alias)
        assert to_host(buffer).tobytes() == original
    storage = torch.empty(grad.numel() + expected.size, dtype=grad.dtype, device="cuda")
    neighbour = storage[: grad.numel()].reshape(grad.shape).copy_(grad)
    out = storage[grad.numel() :].reshape(expected.shape)
    assert op(*inputs[:-1], neighbour, out=out) is out
    np.testing.assert_array_equal(to_host(out), expected)
    assert to_host(neighbour).tobytes() == before


def test_other_dlpack_framework(case: Case) -> None:
    op, inputs, expected = case
    arrays = [cast(Array, DLPackArray(a)) for a in inputs]
    with pytest.raises(TypeError, match="pass out="):
        op(*arrays)
    storage = new_out(expected)
    out = cast(Array, DLPackArray(storage))
    assert op(*arrays, out=out) is out
    np.testing.assert_array_equal(to_host(storage), expected)


@pytest.mark.parametrize("explicit", [False, True])
def test_asynchronous_stream(case: Case, explicit: bool) -> None:
    check_asynchronous_stream(case, explicit)


def check_asynchronous_stream(case: Case, explicit: bool) -> None:
    op, inputs, expected = case
    out = op(*inputs)
    torch.as_tensor(out).fill_(7)
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    keep_busy(stream)
    if explicit:
        op(*inputs, out=out, stream=stream.cuda_stream)
    else:
        with torch.cuda.stream(stream):
            op(*inputs, out=out)
    before = to_host(out)
    assert not stream.query()
    np.testing.assert_array_equal(before, 7)
    stream.synchronize()
    np.testing.assert_array_equal(to_host(out), expected)


def test_explicit_writer_orders_and_records_new_output(case: Case) -> None:
    check_explicit_writer_orders_and_records_new_output(case)


def check_explicit_writer_orders_and_records_new_output(case: Case) -> None:
    op, inputs, expected = case
    writer, allocator = torch.cuda.Stream(), torch.cuda.Stream()
    collect_dropped_blocks()
    with torch.cuda.stream(allocator):
        # Warm up both streams, then arrange a pending fill in recycled storage.
        op(*inputs, stream=writer.cuda_stream)
        writer.synchronize()
        old = torch.empty(expected.shape, dtype=torch.as_tensor(inputs[-1]).dtype, device="cuda")
        pointer = old.data_ptr()
        keep_busy(allocator)
        old.fill_(7)
        del old
        result = op(*inputs, stream=writer.cuda_stream)
        reused = torch.as_tensor(result).data_ptr() == pointer
        allocator.synchronize()
        writer.synchronize()
        np.testing.assert_array_equal(to_host(result), expected)
        held = active_bytes()
        del result
        assert active_bytes() == held
        collect_dropped_blocks()
        assert active_bytes() < held
    if not reused:
        pytest.skip("torch did not recycle the storage with a pending fill")


def test_capture_and_replay(case: Case) -> None:
    check_capture_and_replay(case)


def check_capture_and_replay(case: Case) -> None:
    op, inputs, expected = case
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        out = op(*inputs)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            op(*inputs, out=out)
        torch.as_tensor(inputs[-1]).mul_(2)
        torch.as_tensor(out).fill_(7)
        graph.replay()
        np.testing.assert_array_equal(to_host(out), 2 * expected)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA devices")
def test_multi_gpu(case: Case) -> None:
    op, here, expected = case
    with torch.cuda.device(0):
        inputs = [to_gpu(to_host(a), "cuda:1") for a in here]
        with patch("tetvox.interpolation._empty") as empty:
            with pytest.raises(ValueError, match="different CUDA devices"):
                op(*inputs[:-1], to_gpu(to_host(here[-1]), "cuda:0"))
            empty.assert_not_called()
        out = to_gpu(np.full_like(expected, 7), "cuda:0")
        # A wrong shape must fail before Scope even checks the arrays' device IDs.
        with pytest.raises(ValueError, match=r"grad_values|grad_bary"):
            op(*inputs, out=torch.as_tensor(out).reshape(-1)[:2].reshape(2, 1))
        with pytest.raises(ValueError, match="different CUDA devices"):
            op(*inputs, out=out)
        np.testing.assert_array_equal(to_host(out), 7)
        np.testing.assert_array_equal(to_host(op(*inputs)), expected)
        assert torch.cuda.current_device() == 0
