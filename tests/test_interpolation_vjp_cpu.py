"""Independent CPU interpolation VJPs against the unchanged NumPy pilot (ADR 0015)."""

from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import NamedTuple, cast
from unittest.mock import patch

import _common
import interpolation_reference as ref
import numpy as np
import numpy.typing as npt
import pytest
from conftest import kuhn_grid
from test_interpolation import ATLAS_SAMPLES, DIMS, SEED
from test_interpolation_cpu import AXES, DTYPES, Array, DLPackArray, Indices

import tetvox

# Round-to-nearest unit roundoff. Both the pilot and native reductions use double.
UNIT_ROUNDOFF = np.finfo(np.float64).eps / 2
FAN_IN = 8192  # Stress one shared vertex and a dot product of the same length.
CANCELLATION_SCALE = 2**12  # Reordering the pilot at this scale exceeds its small-formula atol.


def reduction_interval(
    reference: Array, absolute_sum: Array, terms: int | Array, dtype: npt.DTypeLike
) -> tuple[Array, Array]:
    """Bound two reduction orders, then round the interval once to the output dtype."""
    # At most k-1 additions, one product and (for grad_bary) one difference per term's
    # path. Use gamma_(k+1) for each side, even if cancellation leaves a tiny result.
    ku = (terms + 1) * UNIT_ROUNDOFF
    bound = 2 * ku / (1 - ku) * absolute_sum
    return (reference - bound).astype(dtype), (reference + bound).astype(dtype)


def check_reduction(
    result: Array, reference: Array, absolute_sum: Array, terms: int | Array
) -> None:
    lower, upper = reduction_interval(reference, absolute_sum, terms, result.dtype)
    assert result.shape == reference.shape
    assert result.flags.c_contiguous
    np.testing.assert_array_equal((lower <= result) & (result <= upper), True)


class Oracle(NamedTuple):
    """Unrounded NumPy results with the absolute sum and length of each reduction."""

    grad: Array  # Upstream in the requested layout and the input dtype.
    values: ref.Real  # (N, C)
    value_scale: ref.Real
    fan_in: npt.NDArray[np.int64]  # (N, 1) incident sample corners.
    bary: ref.Real  # (*G, D)
    bary_scale: ref.Real


def oracle(
    ids: Indices, bary: Array, simplices: Indices, values: Array, upstream: Array, axis: int
) -> Oracle:
    """Reference both VJPs for upstream (*G, C), independently of the native code."""
    n = len(values)
    grad = np.ascontiguousarray(np.moveaxis(upstream, -1, axis))
    u = np.moveaxis(grad, axis, -1).astype(np.float64)
    wide = values.astype(np.float64)
    # Keep stored weights in their original dtype for pi_0. Widen values before differencing.
    expected_values = ref.interpolate_vjp_values(ids, bary, simplices, u, n)
    expected_bary = ref.interpolate_vjp_bary(ids, simplices, wide, u)
    owned = ids >= 0
    vertices = simplices[ids[owned]]
    counts = np.bincount(vertices.ravel(), minlength=n)[:, None]
    weights = ref.full_bary(bary[owned])
    value_scale = np.zeros_like(expected_values)
    np.add.at(value_scale, vertices, np.abs(weights[:, :, None] * u[owned][:, None, :]))
    bary_scale = np.zeros_like(expected_bary)
    delta = wide[vertices[:, 1:]] - wide[vertices[:, :1]]
    bary_scale[owned] = np.abs(delta * u[owned][:, None, :]).sum(axis=-1)
    return Oracle(grad, expected_values, value_scale, counts, expected_bary, bary_scale)


def check_vjps(
    ids: Indices, bary: Array, simplices: Indices, values: Array, upstream: Array, axis: int
) -> None:
    """Compare both calls independently, including a second pass over poisoned outputs."""
    n, channels = values.shape
    expected = oracle(ids, bary, simplices, values, upstream, axis)
    grad = expected.grad
    for reuse in (False, True):
        df = np.full_like(values, np.nan) if reuse else None
        db = np.full_like(bary, np.nan) if reuse else None
        gv = tetvox.interpolate_vjp_values(
            ids, bary, simplices, grad, num_vertices=n, channel_axis=axis, out=df, stream=0
        )
        gb = tetvox.interpolate_vjp_bary(
            ids, simplices, values, grad, channel_axis=axis, out=db, stream=0
        )
        if reuse:
            assert gv is df and gb is db
        assert gv.dtype == gb.dtype == grad.dtype
        check_reduction(gv, expected.values, expected.value_scale, expected.fan_in)
        check_reduction(gb, expected.bary, expected.bary_scale, channels)


@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("channels", [0, 1, 7])
def test_grid(dim: int, dtype: type[np.floating], axis: int, channels: int) -> None:
    # Includes shared faces, repeated owners, unowned layers and an unused final vertex.
    positions, simplices = kuhn_grid(2, dim)
    setup = tetvox.setup_simplices((positions * 3).astype(dtype), simplices)
    ids, bary = tetvox.rasterize(setup, (7,) * dim)
    rng = np.random.default_rng(SEED)
    values = rng.uniform(-1, 1, (len(positions) + 1, channels)).astype(dtype)
    grad = rng.uniform(-1, 1, (*ids.shape, channels)).astype(dtype)
    grad[::2] = 0
    check_vjps(ids, bary, simplices, values, grad, axis)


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
            ids.ravel()[take], bary.reshape(-1, 3)[take], mesh.simplices, mesh.values, grad, axis
        )


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("axis", AXES)
def test_cancellation_and_high_fan_in(dtype: type[np.floating], axis: int) -> None:
    rng = np.random.default_rng(SEED)
    ids = np.zeros(FAN_IN, np.int32)
    simplices = np.array([[0, 1]], np.int32)
    half = FAN_IN // 2
    bary = np.tile(rng.random((half, 1)).astype(dtype), (2, 1))
    u = rng.uniform(-1, 1, (half, 3)).astype(dtype) * CANCELLATION_SCALE
    grad = np.concatenate((u, -u))
    check_vjps(ids, bary, simplices, np.ones((2, 3), dtype), grad, axis)
    # The same cancellation across channels instead of samples.
    values = np.tile(rng.uniform(-1, 1, (2, half)).astype(dtype), (1, 2))
    check_vjps(ids[:1], bary[:1], simplices, values, grad[:, 0][None, :], axis)


@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("shape", [(3, 0), (0,), (2, 4)])
@pytest.mark.parametrize("vertices", [0, 3])
def test_empty_mesh(shape: tuple[int, ...], vertices: int, axis: int) -> None:
    ids = np.full(shape, -1, np.int32)
    bary = np.full((*shape, 2), np.nan)
    values = np.full((vertices, 3), np.nan)
    grad = np.full((*shape, 3), np.nan)
    check_vjps(ids, bary, np.empty((0, 3), np.int32), values, grad, axis)


def test_empty_float32_scatter() -> None:
    ids = np.empty(0, np.int32)
    bary = np.empty((0, 1), np.float32)
    grad = np.empty((0, 2), np.float32)
    simplices = np.array([[0, 1]], np.int32)
    out = np.full((3, 2), np.nan, np.float32)
    result = tetvox.interpolate_vjp_values(ids, bary, simplices, grad, num_vertices=3, out=out)
    assert result is out
    np.testing.assert_array_equal(out, 0)
    # Even with no samples, an invalid index must fail before zeroing the reused output.
    out.fill(7)
    simplices[0, 1] = len(out)
    with pytest.raises(ValueError, match="simplex index"):
        tetvox.interpolate_vjp_values(ids, bary, simplices, grad, num_vertices=3, out=out)
    np.testing.assert_array_equal(out, 7)


def test_skipped_segment() -> None:
    positions = np.array([[0.0], [2.0], [4.0]])
    simplices = np.array([[0, 1], [2, 1]], np.int32)
    setup = tetvox.setup_simplices(positions, simplices)
    assert tetvox.count_skipped(setup) == (1, 0)
    ids, bary = tetvox.rasterize(setup, (5,))
    np.testing.assert_array_equal(ids, [0, 0, -1, -1, -1])
    values = np.array([[1.0], [3.0], [np.nan]])
    grad = np.ones((5, 1))
    grad[ids < 0] = np.nan
    bary[ids < 0] = np.nan
    check_vjps(ids, bary, simplices, values, grad, -1)


def test_float32_rounding_and_widening() -> None:
    eps = np.finfo(np.float32).eps
    ids = np.zeros(2, np.int32)
    simplices = np.array([[0, 1, 2, 3]], np.int32)
    # pi_0 rounds to zero on the first sample and goes negative on the second.
    bary = np.array([[0.5, 0.5, eps / 4], [0.5, 0.5, eps]], np.float32)
    grad = np.eye(2, dtype=np.float32)
    gv = tetvox.interpolate_vjp_values(ids, bary, simplices, grad, num_vertices=4)
    np.testing.assert_array_equal(gv[0], [0, -eps])
    np.testing.assert_array_equal(gv[1:], bary.T)

    # The low bits of (1 + eps)^2 disappear if the product is rounded before the scatter.
    segments = np.array([[0, 1]], np.int32)
    weights = np.array([[1 + eps], [1]], np.float32)
    u = np.array([[1 + eps], [-(1 + 2 * eps)]], np.float32)
    gv = tetvox.interpolate_vjp_values(ids, weights, segments, u, num_vertices=2)
    assert gv[1, 0] == eps * eps
    values = np.array([[0, 0], [1 + eps, 1]], np.float32)
    gb = tetvox.interpolate_vjp_bary(ids[:1], segments, values, u.T)
    assert gb[0, 0] == eps * eps
    # A float32 difference would lose the 1 in (2^24 - (-1)) before cancellation.
    values = np.array([[-1, 0], [2**24, -(2**24)]], np.float32)
    gb = tetvox.interpolate_vjp_bary(ids[:1], segments, values, np.ones((1, 2), np.float32))
    assert gb[0, 0] == 1


@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_nonfinite_masking(dtype: type[np.floating], axis: int) -> None:
    # The pilot evaluates owned samples even with zero upstream. Test this rule separately.
    ids = np.array([-1, 0, 1, 2], np.int32)
    simplices = np.arange(6, dtype=np.int32).reshape(3, 2)
    bary = np.array([[np.nan], [np.nan], [np.inf], [0.5]], dtype)
    values = np.array([[0, 0], [np.nan, np.inf], [0, 0], [np.inf, 1], [1, 0], [2, 3]], dtype)
    u = np.array([[np.inf, np.nan], [0, -0.0], [0, 1], [np.nan, 0]], dtype)
    grad = np.ascontiguousarray(np.moveaxis(u, -1, axis))
    gv = tetvox.interpolate_vjp_values(
        ids, bary, simplices, grad, num_vertices=6, channel_axis=axis
    )
    gb = tetvox.interpolate_vjp_bary(ids, simplices, values, grad, channel_axis=axis)
    np.testing.assert_array_equal(gv[:2], 0)
    np.testing.assert_array_equal(
        gv[2:], [[np.nan, -np.inf], [np.nan, np.inf], [np.nan, 0], [np.nan, 0]]
    )
    np.testing.assert_array_equal(gb[:, 0], [0, 0, np.nan, np.nan])


def test_checks_before_writes() -> None:
    ids = np.array([0, -1, 0], np.int32)
    bary = np.ones((3, 1))
    simplices = np.array([[0, 1], [1, 2]], np.int32)
    values = np.ones((3, 2))
    grad = np.zeros_like(values)
    df = np.full_like(values, 7)
    db = np.full_like(bary, 7)
    for bad_owner in (-2, len(simplices)):
        bad_ids = ids.copy()
        bad_ids[-1] = bad_owner
        for channels in (0, 2):
            with pytest.raises(ValueError, match="simplex_id"):
                tetvox.interpolate_vjp_values(
                    bad_ids,
                    bary,
                    simplices,
                    grad[:, :channels],
                    num_vertices=3,
                    out=df[:, :channels],
                )
            with pytest.raises(ValueError, match="simplex_id"):
                tetvox.interpolate_vjp_bary(
                    bad_ids, simplices, values[:, :channels], grad[:, :channels], out=db
                )
    for bad_index in (-1, len(values)):
        bad_simplices = simplices.copy()
        bad_simplices[1, 1] = bad_index  # No owner refers to this segment.
        for count in (0, len(ids)):
            with pytest.raises(ValueError, match="simplex index"):
                tetvox.interpolate_vjp_values(
                    ids[:count], bary[:count], bad_simplices, grad[:count], num_vertices=3, out=df
                )
            with pytest.raises(ValueError, match="simplex index"):
                tetvox.interpolate_vjp_bary(
                    ids[:count], bad_simplices, values, grad[:count], out=db[:count]
                )
    with pytest.raises(TypeError, match="num_vertices"):
        tetvox.interpolate_vjp_values(ids, bary, simplices, grad, out=df)  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="num_vertices"):
        tetvox.interpolate_vjp_values(ids, bary, simplices, grad, num_vertices=4, out=df)
    with pytest.raises(ValueError, match="num_vertices"):
        tetvox.interpolate_vjp_values(ids, bary, simplices, grad, num_vertices=-1)
    with pytest.raises(ValueError, match="bary"):
        tetvox.interpolate_vjp_values(ids, bary[:2], simplices, grad, num_vertices=3, out=df)
    with pytest.raises(ValueError, match="grad_bary"):
        tetvox.interpolate_vjp_bary(ids, simplices, values, grad, out=db.T)
    with pytest.raises(ValueError, match="grad_values"):
        tetvox.interpolate_vjp_values(ids, bary, simplices, grad, num_vertices=3, out=db)
    np.testing.assert_array_equal(df, 7)
    np.testing.assert_array_equal(db, 7)


def test_empty_tensor_with_large_leading_extents() -> None:
    torch = pytest.importorskip("torch")
    shape = (2**31, 2**32, 0)  # Leading product overflows int64 before the zero extent.
    ids = torch.empty(shape, dtype=torch.int32)
    bary = torch.empty((*shape, 3))
    simplices = torch.empty((0, 4), dtype=torch.int32)
    grad = torch.empty((*shape, 2))
    df = tetvox.interpolate_vjp_values(ids, bary, simplices, grad, num_vertices=2)
    np.testing.assert_array_equal(np.asarray(df), np.zeros((2, 2)))
    assert tetvox.interpolate_vjp_bary(ids, simplices, df, grad).shape == (*shape, 3)


Case = tuple[Callable[..., Array], list[Array], Array]


def make_case(name: str) -> Case:
    """Two active samples of a segment, with exactly representable results in either order."""
    ids = np.array([0, -1, 0], np.int32)
    simplices = np.array([[0, 1], [1, 2]], np.int32)
    grad = np.array([[2.0, 4.0], [3.0, 0.0], [1.0, 2.0]])
    if name == "values":
        bary = np.array([[0.25], [0], [0.75]])
        op = partial(tetvox.interpolate_vjp_values, num_vertices=3)
        return op, [ids, bary, simplices, grad], np.array([[1.75, 3.5], [1.25, 2.5], [0, 0]])
    values = np.array([[0.0, 4.0], [4.0, 0.0], [8.0, 8.0]])
    return (
        tetvox.interpolate_vjp_bary,
        [ids, simplices, values, grad],
        np.array([[-8.0], [0], [-4]]),
    )


@pytest.fixture(params=["values", "bary"])
def case(request: pytest.FixtureRequest) -> Case:
    return make_case(request.param)


def test_reuse_and_read_only_inputs(case: Case) -> None:
    op, inputs, expected = case
    for array in inputs:
        array.flags.writeable = False
    out = np.full_like(expected, np.nan)
    assert op(*inputs, out=out) is out
    np.testing.assert_array_equal(out, expected)
    assert op(*inputs[:-1], -inputs[-1], out=out) is out
    np.testing.assert_array_equal(out, -expected)


def test_bary_rejects_flat_connectivity_before_allocation() -> None:
    ids = np.zeros(1, np.int32)
    simplices = np.array([0, 1], np.int32)
    values = np.ones((2, 1))
    grad = np.ones((1, 1))
    with patch("tetvox.interpolation._empty") as empty:
        with pytest.raises(TypeError, match="simplices must be a matrix"):
            tetvox.interpolate_vjp_bary(ids, simplices, values, grad)
        empty.assert_not_called()


def test_invalid_shapes_and_layout(case: Case) -> None:
    op, inputs, expected = case
    out = np.full_like(expected, 7)
    for axis in (-2, 1):
        with patch("tetvox.interpolation._empty") as empty:
            with pytest.raises(ValueError, match="channel_axis"):
                op(*inputs, channel_axis=axis)
            empty.assert_not_called()
        with pytest.raises(ValueError, match="channel_axis"):
            op(*inputs, channel_axis=axis, out=out)
    with pytest.raises(ValueError, match="grad_field"):
        op(*inputs, channel_axis=0, out=out)
    with pytest.raises(ValueError, match="grad_field"):
        op(*inputs[:-1], np.array(1.0))
    for bad_grad in (np.array(1.0), inputs[-1][:2], inputs[-1].reshape(2, 3), inputs[-1].ravel()):
        with pytest.raises(ValueError, match="grad_field"):
            op(*inputs[:-1], bad_grad, out=out)
    for bad_ids in (inputs[0][:1].reshape(()), inputs[0][:, None]):
        with pytest.raises(ValueError, match="simplex_id"):
            op(bad_ids, *inputs[1:], out=out)
    for width in (0, 1, 5):
        bad = [
            np.zeros((2, width), np.int32) if a.dtype == np.int32 and a.ndim == 2 else a
            for a in inputs
        ]
        with pytest.raises(ValueError, match="dimension"):
            op(*bad, out=out)
        with pytest.raises(ValueError, match="dimension"):
            op(*bad)
    np.testing.assert_array_equal(out, 7)


def test_no_implicit_conversions(case: Case) -> None:
    op, inputs, expected = case
    out = np.full_like(expected, 7)
    for index, array in enumerate(inputs):
        wrong = array.astype(np.int64 if array.dtype == np.int32 else np.float32)
        for view in (wrong, array[::-1], np.broadcast_to(array[:1], array.shape)):
            bad = inputs.copy()
            bad[index] = view
            with pytest.raises(TypeError):
                op(*bad, out=out)
    with pytest.raises(TypeError):
        op(*inputs[:-1], np.asfortranarray(inputs[-1]))
    with pytest.raises(TypeError):
        op(*inputs[:-1], inputs[-1].astype(np.float32))
    with pytest.raises(TypeError):
        op(*inputs, out=out.astype(np.float32))
    with pytest.raises(TypeError):
        op(*inputs, out=out[::-1])
    out.flags.writeable = False
    with pytest.raises(TypeError):
        op(*inputs, out=out)
    np.testing.assert_array_equal(out, 7)


def test_cpu_tensors(case: Case) -> None:
    torch = pytest.importorskip("torch")
    op, inputs, expected = case
    tensors = [torch.from_numpy(a) for a in inputs]
    for args in (tensors, [*inputs[:-1], tensors[-1]]):
        result = op(*args)
        assert isinstance(result, torch.Tensor) and result.device.type == "cpu"
        np.testing.assert_array_equal(np.asarray(result), expected)
    mixed = op(*tensors[:-1], inputs[-1])
    assert isinstance(mixed, np.ndarray)
    np.testing.assert_array_equal(mixed, expected)
    out = torch.full_like(result, torch.nan)
    assert op(*inputs, out=out) is out
    np.testing.assert_array_equal(np.asarray(out), expected)
    with pytest.raises(TypeError, match="out requires grad"):
        op(*inputs, out=torch.clone(out).requires_grad_())
    for i, tensor in enumerate(tensors):
        if tensor.is_floating_point():
            bad = tensors.copy()
            bad[i] = tensor.clone().requires_grad_()
            with pytest.raises(TypeError, match="requires grad"):
                op(*bad)


def test_other_dlpack_framework(case: Case) -> None:
    op, inputs, expected = case
    arrays = [cast(Array, DLPackArray(a)) for a in inputs]
    with pytest.raises(TypeError, match="pass out="):
        op(*arrays)
    storage = np.full_like(expected, np.nan)
    out = cast(Array, DLPackArray(storage))
    assert op(*arrays, out=out) is out
    np.testing.assert_array_equal(storage, expected)
    np.testing.assert_array_equal(op(*arrays[:-1], inputs[-1]), expected)


def test_reject_mixed_devices_before_allocation(case: Case) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    op, inputs, expected = case
    gpu = [torch.from_numpy(a).cuda() for a in inputs]
    with patch("tetvox.interpolation._empty") as empty:
        for i, tensor in enumerate(gpu):
            mixed = inputs.copy()
            mixed[i] = tensor
            with pytest.raises(TypeError):
                op(*mixed)
        with pytest.raises(TypeError):
            op(*inputs[:-1], DLPackArray(gpu[-1]))
        if not tetvox.cuda_enabled:
            with pytest.raises(TypeError):
                op(*gpu)
        empty.assert_not_called()
    out = np.full_like(expected, 7)
    with pytest.raises(TypeError):
        op(*gpu, out=out)
    np.testing.assert_array_equal(out, 7)
    cuda_out = torch.from_numpy(out).cuda()
    with pytest.raises(TypeError):
        op(*inputs, out=cuda_out)
    np.testing.assert_array_equal(cuda_out.cpu().numpy(), 7)
