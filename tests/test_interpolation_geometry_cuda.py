"""CUDA geometry reductions against the CPU and independent NumPy formulas (ADR 0017)."""

from collections.abc import Callable
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import NamedTuple, cast
from unittest.mock import patch

import _common
import numpy as np
import pytest
from conftest import kuhn_grid
from test_interpolation import ATLAS_SAMPLES, DIMS, SEED
from test_interpolation_cpu import DTYPES, Array, DLPackArray, Indices
from test_interpolation_cuda import REPEATS
from test_interpolation_geometry_cpu import (
    GeometryCase,
    Reduction,
    Setup,
    cancellation_inputs,
    make_geometry_case,
    moments_oracle,
    positions_oracle,
    setup_fields,
)
from test_interpolation_vjp_cpu import Case, reduction_interval
from test_interpolation_vjp_cuda import (
    GRID_ATLAS_L2,
    Guards,
    aggregate_guards,
    check_asynchronous_stream,
    check_capture_and_replay,
    check_explicit_writer_orders_and_records_new_output,
    new_out,
    positive_zeros,
)
from test_raster_cuda import to_gpu, to_host

import tetvox

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(
    not (tetvox.cuda_enabled and torch.cuda.is_available()),
    reason="needs a CUDA build of tetvox and a CUDA device",
)

# Phase 3D maxima across Blackwell, V100 and A100 were 5.76e-19 (atlas
# moments) and 5.78e-15 (position gradients with 8192 incident segments).
ATLAS_MOMENTS_L2 = 1e-17
FAN_IN_POSITIONS_L2 = 1e-13


class Measured(NamedTuple):
    """Last launch's aggregate metrics and extrema across all launches."""

    guards: Guards | None
    spread: float
    max_error: float


def upload(setup: Setup, device: str = "cuda") -> Setup:
    return tetvox.SimplexSetup(**{k: to_gpu(a, device) for k, a in setup_fields(setup).items()})


def check_scatter(
    op: Callable[..., Array],
    setup: Setup,
    inputs: list[Array],
    oracle: Reduction,
    *,
    signal: bool,
    float64_limit: float | None,
) -> Measured:
    """Check each launch against the CPU interval, including the final cast (ADR 0017 D5)."""
    expected, scale, terms = oracle
    dtype = inputs[-1].dtype
    lower, upper = reduction_interval(expected, scale, terms, dtype)
    cpu = op(setup, *inputs)
    assert np.isfinite(cpu).all()
    assert ((lower <= cpu) & (cpu <= upper)).all()

    device_setup = upload(setup)
    args = [to_gpu(a) for a in inputs]
    out: Array | None = None
    low: Array | None = None
    high: Array | None = None
    guards = None
    dim = expected.shape[-1]
    for _ in range(REPEATS):
        if out is not None:
            torch.as_tensor(out).fill_(torch.nan)
        result = op(device_setup, *args, out=out)
        assert isinstance(result, torch.Tensor) and result.is_contiguous()
        assert result.device == torch.as_tensor(args[-1]).device
        assert out is None or result is out
        out = result
        actual = to_host(result)
        assert actual.shape == expected.shape and actual.dtype == dtype
        assert np.isfinite(actual).all()
        inside = (lower <= actual) & (actual <= upper)
        if not inside.all():
            index = tuple(np.argwhere(~inside)[0])
            pytest.fail(
                f"{dtype} at {index}: {actual[index]!r} outside "
                f"[{lower[index]!r}, {upper[index]!r}], "
                f"excess {max(lower[index] - actual[index], actual[index] - upper[index])!r}"
            )
        assert positive_zeros(actual[scale == 0])
        low = actual if low is None else np.minimum(low, actual)
        high = actual if high is None else np.maximum(high, actual)
        if signal:
            # One D-vector per corner in op 10 and per vertex in op 11.
            guards = aggregate_guards(
                *(a.reshape(-1, dim) for a in (actual, expected, lower, upper))
            )
            if dtype == np.float64 and float64_limit is not None:
                assert guards.rel_l2 <= float64_limit
    assert low is not None and high is not None
    spread = high.astype(np.float64) - low
    assert (spread <= upper.astype(np.float64) - lower).all()
    deviation = np.maximum(high - expected, expected - low)
    return Measured(guards, float(np.max(spread, initial=0)), float(np.max(deviation, initial=0)))


def check_moments(
    setup: Setup,
    ids: Indices,
    bary: Array,
    grad: Array,
    *,
    signal: bool = True,
    float64_limit: float | None = None,
) -> Measured:
    return check_scatter(
        tetvox.simplex_moments,
        setup,
        [ids, bary, grad],
        moments_oracle(setup, ids, bary, grad),
        signal=signal,
        float64_limit=float64_limit,
    )


def check_positions(
    setup: Setup,
    simplices: Indices,
    moments: Array,
    n: int,
    *,
    signal: bool = True,
    float64_limit: float | None = None,
) -> Measured:
    return check_scatter(
        partial(tetvox.vertex_grad, num_vertices=n),
        setup,
        [simplices, moments],
        positions_oracle(setup, simplices, moments, n),
        signal=signal,
        float64_limit=float64_limit,
    )


def check_geometry(
    setup: Setup,
    ids: Indices,
    bary: Array,
    grad: Array,
    simplices: Indices,
    n: int,
    *,
    signal: bool = True,
    moments_limit: float | None = None,
    positions_limit: float | None = None,
) -> None:
    check_moments(setup, ids, bary, grad, signal=signal, float64_limit=moments_limit)
    # A fixed, public-dtype input isolates the error and spread of op 11 from op 10.
    moments = tetvox.simplex_moments(setup, ids, bary, grad)
    check_positions(setup, simplices, moments, n, signal=signal, float64_limit=positions_limit)


@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("channels", [0, 1, 7, 44])
def test_grid(dim: int, dtype: type[np.floating], channels: int) -> None:
    positions, simplices = kuhn_grid(2, dim)
    setup = tetvox.setup_simplices((positions * 3).astype(dtype), simplices)
    ids, bary = tetvox.rasterize(setup, (7,) * dim)
    n = len(positions) + 1
    rng = np.random.default_rng(SEED)
    values = rng.normal(size=(n, channels)).astype(dtype)
    upstream = rng.normal(size=(*ids.shape, channels)).astype(dtype)
    upstream[::2] = 0
    grad = tetvox.interpolate_vjp_bary(ids, simplices, values, upstream)
    limit = GRID_ATLAS_L2 if dim == 3 and channels == 44 else None
    check_geometry(
        setup,
        ids,
        bary,
        grad,
        simplices,
        n,
        signal=channels > 0,
        moments_limit=limit,
        positions_limit=limit,
    )


@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_independent_moments(dim: int, dtype: type[np.floating]) -> None:
    positions, simplices = _common.kuhn_grid(2, dim, scale=3, jitter=0.5, seed=SEED)
    simplices = np.ascontiguousarray(simplices)
    setup = tetvox.setup_simplices(positions.astype(dtype), simplices)
    moments = np.random.default_rng(SEED).normal(size=setup.normals.shape).astype(dtype)
    moments[::2, 0] = 0
    check_positions(setup, simplices, moments, len(positions) + 1)


@pytest.mark.parametrize("dtype", DTYPES)
def test_slice_and_gather(dtype: type[np.floating]) -> None:
    positions, simplices = _common.kuhn_grid(2, 3, scale=3, jitter=0.5, seed=SEED)
    setup = tetvox.setup_simplices(positions.astype(dtype), simplices)
    ids, bary = tetvox.rasterize(setup, (7, 6, 5))
    grad = np.random.default_rng(SEED).normal(size=bary.shape).astype(dtype)
    for select in (slice(1, 4), 2):
        check_geometry(setup, ids[select], bary[select], grad[select], simplices, len(positions))
    take = [4, 0, 4, -1]
    check_geometry(
        setup,
        ids.ravel()[take],
        bary.reshape(-1, 3)[take],
        grad.reshape(-1, 3)[take],
        simplices,
        len(positions),
    )
    for empty in (ids[:0], ids[:, :0]):
        data = np.empty((*empty.shape, 3), dtype)
        check_geometry(setup, empty, data, data, simplices, len(positions), signal=False)


@pytest.mark.parametrize("dtype", DTYPES)
def test_adult_atlas(adult_atlas: Path, dtype: type[np.floating]) -> None:
    mesh = tetvox.load_atlas_npz(adult_atlas, dtype=dtype).mesh
    setup = tetvox.setup_simplices(mesh.positions, mesh.simplices)
    ids, bary = tetvox.rasterize(setup, tuple(int(v) for v in mesh.positions.max(axis=0)))
    rng = np.random.default_rng(SEED)
    take = rng.choice(ids.size, ATLAS_SAMPLES, replace=False)
    ids, bary = ids.ravel()[take], bary.reshape(-1, 3)[take]
    upstream = rng.uniform(-1, 1, (ATLAS_SAMPLES, mesh.values.shape[1])).astype(dtype)
    grad = tetvox.interpolate_vjp_bary(ids, mesh.simplices, mesh.values, upstream)
    check_geometry(
        setup,
        ids,
        bary,
        grad,
        mesh.simplices,
        len(mesh.positions),
        moments_limit=ATLAS_MOMENTS_L2,
        positions_limit=GRID_ATLAS_L2,
    )


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shared_vertex", [False, True])
def test_cancellation_and_high_fan_in(dtype: type[np.floating], shared_vertex: bool) -> None:
    setup, ids, bary, simplices, values, grad = cancellation_inputs(dtype, shared_vertex)
    gb = tetvox.interpolate_vjp_bary(ids, simplices, values, grad)
    # Cancellation within one segment leaves no signal for relative guards.
    check_geometry(
        setup,
        ids,
        bary,
        gb,
        simplices,
        len(values),
        signal=shared_vertex,
        positions_limit=FAN_IN_POSITIONS_L2 if shared_vertex else None,
    )


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [0, 3])
def test_empty_mesh(dtype: type[np.floating], n: int) -> None:
    simplices = np.empty((0, 3), np.int32)
    setup = tetvox.setup_simplices(np.zeros((n, 2), dtype), simplices)
    for shape in [(0,), (2, 0), (2, 3)]:
        ids = np.full(shape, -1, np.int32)
        data = np.full((*shape, 2), np.nan, dtype)
        check_moments(setup, ids, data, data, signal=False)
    check_positions(setup, simplices, np.empty((0, 3, 2), dtype), n, signal=False)


def test_empty_large_extents() -> None:
    shape = (2**31, 2**32, 0)  # Leading product exceeds INT64_MAX.
    setup = tetvox.setup_simplices(
        to_gpu(np.eye(4, 3, k=-1, dtype=np.float32)), to_gpu(np.arange(4, dtype=np.int32)[None])
    )
    ids = torch.empty(shape, dtype=torch.int32, device="cuda")
    data = torch.empty((*shape, 3), device="cuda")
    out = torch.full((1, 4, 3), torch.nan, device="cuda")
    assert tetvox.simplex_moments(setup, ids, data, data, out=out) is out
    assert positive_zeros(to_host(out))


def test_float32_precision() -> None:
    eps = np.finfo(np.float32).eps
    ids = to_gpu(np.zeros(2, np.int32))
    setup = tetvox.setup_simplices(
        to_gpu(np.eye(4, 3, k=-1, dtype=np.float32)), to_gpu(np.arange(4, dtype=np.int32)[None])
    )
    # Reconstruct in float32, including the small negative pi_0.
    bary = np.array([[0.5, 0.5, eps / 4], [0.5, 0.5, eps]], np.float32)
    grad = np.eye(2, 3, dtype=np.float32)
    result = to_host(tetvox.simplex_moments(setup, ids, to_gpu(bary), to_gpu(grad)))
    np.testing.assert_array_equal(result[0, 0], [0, -eps, 0])
    np.testing.assert_array_equal(result[0, 1:, :2], bary.T)

    # Widen before multiplying. A float32 intermediate would lose the eps squared term.
    simplices = to_gpu(np.array([[0, 1], [1, 2]], np.int32))
    positions = to_gpu(np.array([[eps], [1], [2]], np.float32))
    setup = tetvox.setup_simplices(positions, simplices, snap_bits=tetvox.MAX_SNAP_BITS)
    weights = to_gpu(np.array([[1 + eps], [1]], np.float32))
    u = np.array([[1 + eps], [-(1 + 2 * eps)]], np.float32)
    assert to_host(tetvox.simplex_moments(setup, ids, weights, to_gpu(u)))[0, 1, 0] == eps * eps
    moments = np.zeros((2, 2, 1), np.float32)
    moments[0, 1], moments[1, 0] = -u[0], -u[1]
    result = to_host(tetvox.vertex_grad(setup, simplices, to_gpu(moments), num_vertices=3))
    assert result[1, 0] == eps * eps


@pytest.mark.parametrize("dtype", DTYPES)
def test_poisoned_skipped_records(dtype: type[np.floating]) -> None:
    simplices = np.array([[0, 1], [1, 0], [0, 2]], np.int32)
    setup = tetvox.setup_simplices(np.array([[0], [2], [np.inf]], dtype), simplices)
    assert tetvox.count_skipped(setup) == (1, 1)
    setup.normals[1:] = np.iinfo(np.int64).max
    setup.bary_scale[1:] = np.nan
    ids = np.array([0, -1], np.int32)
    bary = np.array([[0.5], [np.nan]], dtype)
    grad = np.array([[2], [np.inf]], dtype)
    check_moments(setup, ids, bary, grad)
    moments = np.full((3, 2, 1), np.nan, dtype)
    moments[0, :, 0] = [2, -4]
    check_positions(setup, simplices, moments, 3)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("nonfinite", [np.nan, np.inf, -np.inf])
def test_nonfinite_masking(dtype: type[np.floating], nonfinite: float) -> None:
    simplices = to_gpu(np.array([[0, 1, 2]], np.int32))
    setup = tetvox.setup_simplices(to_gpu(np.array([[0, 0], [1, 0], [0, 1]], dtype)), simplices)
    ids = to_gpu(np.array([-1, 0], np.int32))
    data = np.full((2, 2), nonfinite, dtype)
    grad = np.array([[np.inf, np.nan], [0, -0.0]], dtype)
    assert positive_zeros(to_host(tetvox.simplex_moments(setup, ids, to_gpu(data), to_gpu(grad))))
    # One active component enables even the zero component's nonfinite products.
    data[1] = [nonfinite, 0.5]
    grad[1, 1] = 1
    result = to_host(tetvox.simplex_moments(setup, ids, to_gpu(data), to_gpu(grad)))
    np.testing.assert_array_equal(result[0, :, 0], [np.nan, np.nan, 0])
    np.testing.assert_array_equal(result[0, :, 1], [-nonfinite, nonfinite, 0.5])

    data[1] = [0.25, 0.5]
    grad[1, 1] = nonfinite
    moments = to_host(tetvox.simplex_moments(setup, ids, to_gpu(data), to_gpu(grad)))
    assert positive_zeros(moments[..., 0])
    np.testing.assert_array_equal(moments[..., 1], nonfinite)
    moments[0, 1:] = 0
    positions = to_host(tetvox.vertex_grad(setup, simplices, to_gpu(moments), num_vertices=3))
    np.testing.assert_array_equal(positions[0], [np.nan, -nonfinite])
    assert positive_zeros(positions[1:])
    torch.as_tensor(setup.bary_scale).fill_(nonfinite)
    moments.fill(-0.0)
    assert positive_zeros(
        to_host(tetvox.vertex_grad(setup, simplices, to_gpu(moments), num_vertices=3))
    )


@pytest.fixture(params=["moments", "positions"])
def case(request: pytest.FixtureRequest, dtype: type[np.floating]) -> GeometryCase:
    op, setup, args, expected = make_geometry_case(request.param)
    setup = replace(
        setup, fractions=setup.fractions.astype(dtype), bary_scale=setup.bary_scale.astype(dtype)
    )
    return (
        op,
        upload(setup),
        [to_gpu(a if a.dtype == np.int32 else a.astype(dtype)) for a in args],
        expected.astype(dtype),
    )


@pytest.fixture(params=DTYPES)
def dtype(request: pytest.FixtureRequest) -> type[np.floating]:
    return cast(type[np.floating], request.param)


def operands(setup: Setup, args: list[Array]) -> list[Array]:
    return [*setup_fields(setup).values(), *args]


def substitute(
    setup: Setup, args: list[Array], index: int, value: Array
) -> tuple[Setup, list[Array]]:
    names = list(setup_fields(setup))
    if index < len(names):
        return replace(setup, **{names[index]: value}), args
    inputs = args.copy()
    inputs[index - len(names)] = value
    return setup, inputs


def test_validation_before_writing(case: GeometryCase) -> None:
    op, setup, args, expected = case
    out = new_out(expected)
    for i, a in enumerate(operands(setup, args)):
        tensor = torch.as_tensor(a)
        # Keep the shape but separate the rows in storage.
        strided = torch.stack((tensor, tensor), dim=1)[:, 0]
        for bad in (tensor.to(torch.float16), strided):
            record, inputs = substitute(setup, args, i, bad)
            with pytest.raises(TypeError):
                op(record, *inputs, out=out)
        record, inputs = substitute(setup, args, i, tensor[:1])
        with patch("tetvox.interpolation._empty") as empty:
            for dest in (None, out):
                with pytest.raises(ValueError):
                    op(record, *inputs, out=dest)
            empty.assert_not_called()
        if tensor.is_floating_point():
            record, inputs = substitute(setup, args, i, tensor.clone().requires_grad_())
            for dest in (None, out):
                with pytest.raises(TypeError, match="requires grad"):
                    op(record, *inputs, out=dest)
    with pytest.raises(ValueError):
        op(setup, *args, out=out[:1])
    with pytest.raises(TypeError):
        op(setup, *args, out=torch.as_tensor(out).to(torch.float16))
    with pytest.raises(TypeError, match="out requires grad"):
        op(setup, *args, out=torch.as_tensor(out).detach().requires_grad_())
    np.testing.assert_array_equal(to_host(out), 7)
    detached = torch.as_tensor(args[-1]).clone().requires_grad_().detach()
    assert op(setup, *args[:-1], detached, out=out) is out
    np.testing.assert_array_equal(to_host(out), expected)


def test_num_vertices_is_required_and_checked() -> None:
    _, setup, args, expected = make_geometry_case("positions")
    record = upload(setup)
    inputs = [to_gpu(a) for a in args]
    out = new_out(expected)
    with pytest.raises(TypeError, match="num_vertices"):
        tetvox.vertex_grad(record, *inputs, out=out)  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="num_vertices"):
        tetvox.vertex_grad(record, *inputs, num_vertices=4, out=out)
    with patch("tetvox.interpolation._empty") as empty:
        for n in (-1, np.iinfo(np.intp).max // np.dtype(np.float64).itemsize + 1):
            with pytest.raises(ValueError):
                tetvox.vertex_grad(record, *inputs, num_vertices=n)
        empty.assert_not_called()
    np.testing.assert_array_equal(to_host(out), 7)


def test_overlapping_and_adjacent_storage(case: GeometryCase) -> None:
    check_overlapping_and_adjacent_storage(case)


def check_overlapping_and_adjacent_storage(case: GeometryCase) -> None:
    op, setup, args, expected = case
    grad = torch.as_tensor(args[-1])
    for i, tensor in enumerate(map(torch.as_tensor, operands(setup, args))):
        # Test both orders, including the one-byte status entries. Keep both views aligned.
        size = tensor.numel() * tensor.element_size()
        start = (size - 1) // expected.itemsize * expected.itemsize
        reverse = (expected.nbytes - 1) // tensor.element_size() * tensor.element_size()
        for src, dst in ((0, start), (reverse, 0)):
            buffer = torch.zeros(size + expected.nbytes, dtype=torch.uint8, device="cuda")
            source = buffer[src : src + size].view(tensor.dtype).reshape(tensor.shape).copy_(tensor)
            alias = buffer[dst : dst + expected.nbytes].view(grad.dtype).reshape(expected.shape)
            original = to_host(buffer).tobytes()
            record, inputs = substitute(setup, args, i, source)
            with pytest.raises(ValueError, match="overlap"):
                op(record, *inputs, out=alias)
            assert to_host(buffer).tobytes() == original
    storage = torch.empty(grad.numel() + expected.size, dtype=grad.dtype, device="cuda")
    neighbour = storage[: grad.numel()].reshape(grad.shape).copy_(grad)
    out = storage[grad.numel() :].reshape(expected.shape)
    assert op(setup, *args[:-1], neighbour, out=out) is out
    np.testing.assert_array_equal(to_host(out), expected)
    assert torch.equal(neighbour, grad)


def test_other_dlpack_framework(case: GeometryCase) -> None:
    check_other_dlpack_framework(case)


def check_other_dlpack_framework(case: GeometryCase) -> None:
    op, setup, args, expected = case
    record = tetvox.SimplexSetup(
        **{k: cast(Array, DLPackArray(a)) for k, a in setup_fields(setup).items()}
    )
    inputs = [cast(Array, DLPackArray(a)) for a in args]
    with pytest.raises(TypeError, match="pass out="):
        op(record, *inputs)
    storage = new_out(expected)
    out = cast(Array, DLPackArray(storage))
    assert op(record, *inputs, out=out) is out
    np.testing.assert_array_equal(to_host(storage), expected)
    np.testing.assert_array_equal(to_host(op(record, *inputs[:-1], args[-1])), expected)


@pytest.fixture
def stream_case(case: GeometryCase) -> Case:
    op, setup, args, expected = case
    return partial(op, setup), args, expected


@pytest.mark.parametrize("explicit", [False, True])
def test_asynchronous_stream(stream_case: Case, explicit: bool) -> None:
    check_asynchronous_stream(stream_case, explicit)


def test_explicit_writer_orders_and_records_new_output(stream_case: Case) -> None:
    check_explicit_writer_orders_and_records_new_output(stream_case)


def test_capture_and_replay(stream_case: Case) -> None:
    check_capture_and_replay(stream_case)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA devices")
def test_multi_gpu(case: GeometryCase) -> None:
    check_multi_gpu(case)


def check_multi_gpu(case: GeometryCase) -> None:
    op, here, args, expected = case
    with torch.cuda.device(0):
        record = tetvox.SimplexSetup(
            **{k: to_gpu(to_host(a), "cuda:1") for k, a in setup_fields(here).items()}
        )
        inputs = [to_gpu(to_host(a), "cuda:1") for a in args]
        out = to_gpu(np.full_like(expected, 7), "cuda:1")
        for i, a in enumerate(operands(record, inputs)):
            mixed, arrays = substitute(record, inputs, i, to_gpu(to_host(a), "cuda:0"))
            with patch("tetvox.interpolation._empty") as empty:
                for dest in (None, out):
                    with pytest.raises(ValueError, match="different CUDA devices"):
                        op(mixed, *arrays, out=dest)
                empty.assert_not_called()
        other = to_gpu(np.full_like(expected, 7), "cuda:0")
        with pytest.raises(ValueError, match=r"moments|grad_positions"):
            op(record, *inputs, out=other[:1])
        with pytest.raises(ValueError, match="different CUDA devices"):
            op(record, *inputs, out=other)
        for dest in (out, other):
            np.testing.assert_array_equal(to_host(dest), 7)
        np.testing.assert_array_equal(to_host(op(record, *inputs)), expected)
        assert torch.cuda.current_device() == 0
