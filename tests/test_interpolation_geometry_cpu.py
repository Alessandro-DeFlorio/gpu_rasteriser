"""CPU geometry reductions and the complete interpolation chain (ADR 0015)."""

from collections.abc import Callable
from dataclasses import fields, replace
from functools import partial
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import _common
import interpolation_reference as ref
import numpy as np
import pytest
from _costs import FieldCost, SamsegDataTerm, SquaredError
from conftest import kuhn_grid
from test_interpolation import (
    ATLAS_SAMPLES,
    DIMS,
    FD_ATOL,
    FORMULA_ATOL,
    SEED,
    Mesh,
    central_differences,
    small_mesh,
)
from test_interpolation_cpu import AXES, DTYPES, Array, DLPackArray, Indices
from test_interpolation_vjp_cpu import CANCELLATION_SCALE, FAN_IN, check_reduction

import tetvox

Setup = tetvox.SimplexSetup[Any]


# Both backends use these same unrounded references, absolute sums and term counts.
Reduction = tuple[Array, Array, Array]


def moments_oracle(setup: Setup, ids: Indices, bary: Array, grad: Array) -> Reduction:
    """Reconstruct in storage precision, then widen the products and reduction."""
    upstream = grad.astype(np.float64)
    expected = ref.simplex_moments(setup, ids, bary, upstream)
    owned = ids >= 0
    owners = ids[owned]
    counts = np.bincount(owners, minlength=len(expected))[:, None, None]
    scale = np.zeros_like(expected)
    terms = ref.full_bary(bary[owned])[:, :, None] * upstream[owned][:, None, :]
    np.add.at(scale, owners, np.abs(terms))
    return expected, scale, counts


def check_moments(setup: Setup, ids: Indices, bary: Array, grad: Array) -> None:
    expected, scale, counts = moments_oracle(setup, ids, bary, grad)
    for out in (None, np.full(expected.shape, np.nan, grad.dtype)):
        result = tetvox.simplex_moments(setup, ids, bary, grad, out=out, stream=0)
        assert result.dtype == grad.dtype and (out is None or result is out)
        check_reduction(result, expected, scale, counts)


def positions_oracle(setup: Setup, simplices: Indices, moments: Array, n: int) -> Reduction:
    """Count incident corners and sum absolute products before dot-product cancellation."""
    wide = moments.astype(np.float64)
    expected = ref.vertex_grad(setup, simplices, wide, n)
    ok = setup.status == tetvox.SimplexStatus.OK
    vertices = simplices[ok]
    counts = np.bincount(vertices.ravel(), minlength=n)[:, None]
    inverse = setup.normals[ok, 1:] * setup.bary_scale[ok, None, None]
    scale = np.zeros_like(expected)
    np.add.at(scale, vertices, np.abs(wide[ok]) @ np.abs(inverse))
    dim = moments.shape[-1]
    # reduction_interval adds one to the term count, giving gamma_(D k_v + 2).
    return expected, scale, dim * counts + 1


def check_positions(setup: Setup, simplices: Indices, moments: Array, n: int) -> None:
    expected, scale, terms = positions_oracle(setup, simplices, moments, n)
    for out in (None, np.full(expected.shape, np.nan, moments.dtype)):
        result = tetvox.vertex_grad(setup, simplices, moments, num_vertices=n, out=out, stream=0)
        assert result.dtype == moments.dtype and (out is None or result is out)
        check_reduction(result, expected, scale, terms)


@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("channels", [0, 1, 7])
def test_geometry_grid(dim: int, dtype: type[np.floating], axis: int, channels: int) -> None:
    # Repeated owners, shared faces, unowned layers and one trailing unused vertex.
    positions, simplices = kuhn_grid(2, dim)
    setup = tetvox.setup_simplices((3 * positions).astype(dtype), simplices)
    ids, bary = tetvox.rasterize(setup, (7,) * dim)
    n = len(positions) + 1
    rng = np.random.default_rng(SEED)
    values = rng.normal(size=(n, channels)).astype(dtype)
    upstream = rng.normal(size=(*ids.shape, channels)).astype(dtype)
    upstream[::2] = 0
    grad = np.ascontiguousarray(np.moveaxis(upstream, -1, axis))
    grad_bary = tetvox.interpolate_vjp_bary(ids, simplices, values, grad, channel_axis=axis)
    check_moments(setup, ids, bary, grad_bary)
    moments = tetvox.simplex_moments(setup, ids, bary, grad_bary)
    check_positions(setup, simplices, moments, n)
    # Independent corner data also exercises simplices that own no samples.
    check_positions(setup, simplices, rng.normal(size=moments.shape).astype(dtype), n)


@pytest.mark.parametrize("dtype", DTYPES)
def test_geometry_subsets(dtype: type[np.floating]) -> None:
    positions, simplices = _common.kuhn_grid(2, 3, scale=3, jitter=0.5, seed=SEED)
    setup = tetvox.setup_simplices(positions.astype(dtype), simplices)
    ids, bary = tetvox.rasterize(setup, (7, 6, 5))
    grad = np.random.default_rng(SEED).normal(size=bary.shape).astype(dtype)
    check_moments(setup, ids[1:4], bary[1:4], grad[1:4])
    check_moments(setup, ids[2], bary[2], grad[2])
    take = [4, 0, 4, -1]
    check_moments(setup, ids.ravel()[take], bary.reshape(-1, 3)[take], grad.reshape(-1, 3)[take])
    check_moments(setup, ids[:0], bary[:0], grad[:0])
    check_moments(setup, ids[:, :0], bary[:, :0], grad[:, :0])


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [0, 3])
def test_empty_geometry(dtype: type[np.floating], n: int) -> None:
    simplices = np.empty((0, 3), np.int32)
    setup = tetvox.setup_simplices(np.zeros((n, 2), dtype), simplices)
    for shape in [(0,), (2, 0), (2, 3)]:
        ids = np.full(shape, -1, np.int32)
        data = np.full((*shape, 2), np.nan, dtype)
        check_moments(setup, ids, data, data)
    check_positions(setup, simplices, np.empty((0, 3, 2), dtype), n)
    # Invalid even when the moments output is empty and the upstream is zero.
    with pytest.raises(ValueError, match="simplex_id"):
        tetvox.simplex_moments(
            setup, np.zeros(1, np.int32), np.zeros((1, 2), dtype), np.zeros((1, 2), dtype)
        )


def test_empty_large_extents() -> None:
    torch = pytest.importorskip("torch")
    shape = (2**31, 2**32, 0)  # The leading product exceeds INT64_MAX.
    setup = tetvox.setup_simplices(
        np.eye(4, 3, k=-1, dtype=np.float32), np.arange(4, dtype=np.int32)[None, :]
    )
    ids = torch.empty(shape, dtype=torch.int32)
    data = torch.empty((*shape, 3))
    out = torch.full((1, 4, 3), torch.nan)
    assert tetvox.simplex_moments(setup, ids, data, data, out=out) is out
    np.testing.assert_array_equal(np.asarray(out), 0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_geometry_atlas(adult_atlas: Path, dtype: type[np.floating]) -> None:
    mesh = tetvox.load_atlas_npz(adult_atlas, dtype=dtype).mesh
    setup = tetvox.setup_simplices(mesh.positions, mesh.simplices)
    ids, bary = tetvox.rasterize(setup, tuple(int(v) for v in mesh.positions.max(axis=0)))
    rng = np.random.default_rng(SEED)
    take = rng.choice(ids.size, ATLAS_SAMPLES, replace=False)
    ids, bary = ids.ravel()[take], bary.reshape(-1, 3)[take]
    grad = rng.uniform(-1, 1, (ATLAS_SAMPLES, mesh.values.shape[1])).astype(dtype)
    gb = tetvox.interpolate_vjp_bary(ids, mesh.simplices, mesh.values, grad)
    check_moments(setup, ids, bary, gb)
    check_positions(
        setup, mesh.simplices, tetvox.simplex_moments(setup, ids, bary, gb), len(mesh.positions)
    )


def cancellation_inputs(
    dtype: type[np.floating], shared_vertex: bool
) -> tuple[Setup, Indices, Array, Indices, Array, Array]:
    """Pair terms in one segment or across segments incident on vertex zero."""
    rng = np.random.default_rng(SEED)
    half = FAN_IN // 2
    bary = np.tile(rng.random((half, 1)).astype(dtype), (2, 1))
    u = rng.uniform(-1, 1, (half, 3)).astype(dtype) * CANCELLATION_SCALE
    upstream = np.concatenate((u, -u))
    # Synthetic ownership and nonconstant values keep the geometry path active.
    count = FAN_IN if shared_vertex else 1
    ids = np.arange(FAN_IN, dtype=np.int32) % count
    simplices = np.zeros((count, 2), np.int32)
    simplices[:, 1] = np.arange(1, count + 1)
    positions = np.full((count + 1, 1), 3, dtype)
    positions[0] = 0
    values = np.ones((count + 1, 3), dtype)
    values[0] = 0
    setup = tetvox.setup_simplices(positions, simplices)
    return setup, ids, bary, simplices, values, upstream


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shared_vertex", [False, True])
def test_geometry_cancellation(dtype: type[np.floating], shared_vertex: bool) -> None:
    setup, ids, bary, simplices, values, grad = cancellation_inputs(dtype, shared_vertex)
    gb = tetvox.interpolate_vjp_bary(ids, simplices, values, grad)
    assert np.all(gb != 0)
    check_moments(setup, ids, bary, gb)
    moments = tetvox.simplex_moments(setup, ids, bary, gb)
    check_positions(setup, simplices, moments, len(values))


def test_geometry_float32_precision() -> None:
    eps = np.finfo(np.float32).eps
    ids = np.zeros(2, np.int32)
    setup = tetvox.setup_simplices(
        np.eye(4, 3, k=-1, dtype=np.float32), np.arange(4, dtype=np.int32)[None, :]
    )
    bary = np.array([[0.5, 0.5, eps / 4], [0.5, 0.5, eps]], np.float32)
    grad = np.eye(2, 3, dtype=np.float32)
    moments = tetvox.simplex_moments(setup, ids, bary, grad)
    np.testing.assert_array_equal(moments[0, 0], [0, -eps, 0])
    np.testing.assert_array_equal(moments[0, 1:, :2], bary.T)

    # (1 + eps)^2 - (1 + 2 eps) vanishes with a float32 intermediate product.
    simplices = np.array([[0, 1], [1, 2]], np.int32)
    positions = np.array([[eps], [1], [2]], np.float32)
    setup = tetvox.setup_simplices(positions, simplices, snap_bits=tetvox.MAX_SNAP_BITS)
    weights = np.array([[1 + eps], [1]], np.float32)
    u = np.array([[1 + eps], [-(1 + 2 * eps)]], np.float32)
    assert tetvox.simplex_moments(setup, ids, weights, u)[0, 1, 0] == eps * eps
    moments = np.zeros((2, 2, 1), np.float32)
    moments[0, 1], moments[1, 0] = -u[0], -u[1]
    assert tetvox.vertex_grad(setup, simplices, moments, num_vertices=3)[1, 0] == eps * eps


@pytest.mark.parametrize("dtype", DTYPES)
def test_poisoned_skipped_records(dtype: type[np.floating]) -> None:
    positions = np.array([[0], [2], [np.inf]], dtype)
    simplices = np.array([[0, 1], [1, 0], [0, 2]], np.int32)
    setup = tetvox.setup_simplices(positions, simplices)
    assert tetvox.count_skipped(setup) == (1, 1)
    setup.normals[1:] = np.iinfo(np.int64).max
    setup.bary_scale[1:] = np.nan
    moments = np.full((3, 2, 1), np.nan, dtype)
    moments[0, :, 0] = [2, -4]
    out = np.full((3, 1), np.nan, dtype)
    assert tetvox.vertex_grad(setup, simplices, moments, num_vertices=3, out=out) is out
    np.testing.assert_array_equal(out[:, 0], [-1, 2, 0])
    data = np.zeros((2, 1), dtype)
    moments.fill(7)
    for owner in (-2, 1, 2, 3):
        with pytest.raises(ValueError, match="simplex_id"):
            tetvox.simplex_moments(setup, np.array([0, owner], np.int32), data, data, out=moments)
        np.testing.assert_array_equal(moments, 7)
    for index in (-1, 3):
        simplices[-1, -1] = index
        with pytest.raises(ValueError, match="simplex index"):
            tetvox.vertex_grad(setup, simplices, moments, num_vertices=3, out=out)
        np.testing.assert_array_equal(out[:, 0], [-1, 2, 0])


@pytest.mark.parametrize("dtype", DTYPES)
def test_geometry_nonfinite_masking(dtype: type[np.floating]) -> None:
    simplices = np.array([[0, 1, 2]], np.int32)
    setup = tetvox.setup_simplices(np.array([[0, 0], [1, 0], [0, 1]], dtype), simplices)
    ids = np.array([-1, 0], np.int32)
    data = np.full((2, 2), np.nan, dtype)
    grad = np.array([[np.inf, np.nan], [0, -0.0]], dtype)
    np.testing.assert_array_equal(tetvox.simplex_moments(setup, ids, data, grad), 0)
    data[1] = [0.25, 0.5]
    grad[1, 1] = np.nan
    moments = tetvox.simplex_moments(setup, ids, data, grad)
    np.testing.assert_array_equal(moments[..., 0], 0)
    np.testing.assert_array_equal(moments[..., 1], np.nan)
    moments[0, 1:] = 0
    result = tetvox.vertex_grad(setup, simplices, moments, num_vertices=3)
    np.testing.assert_array_equal(result[0], np.nan)  # Includes NaN times a zero inverse entry.
    np.testing.assert_array_equal(result[1:], 0)
    setup.bary_scale[0] = np.nan
    moments.fill(0)
    np.testing.assert_array_equal(tetvox.vertex_grad(setup, simplices, moments, num_vertices=3), 0)


GeometryCase = tuple[Callable[..., Array], Setup, list[Array], Array]


@pytest.fixture(params=["moments", "positions"])
def geometry_case(request: pytest.FixtureRequest) -> GeometryCase:
    return make_geometry_case(request.param)


def make_geometry_case(name: str) -> GeometryCase:
    """Two segments with exactly representable results in any accumulation order."""
    simplices = np.array([[0, 1], [1, 2]], np.int32)
    setup = tetvox.setup_simplices(np.array([[0.0], [2.0], [4.0]]), simplices)
    if name == "moments":
        ids = np.array([0, -1, 0], np.int32)
        bary = np.array([[0.25], [0], [0.75]])
        grad = np.array([[2.0], [3.0], [1.0]])
        expected = np.array([[[1.75], [1.25]], [[0], [0]]])
        return tetvox.simplex_moments, setup, [ids, bary, grad], expected
    moments = np.array([[[2.0], [4.0]], [[6.0], [-8.0]]])
    op = partial(tetvox.vertex_grad, num_vertices=3)
    return op, setup, [simplices, moments], np.array([[-1.0], [-5.0], [4.0]])


def setup_fields(setup: Setup) -> dict[str, Array]:
    return {f.name: getattr(setup, f.name) for f in fields(setup)}


def test_geometry_reuse(geometry_case: GeometryCase) -> None:
    op, setup, args, expected = geometry_case
    for a in (*setup_fields(setup).values(), *args):
        a.flags.writeable = False
    out = np.full_like(expected, np.nan)
    assert op(setup, *args, out=out) is out
    np.testing.assert_array_equal(out, expected)
    assert op(setup, *args[:-1], -args[-1], out=out) is out
    np.testing.assert_array_equal(out, -expected)


def test_geometry_metadata(geometry_case: GeometryCase) -> None:
    op, setup, args, expected = geometry_case
    out = np.full_like(expected, 7)
    for name, a in setup_fields(setup).items():
        with patch("tetvox.interpolation._empty") as empty:
            with pytest.raises(ValueError):
                op(replace(setup, **{name: a[:1]}), *args)
            with pytest.raises(TypeError):
                op(replace(setup, **{name: a[None]}), *args)
            empty.assert_not_called()
        for bad in (a[::-1], a.astype(np.float32)):
            with pytest.raises(TypeError):
                op(replace(setup, **{name: cast(Array, bad)}), *args, out=out)
        with pytest.raises(ValueError):
            op(replace(setup, **{name: a[:1]}), *args, out=out)
    for i, a in enumerate(args):
        for bad in (a.astype(np.float32), a[::-1], np.broadcast_to(a[:1], a.shape)):
            with pytest.raises(TypeError):
                op(setup, *args[:i], bad, *args[i + 1 :], out=out)
        with pytest.raises(ValueError):
            op(setup, *args[:i], a[:1], *args[i + 1 :], out=out)
    with pytest.raises(ValueError):
        op(setup, *args, out=out[:1])
    for bad in (out.astype(np.float32), out[::-1]):
        with pytest.raises(TypeError):
            op(setup, *args, out=bad)
        np.testing.assert_array_equal(bad, 7)
    out.flags.writeable = False
    with pytest.raises(TypeError):
        op(setup, *args, out=out)
    np.testing.assert_array_equal(out, 7)


def test_geometry_shape_guards() -> None:
    simplices = np.array([[0, 1]], np.int32)
    setup = tetvox.setup_simplices(np.array([[0.0], [2.0]]), simplices)
    ids = np.zeros(2, np.int32)
    bary = np.zeros((2, 1))
    moments = np.full((1, 2, 1), 7.0)
    out = np.full((2, 1), 7.0)
    with patch("tetvox.interpolation._empty") as empty:
        for bad_ids in (ids[:1].reshape(()), ids[:, None]):
            with pytest.raises(ValueError, match="simplex_id"):
                tetvox.simplex_moments(setup, bad_ids, bary, bary)
        with pytest.raises(ValueError, match="grad_bary"):
            tetvox.simplex_moments(setup, ids, bary, bary.T)
        for width in (0, 4):
            bad_setup = replace(setup, box_lo=np.empty((1, width), np.int64))
            with pytest.raises(ValueError, match="dimension"):
                tetvox.simplex_moments(bad_setup, ids, bary, bary)
            with pytest.raises(ValueError, match="dimension"):
                tetvox.vertex_grad(bad_setup, simplices, moments, num_vertices=2)
        for n in (-1, np.iinfo(np.intp).max // np.dtype(np.float64).itemsize + 1):
            with pytest.raises(ValueError):
                tetvox.vertex_grad(setup, simplices, moments, num_vertices=n)
        with pytest.raises(TypeError):
            tetvox.vertex_grad(setup, simplices.ravel(), moments, num_vertices=2)
        for bad in (simplices[:0], simplices[:, :1]):
            with pytest.raises(ValueError):
                tetvox.vertex_grad(setup, bad, moments, num_vertices=2)
        with pytest.raises(ValueError):
            tetvox.vertex_grad(setup, simplices, moments[:, :1], num_vertices=2)
        empty.assert_not_called()
    with pytest.raises(TypeError, match="num_vertices"):
        tetvox.vertex_grad(setup, simplices, moments, out=out)  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="num_vertices"):
        tetvox.vertex_grad(setup, simplices, moments, num_vertices=3, out=out)
    with pytest.raises(ValueError, match="simplex index"):
        tetvox.vertex_grad(setup, simplices, moments, num_vertices=0, out=out[:0])
    with pytest.raises(ValueError, match="simplices"):
        tetvox.vertex_grad(setup, simplices[:0], moments, num_vertices=2, out=out)
    with pytest.raises(ValueError, match="grad_bary"):
        tetvox.simplex_moments(setup, ids, bary, bary.T, out=moments)
    np.testing.assert_array_equal(out, 7)
    np.testing.assert_array_equal(moments, 7)


def test_geometry_cpu_torch(geometry_case: GeometryCase) -> None:
    torch = pytest.importorskip("torch")
    op, setup, args, expected = geometry_case
    tensors = [torch.from_numpy(a) for a in args]
    record = {k: torch.from_numpy(a) for k, a in setup_fields(setup).items()}
    tensor_setup = tetvox.SimplexSetup(**record)
    for s, inputs in ((tensor_setup, tensors), (setup, [*args[:-1], tensors[-1]])):
        result = op(s, *inputs)
        assert isinstance(result, torch.Tensor) and result.device.type == "cpu"
        np.testing.assert_array_equal(np.asarray(result), expected)
    mixed = op(tensor_setup, *tensors[:-1], args[-1])
    assert isinstance(mixed, np.ndarray)
    np.testing.assert_array_equal(mixed, expected)
    out = torch.full_like(torch.from_numpy(expected), torch.nan)
    assert op(setup, *args, out=out) is out
    np.testing.assert_array_equal(np.asarray(out), expected)
    sentinel = torch.full_like(out, 7.0)
    with patch("tetvox.interpolation._empty") as empty:
        for name, tensor in record.items():
            if tensor.is_floating_point():
                bad = replace(setup, **{name: tensor.clone().requires_grad_()})
                for dest in (None, sentinel):
                    with pytest.raises(TypeError, match="setup requires grad"):
                        op(bad, *args, out=dest)
        for i, tensor in enumerate(tensors):
            if tensor.is_floating_point():
                inputs = tensors.copy()
                inputs[i] = tensor.clone().requires_grad_()
                for dest in (None, sentinel):
                    with pytest.raises(TypeError, match="requires grad"):
                        op(setup, *inputs, out=dest)
        empty.assert_not_called()
    with pytest.raises(TypeError, match="out requires grad"):
        op(setup, *args, out=sentinel.requires_grad_())
    np.testing.assert_array_equal(sentinel.detach().numpy(), 7)


def test_geometry_dlpack(geometry_case: GeometryCase) -> None:
    op, setup, args, expected = geometry_case
    record = {k: cast(Array, DLPackArray(a)) for k, a in setup_fields(setup).items()}
    wrapped = tetvox.SimplexSetup(**record)
    inputs = [cast(Array, DLPackArray(a)) for a in args]
    with pytest.raises(TypeError, match="pass out="):
        op(wrapped, *inputs)
    storage = np.full_like(expected, np.nan)
    out = cast(Array, DLPackArray(storage))
    assert op(wrapped, *inputs, out=out) is out
    np.testing.assert_array_equal(storage, expected)
    np.testing.assert_array_equal(op(wrapped, *inputs[:-1], args[-1]), expected)


def test_geometry_cuda_rejection(geometry_case: GeometryCase) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    op, setup, args, expected = geometry_case
    out = np.full_like(expected, 7)
    with patch("tetvox.interpolation._empty") as empty:
        for name, a in setup_fields(setup).items():
            gpu = torch.from_numpy(a).cuda()
            for dest in (None, out):
                with pytest.raises(TypeError):
                    op(replace(setup, **{name: gpu}), *args, out=dest)
            with pytest.raises(TypeError):
                op(replace(setup, **{name: cast(Array, DLPackArray(gpu))}), *args)
        for i, a in enumerate(args):
            gpu = torch.from_numpy(a).cuda()
            for dest in (None, out):
                with pytest.raises(TypeError):
                    op(setup, *args[:i], gpu, *args[i + 1 :], out=dest)
        empty.assert_not_called()
    gpu_out = torch.from_numpy(out).cuda()
    with pytest.raises(TypeError):
        op(setup, *args, out=gpu_out)
    np.testing.assert_array_equal(out, 7)
    if not tetvox.cuda_enabled:
        record = {k: torch.from_numpy(a).cuda() for k, a in setup_fields(setup).items()}
        inputs = [torch.from_numpy(a).cuda() for a in args]
        with patch("tetvox.interpolation._empty") as empty:
            for dest in (None, gpu_out):
                with pytest.raises(TypeError):
                    op(tetvox.SimplexSetup(**record), *inputs, out=dest)
            empty.assert_not_called()
    np.testing.assert_array_equal(gpu_out.cpu().numpy(), 7)


def native_backward(
    mesh: Mesh, setup: tetvox.SimplexSetup[np.float64], ids: Indices, bary: ref.Real, grad: ref.Real
) -> tuple[ref.Real, ref.Real]:
    """The two independent branches of ops 8-11, sharing the same field gradient."""
    n = len(mesh.positions)
    df = tetvox.interpolate_vjp_values(ids, bary, mesh.simplices, grad, num_vertices=n)
    gb = tetvox.interpolate_vjp_bary(ids, mesh.simplices, mesh.values, grad)
    moments = tetvox.simplex_moments(setup, ids, bary, gb)
    dv = tetvox.vertex_grad(setup, mesh.simplices, moments, num_vertices=n)
    return dv, df


@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("cost_type", [SquaredError, SamsegDataTerm])
def test_native_finite_differences(dim: int, cost_type: Callable[[ref.Real], FieldCost]) -> None:
    mesh = small_mesh(dim)
    shape = (7,) * dim
    setup = tetvox.setup_simplices(mesh.positions, mesh.simplices)
    ids, bary = tetvox.rasterize(setup, shape)
    field = tetvox.interpolate(ids, bary, mesh.simplices, mesh.values)
    rng = np.random.default_rng(SEED)
    cost = cost_type(rng.uniform(0.25, 1.25, field.shape))
    mask = (ids >= 0) & (rng.random(shape) > 0.2)
    loss, grad = cost.value_and_grad(field, mask)
    assert grad is not None
    dv, df = native_backward(mesh, setup, ids, bary, grad)
    check_continuous(mesh, ids, cost, mask, loss, dv, df)

    def raster_loss(positions: ref.Real) -> float:
        trial = tetvox.setup_simplices(positions, mesh.simplices)
        owners, weights = tetvox.rasterize(trial, shape)
        np.testing.assert_array_equal(owners, ids)
        field = tetvox.interpolate(owners, weights, mesh.simplices, mesh.values)
        return cost.value_and_grad(field, mask)[0]

    check_lattice(mesh, dv, raster_loss)


def check_continuous(
    mesh: Mesh, ids: Indices, cost: FieldCost, mask: Array, loss: float, dv: ref.Real, df: ref.Real
) -> None:
    """Solve continuously at snapped positions, independent of the native inverse."""
    h = 2.0**-tetvox.DEFAULT_SNAP_BITS
    snapped = np.rint(mesh.positions / h) * h
    vertices = mesh.simplices[ids[mask]]
    x = np.argwhere(mask)

    def continuous(positions: ref.Real, values: ref.Real) -> float:
        # Solve the continuous interpolation problem at fixed owners, without setup normals.
        v = positions[vertices]
        edges = (v[:, 1:] - v[:, :1]).swapaxes(1, 2)
        weights = np.linalg.solve(edges, (x - v[:, 0])[..., None])[..., 0]
        assert np.all(weights > 0) and np.all(weights.sum(axis=1) < 1)
        trial = np.zeros((*mask.shape, mesh.values.shape[1]))
        trial[mask] = np.einsum("vj,vjc->vc", ref.full_bary(weights), values[vertices])
        return cost.value_and_grad(trial, mask)[0]

    assert loss == pytest.approx(continuous(snapped, mesh.values), abs=FORMULA_ATOL)
    expected_v = central_differences(lambda v: continuous(v, mesh.values), snapped)
    expected_f = central_differences(lambda f: continuous(snapped, f), mesh.values)
    np.testing.assert_allclose(dv, expected_v, rtol=0, atol=FD_ATOL)
    np.testing.assert_allclose(df, expected_f, rtol=0, atol=FD_ATOL)


def check_lattice(mesh: Mesh, dv: ref.Real, raster_loss: Callable[[ref.Real], float]) -> None:
    """Take a one-unit step on the actual raster, with fixed ownership."""
    h = 2.0**-tetvox.DEFAULT_SNAP_BITS
    snapped = np.rint(mesh.positions / h) * h
    index = np.unravel_index(np.argmax(np.abs(dv)), dv.shape)
    delta = np.zeros_like(snapped)
    delta[index] = h
    slope = (raster_loss(snapped + delta) - raster_loss(snapped - delta)) / (2 * h)
    assert dv[index] == pytest.approx(slope, abs=FD_ATOL)


def check_native_samseg(
    mesh: Mesh, setup: tetvox.SimplexSetup[np.float64], ids: Indices, bary: ref.Real
) -> None:
    """Compare to Van Leemput §2.1 using vertex likelihoods and direct linear solves."""
    field = tetvox.interpolate(ids, bary, mesh.simplices, mesh.values)
    likelihoods = np.random.default_rng(SEED).uniform(0.25, 1.25, field.shape)
    owned = ids >= 0
    loss, grad = SamsegDataTerm(likelihoods).value_and_grad(field, owned)
    assert grad is not None
    dv, df = native_backward(mesh, setup, ids, bary, grad)

    vertices = mesh.simplices[ids[owned]]
    pi = ref.full_bary(bary[owned])
    ell = np.einsum("vjc,vc->vj", mesh.values[vertices], likelihoods[owned])
    mixture = (pi * ell).sum(axis=1)
    np.testing.assert_allclose(
        (field[owned] * likelihoods[owned]).sum(axis=1), mixture, rtol=0, atol=FORMULA_ATOL
    )
    assert loss == pytest.approx(-np.log(mixture).sum(), abs=FORMULA_ATOL)
    r = ell / mixture[:, None]
    h = 2.0**-tetvox.DEFAULT_SNAP_BITS
    v = np.rint(mesh.positions[vertices] / h) * h
    direction = np.linalg.solve(v[:, 1:] - v[:, :1], (r[:, 1:] - r[:, :1])[..., None])[..., 0]
    expected = np.zeros_like(dv)
    np.add.at(expected, vertices, pi[:, :, None] * direction[:, None, :])
    np.testing.assert_allclose(dv, expected, rtol=0, atol=FORMULA_ATOL)
    expected_values = ref.interpolate_vjp_values(ids, bary, mesh.simplices, grad, len(df))
    scale = np.zeros_like(df)
    np.add.at(scale, vertices, np.abs(pi[:, :, None] * grad[owned][:, None, :]))
    counts = np.bincount(vertices.ravel(), minlength=len(df))[:, None]
    check_reduction(df, expected_values, scale, counts)


@pytest.mark.parametrize("dim", DIMS)
def test_native_samseg(dim: int) -> None:
    positions, simplices = kuhn_grid(2, dim)
    values = np.random.default_rng(SEED).dirichlet(np.ones(4), len(positions))
    mesh = tetvox.SimplexMesh(3 * positions, simplices, values)
    setup = tetvox.setup_simplices(mesh.positions, simplices)
    check_native_samseg(mesh, setup, *tetvox.rasterize(setup, (7,) * dim))


def test_native_samseg_adult_atlas(adult_atlas: Path) -> None:
    mesh = tetvox.load_atlas_npz(adult_atlas, dtype=np.float64).mesh
    assert mesh.values.shape[1] == 44
    setup = tetvox.setup_simplices(mesh.positions, mesh.simplices)
    assert tetvox.count_skipped(setup) == (0, 0)
    ids, bary = tetvox.rasterize(setup, tuple(int(v) for v in mesh.positions.max(axis=0)))
    take = np.random.default_rng(SEED).choice(ids.size, ATLAS_SAMPLES, replace=False)
    check_native_samseg(mesh, setup, ids.ravel()[take], bary.reshape(-1, 3)[take])


def test_native_selected_slope() -> None:
    positions, simplices = kuhn_grid(1, 2)
    mesh = tetvox.SimplexMesh(2 * positions, simplices, np.array([[0.0], [4.0], [2.0], [0.0]]))
    setup = tetvox.setup_simplices(mesh.positions, simplices)
    ids, bary = tetvox.rasterize(setup, (3, 3))
    grad = np.zeros_like(tetvox.interpolate(ids, bary, simplices, mesh.values))
    grad[1, 1] = 1
    grad[ids < 0] = np.nan
    dv, df = native_backward(mesh, setup, ids, bary, grad)
    np.testing.assert_array_equal(dv, [[-0.5, 0.5], [0, 0], [0, 0], [-0.5, 0.5]])
    np.testing.assert_array_equal(df[:, 0], [0.5, 0, 0, 0.5])
