"""Complete detached CUDA interpolation evaluations, including the caller's cost."""

from typing import Any

import _cuda_costs
import interpolation_reference as ref
import numpy as np
import pytest
from _costs import SamsegDataTerm, SquaredError
from conftest import kuhn_grid
from test_interpolation import DIMS, FORMULA_ATOL, SEED, small_mesh
from test_interpolation_cpu import AXES, DTYPES, Array, Indices
from test_interpolation_geometry_cpu import check_continuous, check_lattice, native_backward
from test_interpolation_vjp_cuda import positive_zeros
from test_raster_cuda import to_gpu, to_host

import tetvox

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(
    not (tetvox.cuda_enabled and torch.cuda.is_available()),
    reason="needs a CUDA build of tetvox and a CUDA device",
)


def prepare(
    positions: Array, simplices: Indices, shape: tuple[int, ...]
) -> tuple[tetvox.SimplexSetup[Any], Indices, Array]:
    """Check trial validity before every ownership launch, including lattice trials."""
    setup = tetvox.setup_simplices(positions, simplices)
    assert tetvox.count_skipped(setup) == (0, 0)
    assert np.all(to_host(tetvox.count_claims(setup, shape)) <= 1)
    return setup, *tetvox.rasterize(setup, shape)


def backward(
    setup: tetvox.SimplexSetup[Any],
    ids: Indices,
    bary: Array,
    simplices: Indices,
    values: Array,
    grad: Array,
    axis: int,
    stream: int | None = None,
) -> tuple[Array, Array, Array, Array]:
    n = len(values)
    df = tetvox.interpolate_vjp_values(
        ids, bary, simplices, grad, num_vertices=n, channel_axis=axis, stream=stream
    )
    gb = tetvox.interpolate_vjp_bary(ids, simplices, values, grad, channel_axis=axis, stream=stream)
    moments = tetvox.simplex_moments(setup, ids, bary, gb, stream=stream)
    dv = tetvox.vertex_grad(setup, simplices, moments, num_vertices=n, stream=stream)
    return dv, df, gb, moments


@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("samseg", [False, True])
def test_masked_chain(dim: int, dtype: type[np.floating], axis: int, samseg: bool) -> None:
    # Dyadic data make the complete chain exact, including the cost's upstream
    # vector. Use 16 channels to exercise the four-lane float32 dot product.
    points, cells = kuhn_grid(2, dim)
    positions = (points * 2).astype(dtype)
    shape = (5,) * dim
    rng = np.random.default_rng(SEED)
    values = rng.integers(1, 8, (len(points) + 1, 16)).astype(dtype) / 16
    values[:, 0] = 0.5
    cpu = tetvox.setup_simplices(positions, cells)
    owners, weights = tetvox.rasterize(cpu, shape)
    s, v = to_gpu(cells), to_gpu(values)
    gpu, ids, bary = prepare(to_gpu(positions), s, shape)
    np.testing.assert_array_equal(to_host(ids), owners)
    np.testing.assert_array_equal(to_host(bary), weights)
    # Dense grid, then an unordered subset with a repeat and an unowned sample.
    take = [2, 0, 2, -1, 1]
    samples = [
        (owners, weights, ids, bary),
        (
            owners.ravel()[take],
            weights.reshape(-1, dim)[take],
            torch.as_tensor(ids).flatten()[take],
            torch.as_tensor(bary).reshape(-1, dim)[take],
        ),
    ]
    for owner, pi, gid, gpi in samples:
        expected = ref.interpolate(values.astype(np.float64), cells, owner, pi)
        np.testing.assert_array_equal(tetvox.interpolate(owner, pi, cells, values), expected)
        field = tetvox.interpolate(gid, gpi, s, v, channel_axis=axis)
        actual = np.moveaxis(to_host(field), axis, -1)
        np.testing.assert_array_equal(actual, expected)
        assert positive_zeros(actual[owner < 0])
        data = np.zeros_like(expected)
        if samseg:
            # Evidence = 1 with nonconstant vertex likelihoods and a nonzero slope.
            data[..., 0] = 2 * (1 - expected[..., 1])
            data[..., 1] = 1
        else:
            data.fill(0.25)
        for empty in (False, True):
            mask = owner >= 0
            mask.reshape(-1)[1::3] = False
            if empty:
                mask.fill(False)
            data[~mask] = np.nan
            cost = SamsegDataTerm(data) if samseg else SquaredError(data)
            loss, u = cost.value_and_grad(expected, mask)
            assert u is not None
            obs = torch.as_tensor(np.moveaxis(data.astype(dtype), -1, axis), device="cuda")
            grad = torch.full_like(torch.as_tensor(field), torch.nan)
            fn = _cuda_costs.samseg if samseg else _cuda_costs.squared_error
            result = fn(
                torch.as_tensor(field), obs, torch.as_tensor(mask, device="cuda"), axis, grad
            )
            assert result is not None and result.item() == loss
            np.testing.assert_array_equal(np.moveaxis(to_host(grad), axis, -1), u)
            assert positive_zeros(np.moveaxis(to_host(grad), axis, -1)[~mask])
            outputs = backward(gpu, gid, gpi, s, v, grad, axis)
            gb = ref.interpolate_vjp_bary(owner, cells, values.astype(np.float64), u)
            moments = ref.simplex_moments(cpu, owner, pi, gb)
            oracle = (
                ref.vertex_grad(cpu, cells, moments, len(v)),
                ref.interpolate_vjp_values(owner, pi, cells, u, len(v)),
                gb,
                moments,
            )
            host = backward(cpu, owner, pi, cells, values, u.astype(dtype), -1)
            for device, native, target in zip(outputs, host, oracle, strict=True):
                np.testing.assert_array_equal(to_host(device), target)
                np.testing.assert_array_equal(native, target)
                if empty:
                    assert positive_zeros(to_host(device))
            assert positive_zeros(to_host(outputs[2])[~mask])
            for output in outputs[:2]:
                assert positive_zeros(to_host(output)[-1])


@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("samseg", [False, True])
def test_cost_and_finite_differences(dim: int, samseg: bool) -> None:
    mesh = small_mesh(dim)
    shape = (7,) * dim
    s, v = to_gpu(mesh.simplices), to_gpu(mesh.values)
    cpu = tetvox.setup_simplices(mesh.positions, mesh.simplices)
    owners, pi = tetvox.rasterize(cpu, shape)
    rng = np.random.default_rng(SEED)
    data = rng.uniform(0.25, 1.25, (*shape, mesh.values.shape[1]))
    mask = (owners >= 0) & (rng.random(shape) > 0.2)
    obs, active = torch.as_tensor(data, device="cuda"), torch.as_tensor(mask, device="cuda")
    fn = _cuda_costs.samseg if samseg else _cuda_costs.squared_error
    cost = SamsegDataTerm(data) if samseg else SquaredError(data)

    def evaluate(p: ref.Real) -> tuple[float, tetvox.SimplexSetup[Any], Indices, Array, Array]:
        setup, ids, bary = prepare(to_gpu(p), s, shape)
        np.testing.assert_array_equal(to_host(ids), owners)
        field = torch.as_tensor(tetvox.interpolate(ids, bary, s, v))
        grad = torch.empty_like(field)
        loss = fn(field, obs, active, -1, grad)
        assert loss is not None
        return float(loss), setup, ids, bary, grad

    loss, setup, ids, bary, grad = evaluate(mesh.positions)
    dv, df, _, _ = map(to_host, backward(setup, ids, bary, s, v, grad, -1))
    for native in (False, True):
        field = (
            tetvox.interpolate(owners, pi, mesh.simplices, mesh.values)
            if native
            else ref.interpolate(mesh.values, mesh.simplices, owners, pi)
        )
        expected, u = cost.value_and_grad(field, mask)
        assert u is not None
        assert abs(loss - expected) <= FORMULA_ATOL
        reverse = native_backward if native else ref.backward
        ev, ef = reverse(mesh, cpu, owners, pi, u)
        np.testing.assert_allclose(dv, ev, rtol=0, atol=FORMULA_ATOL)
        np.testing.assert_allclose(df, ef, rtol=0, atol=FORMULA_ATOL)
    check_continuous(mesh, owners, cost, mask, loss, dv, df)
    check_lattice(mesh, dv, lambda p: evaluate(p)[0])


@pytest.mark.parametrize("dtype", DTYPES)
def test_graph_replay_selected_slope(dtype: type[np.floating]) -> None:
    # Prepare the raster on the caller's stream, before capture. Keep all inputs
    # and outputs alive, and change the observation between replays.
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        points, cells = kuhn_grid(1, 2)
        s = to_gpu(cells)
        v = to_gpu(np.array([[0], [4], [2], [0]], dtype))
        setup, ids, bary = prepare(to_gpu((2 * points).astype(dtype)), s, (3, 3))
        mask = torch.zeros((3, 3), dtype=torch.bool, device="cuda")
        mask[1, 1] = True
        target = torch.zeros((3, 3, 1), dtype=torch.as_tensor(v).dtype, device="cuda")
        grad = torch.empty_like(target)

        def chain() -> tuple[Array, Array, Array, Array]:
            field = tetvox.interpolate(ids, bary, s, v, stream=stream.cuda_stream)
            _cuda_costs.squared_error(torch.as_tensor(field), target, mask, -1, grad)
            return backward(setup, ids, bary, s, v, grad, -1, stream.cuda_stream)

        chain()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = chain()
        for scale in (1, -2, 0):
            target.fill_(-scale)
            graph.replay()
            dv, df = map(to_host, outputs[:2])
            slope = np.array([[-0.5, 0.5], [0, 0], [0, 0], [-0.5, 0.5]])
            np.testing.assert_array_equal(dv, scale * slope)
            np.testing.assert_array_equal(df[:, 0], scale * np.array([0.5, 0, 0, 0.5]))


@pytest.mark.parametrize("dtype", DTYPES)
def test_no_evidence_floor(dtype: type[np.floating]) -> None:
    # At x=1 the field is the smallest positive normal. The reciprocal is
    # large, but cancels exactly against the vertex difference in op 9.
    tiny = float(np.finfo(dtype).tiny)
    cells = to_gpu(np.array([[0, 1]], np.int32))
    values = to_gpu(np.array([[0], [2 * tiny]], dtype))
    setup, ids, bary = prepare(to_gpu(np.array([[0], [2]], dtype)), cells, (2,))
    field = torch.as_tensor(tetvox.interpolate(ids, bary, cells, values))
    obs = torch.ones_like(field)
    grad = torch.empty_like(field)
    mask = torch.tensor([False, True], device="cuda")
    assert _cuda_costs.samseg(field, obs, mask, -1, grad) is not None
    assert grad[1, 0].item() == -1 / tiny and grad[0, 0].item() == 0
    dv, df, gb, _ = backward(setup, ids, bary, cells, values, grad, -1)
    np.testing.assert_array_equal(to_host(gb), [[0], [-2]])
    np.testing.assert_array_equal(to_host(df), -0.5 / tiny)
    np.testing.assert_array_equal(to_host(dv), 0.5)
    mask.fill_(True)
    for invalid in (0, -1, torch.inf, torch.nan):
        field[0] = invalid
        grad.fill_(7)
        assert _cuda_costs.samseg(field, obs, mask, -1, grad) is None
        assert (grad == 7).all()
