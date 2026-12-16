"""Independent checks for the NumPy pilot of ADR 0009 ops 7-11."""

from collections.abc import Callable
from pathlib import Path

import interpolation_reference as ref
import numpy as np
import pytest
from _costs import FieldCost, SamsegDataTerm, SquaredError
from conftest import kuhn_grid

import tetvox

Mesh = tetvox.SimplexMesh[np.float64]
DIMS = (1, 2, 3)
SEED = 20261215
# Central differences of summed float64 costs on the small meshes below. The step keeps
# every sample inside its original owner. Roundoff in the two sums is amplified by 1 / step.
STEP = 1e-5
FD_ATOL = 2e-8
# Algebraically equivalent float64 expressions with different reduction orders.
FORMULA_ATOL = 1e-12
ATLAS_SAMPLES = 8192  # Bound memory for the 44-channel gather independently of grid size.


def small_mesh(dim: int) -> Mesh:
    """Two cells per axis, shifted off grid planes and diagonals, with a shared interior vertex."""
    positions, simplices = kuhn_grid(2, dim)
    positions *= 3
    interior = np.all(positions == 3, axis=1)
    positions[interior] += np.random.default_rng(0).uniform(-0.38, 0.38, size=dim)
    positions += np.arange(dim) * 0.18 - 0.48
    values = np.random.default_rng(SEED).dirichlet(np.ones(4), len(positions))
    return tetvox.SimplexMesh(positions, simplices, values)


def central_differences(f: Callable[[ref.Real], float], point: ref.Real) -> ref.Real:
    """Perturb every independent component of point, keeping the other inputs fixed."""
    result = np.empty_like(point)
    for i in np.ndindex(point.shape):
        delta = np.zeros_like(point)
        delta[i] = STEP
        result[i] = (f(point + delta) - f(point - delta)) / (2 * STEP)
    return result


@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("cost_type", [SamsegDataTerm, SquaredError])
def test_gradients(dim: int, cost_type: Callable[[ref.Real], FieldCost]) -> None:
    mesh = small_mesh(dim)
    shape = (7,) * dim
    setup = tetvox.setup_simplices(mesh.positions, mesh.simplices)
    assert tetvox.count_skipped(setup) == (0, 0)
    ids, bary = tetvox.rasterize(setup, shape)
    field = ref.interpolate(mesh.values, mesh.simplices, ids, bary)
    assert not field[ids < 0].any()
    rng = np.random.default_rng(SEED)
    cost = cost_type(rng.uniform(0.25, 1.25, field.shape))
    mask = (ids >= 0) & (rng.random(shape) > 0.2)
    loss, grad_field = cost.value_and_grad(field, mask)
    assert grad_field is not None
    assert not grad_field[~mask].any()
    grad_positions, grad_values = ref.backward(mesh, setup, ids, bary, grad_field)

    # Independent continuous forward model from eq. 2. Differentiate *at* the snapped
    # vertices, without rounding each perturbation back to the same lattice point.
    h = 2.0**-tetvox.DEFAULT_SNAP_BITS
    snapped = np.rint(mesh.positions / h) * h
    vertices = mesh.simplices[ids[mask]]
    x = np.argwhere(mask)

    def continuous(positions: ref.Real, values: ref.Real) -> float:
        v = positions[vertices]
        a = (v[:, 1:] - v[:, :1]).swapaxes(1, 2)
        weights = np.linalg.solve(a, (x - v[:, 0])[..., None])[..., 0]
        assert np.all(weights > 0) and np.all(weights.sum(axis=1) < 1)
        f = values[vertices]
        trial = np.zeros_like(field)
        trial[mask] = f[:, 0] + np.einsum("vm,vmc->vc", weights, f[:, 1:] - f[:, :1])
        return cost.value_and_grad(trial, mask)[0]

    assert loss == pytest.approx(continuous(snapped, mesh.values), abs=FORMULA_ATOL)
    dv = central_differences(lambda v: continuous(v, mesh.values), snapped)
    df = central_differences(lambda f: continuous(snapped, f), mesh.values)
    np.testing.assert_allclose(grad_positions, dv, rtol=0, atol=FD_ATOL)
    np.testing.assert_allclose(grad_values, df, rtol=0, atol=FD_ATOL)
    if isinstance(cost, SamsegDataTerm):
        fused, moments = tetvox.accumulate_samseg(
            setup, mesh.simplices, mesh.values, cost.likelihoods, mask=mask, evidence_floor=0.0
        )
        gradient = tetvox.vertex_grad(
            setup, mesh.simplices, moments, num_vertices=len(mesh.positions)
        )
        assert fused == pytest.approx(loss, abs=FORMULA_ATOL)
        np.testing.assert_allclose(gradient, dv, rtol=0, atol=FD_ATOL)

    # Also exercise the actual rasteriser at +/- one lattice step along a vertex coordinate.
    i = np.unravel_index(np.argmax(np.abs(grad_positions)), grad_positions.shape)
    delta = np.zeros_like(snapped)
    delta[i] = h

    def raster_loss(positions: ref.Real) -> float:
        trial = tetvox.setup_simplices(positions, mesh.simplices)
        owners, weights = tetvox.rasterize(trial, shape)
        np.testing.assert_array_equal(owners, ids)
        f = ref.interpolate(mesh.values, mesh.simplices, owners, weights)
        return cost.value_and_grad(f, mask)[0]

    slope = (raster_loss(snapped + delta) - raster_loss(snapped - delta)) / (2 * h)
    assert grad_positions[i] == pytest.approx(slope, abs=FD_ATOL)


def check_samseg_formula(
    mesh: Mesh, setup: tetvox.SimplexSetup[np.float64], ids: ref.Indices, bary: ref.Real
) -> None:
    """Compare the field route (eq. 5) against vertex likelihoods (eq. 6 and §2.1)."""
    field = ref.interpolate(mesh.values, mesh.simplices, ids, bary)
    likelihoods = np.random.default_rng(SEED).uniform(0.25, 1.25, field.shape)
    owned = ids >= 0
    loss, grad_field = SamsegDataTerm(likelihoods).value_and_grad(field, owned)
    assert grad_field is not None
    grad_positions, _ = ref.backward(mesh, setup, ids, bary, grad_field)

    vertices = mesh.simplices[ids[owned]]
    pi = ref.full_bary(bary[owned])
    ell = np.einsum("vjc,vc->vj", mesh.values[vertices], likelihoods[owned])
    mixture = (pi * ell).sum(axis=1)
    np.testing.assert_allclose(
        (field[owned] * likelihoods[owned]).sum(axis=1), mixture, rtol=0, atol=FORMULA_ATOL
    )
    assert loss == pytest.approx(-np.log(mixture).sum(), abs=FORMULA_ATOL)
    # r_j = l_j / mixture remains defined on a face, even when pi_j = 0.
    r = ell / mixture[:, None]
    scale = 2**tetvox.DEFAULT_SNAP_BITS
    v = np.rint(mesh.positions[vertices] * scale) / scale
    a_transpose = v[:, 1:] - v[:, :1]
    direction = np.linalg.solve(a_transpose, (r[:, 1:] - r[:, :1])[..., None])[..., 0]
    expected = np.zeros_like(mesh.positions)
    np.add.at(expected, vertices, pi[:, :, None] * direction[:, None, :])
    np.testing.assert_allclose(grad_positions, expected, rtol=0, atol=FORMULA_ATOL)


@pytest.mark.parametrize("dim", DIMS)
def test_samseg_formula(dim: int) -> None:
    # Include vertex and face ties even when the optional atlas is unavailable.
    positions, simplices = kuhn_grid(2, dim)
    values = np.random.default_rng(SEED).dirichlet(np.ones(4), len(positions))
    mesh = tetvox.SimplexMesh(3 * positions, simplices, values)
    setup = tetvox.setup_simplices(mesh.positions, mesh.simplices)
    check_samseg_formula(mesh, setup, *tetvox.rasterize(setup, (7,) * dim))


def test_samseg_formula_adult_atlas(adult_atlas: Path) -> None:
    mesh = tetvox.load_atlas_npz(adult_atlas, dtype=np.float64).mesh
    setup = tetvox.setup_simplices(mesh.positions, mesh.simplices)
    assert tetvox.count_skipped(setup) == (0, 0)
    shape = tuple(int(v) for v in mesh.positions.max(axis=0))  # half-open template box
    ids, bary = tetvox.rasterize(setup, shape)
    sample = np.random.default_rng(SEED).choice(ids.size, ATLAS_SAMPLES, replace=False)
    check_samseg_formula(mesh, setup, ids.ravel()[sample], bary.reshape(-1, 3)[sample])


def test_shared_face_uses_selected_slope() -> None:
    # At (1,1) the two triangles agree on value zero but have different slopes.
    # The tie-break picks the side x_0 > x_1, where f(x) = x_0 - x_1.
    positions, simplices = kuhn_grid(1, 2)
    values = np.array([[0.0], [4.0], [2.0], [0.0]])
    mesh = tetvox.SimplexMesh(2 * positions, simplices, values)
    setup = tetvox.setup_simplices(mesh.positions, simplices)
    ids, bary = tetvox.rasterize(setup, (3, 3))
    field = ref.interpolate(values, simplices, ids, bary)
    assert field[1, 1, 0] == 0
    upstream = np.zeros_like(field)
    upstream[1, 1] = 1
    upstream[ids < 0] = np.nan  # unowned cells never contribute
    dv, df = ref.backward(mesh, setup, ids, bary, upstream)
    np.testing.assert_array_equal(dv, [[-0.5, 0.5], [0, 0], [0, 0], [-0.5, 0.5]])
    np.testing.assert_array_equal(df[:, 0], [0.5, 0, 0, 0.5])


def test_constant_field_and_unused_vertices() -> None:
    # The middle vertex receives contributions from both segments. The last is unused.
    mesh = tetvox.SimplexMesh(
        np.array([[0.0], [2.0], [4.0], [5.0]]),
        np.array([[0, 1], [1, 2]], np.int32),
        np.ones((4, 2)),
    )
    setup = tetvox.setup_simplices(mesh.positions, mesh.simplices)
    ids, bary = tetvox.rasterize(setup, (6,))
    dv, df = ref.backward(mesh, setup, ids, bary, np.ones((6, 2)))
    np.testing.assert_array_equal(dv, np.zeros_like(dv))
    np.testing.assert_array_equal(df, [[1.5, 1.5], [2, 2], [0.5, 0.5], [0, 0]])


@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan, np.inf])
def test_samseg_mixture_domain_and_mask(bad: float) -> None:
    field = np.array([[0.25, 0.75], [0.5, 0.5]])
    cost = SamsegDataTerm(np.array([[0.5, 1.5], [bad, bad]]))
    with np.errstate(all="raise"):
        assert cost.value_and_grad(field, np.array([True, True])) == (np.inf, None)
        loss, grad = cost.value_and_grad(field, np.array([True, False]))
    assert loss == pytest.approx(-np.log(1.25))
    np.testing.assert_array_equal(grad, [[-0.4, -1.2], [0, 0]])


def test_squared_error_value_and_mask() -> None:
    field = np.array([[1.0, -2.0], [3.0, 4.0]])
    cost = SquaredError(np.array([[2.0, 1.0], [np.nan, np.nan]]))
    loss, grad = cost.value_and_grad(field, np.array([True, False]))
    assert loss == 5.0
    np.testing.assert_array_equal(grad, [[-1.0, -3.0], [0, 0]])


@pytest.mark.parametrize("cost_type", [SamsegDataTerm, SquaredError])
def test_empty_mask(cost_type: Callable[[ref.Real], FieldCost]) -> None:
    field = np.zeros((2, 3, 4))
    cost = cost_type(np.full_like(field, np.nan))
    loss, grad = cost.value_and_grad(field, np.zeros((2, 3), dtype=bool))
    assert loss == 0
    np.testing.assert_array_equal(grad, np.zeros_like(field))
