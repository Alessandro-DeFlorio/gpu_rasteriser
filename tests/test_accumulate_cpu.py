"""Fused CPU SAMSEG against the field formulation and explicit geometry operations."""

import numpy as np
import pytest
from conftest import kuhn_grid

import tetvox
from tetvox._typing import F


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("axis", [-1, 0])
@pytest.mark.parametrize("masked", [False, True])
def test_fused_matches_field(dim: int, dtype: type[F], axis: int, masked: bool) -> None:
    # Non-cubic grid with clipped simplices, shared-face ties, and unowned voxels.
    positions, simplices = kuhn_grid(3, dim)
    positions = positions * 3 - 1
    shape: tuple[int, ...] = tuple(range(9, 9 + dim))
    setup = tetvox.setup_simplices(positions.astype(dtype), simplices)
    ids, bary = tetvox.rasterize(setup, shape)
    rng = np.random.default_rng(42)
    channels = 44 if masked else 7
    alphas = rng.dirichlet(np.ones(channels), len(positions)).astype(dtype)
    likelihoods = rng.uniform(0.25, 1.25, (*shape, channels)).astype(dtype)
    mask = rng.random(shape) > 0.3 if masked else None
    active = ids >= 0
    if mask is not None:
        active &= mask
    likelihoods[~active] = np.nan
    floor = 0.125 if masked else 0.0
    image = np.ascontiguousarray(np.moveaxis(likelihoods, -1, axis))
    value, moments = tetvox.accumulate_samseg(
        setup, simplices, alphas, image, mask=mask, channel_axis=axis, evidence_floor=floor
    )
    assert isinstance(value, float) and moments.dtype == dtype

    field = tetvox.interpolate(ids, bary, simplices, alphas)
    mixture = floor + (field[active].astype(np.float64) * likelihoods[active]).sum(axis=-1)
    upstream = np.zeros_like(field)
    upstream[active] = -likelihoods[active] / mixture[:, None]
    gb = tetvox.interpolate_vjp_bary(ids, simplices, alphas, upstream)
    expected = tetvox.simplex_moments(setup, ids, bary, gb)
    grad = tetvox.vertex_grad(setup, simplices, moments, num_vertices=len(positions))
    reference = tetvox.vertex_grad(setup, simplices, expected, num_vertices=len(positions))
    # The field path rounds its three intermediates. Each simplex has at most 3**D samples.
    tol = 2e-6 if dtype is np.float32 else 1e-12
    np.testing.assert_allclose(value, -np.log(mixture).sum(), rtol=tol, atol=tol)
    np.testing.assert_allclose(moments, expected, rtol=tol, atol=tol)
    np.testing.assert_allclose(grad, reference, rtol=tol, atol=tol)

    value, again = tetvox.accumulate_samseg(
        setup,
        simplices,
        alphas,
        image,
        mask=np.zeros(shape, bool),
        channel_axis=axis,
        evidence_floor=floor,
        out=moments,
    )
    assert again is moments and value == 0 and not moments.any()


def test_floor_and_reused_output() -> None:
    s = np.array([[0, 1]], np.int32)
    setup = tetvox.setup_simplices(np.array([[0.0], [2.0]]), s)
    a = np.eye(2)
    likelihood = np.array([[0.0, 1.0], [1.0, 2.0]])
    # The first voxel has zero evidence. Adding 1 gives mixtures 1 and 2.5.
    value, out = tetvox.accumulate_samseg(setup, s, a, likelihood, evidence_floor=1.0)
    assert value == pytest.approx(-np.log(2.5))
    np.testing.assert_allclose(out.ravel(), [-1.2, -0.2])
    for bad in (0.0, -1.0, np.inf, np.nan):
        likelihood[0, 0] = bad
        out.fill(1)
        value, again = tetvox.accumulate_samseg(
            setup, s, a, likelihood, evidence_floor=0.0, out=out
        )
        assert value == np.inf and again is out and not out.any()


@pytest.mark.parametrize("bad_position", [0.0, np.inf])
def test_invalid_trial_and_connectivity(bad_position: float) -> None:
    s = np.array([[0, 1], [1, 2]], np.int32)
    setup = tetvox.setup_simplices(np.array([[0.0], [2.0], [bad_position]]), s)
    # An invalid record has no readable geometry, even when the image is empty.
    setup.fractions[1] = np.nan
    a = np.array([[1.0], [2.0], [3.0]])
    out = np.empty((2, 2, 1))
    for n in (0, 2):
        out.fill(1)
        value, _ = tetvox.accumulate_samseg(setup, s, a, np.ones((n, 1)), evidence_floor=0, out=out)
        assert value == np.inf and not out.any()
    s[1, 0] = -1
    out.fill(1)
    with pytest.raises(ValueError, match="simplex index"):
        tetvox.accumulate_samseg(setup, s, a, np.empty((0, 1)), evidence_floor=0, out=out)
    assert (out == 1).all()


def test_empty_mesh_and_grid() -> None:
    positions, simplices = kuhn_grid(1, 2)
    for s, shape in ((simplices[:0], (2, 3)), (simplices, (3, 0))):
        setup = tetvox.setup_simplices(positions, s)
        value, moments = tetvox.accumulate_samseg(
            setup, s, np.eye(4), np.full((*shape, 4), np.nan), evidence_floor=0
        )
        assert value == 0 and moments.shape == (len(s), 3, 2) and not moments.any()


def test_missing_weight_uses_stored_precision() -> None:
    # At voxel 2, pi_1 rounds to float32(2/3). Reconstructing pi_0 gives a different
    # last bit than evaluating its plane independently. Only corner zero has a likelihood.
    s = np.array([[0, 1]], np.int32)
    setup = tetvox.setup_simplices(np.array([[0], [3]], np.float32), s)
    _, bary = tetvox.rasterize(setup, (3,))
    weight = float(np.float32(1) - bary[2, 0])
    value, _ = tetvox.accumulate_samseg(
        setup,
        s,
        np.array([[1], [0]], np.float32),
        np.ones((3, 1), np.float32),
        mask=np.array([False, False, True]),
        evidence_floor=0,
    )
    assert value == pytest.approx(-np.log(weight), rel=1e-14)


def test_validation_precedes_writes() -> None:
    positions, s = kuhn_grid(1, 2)
    setup = tetvox.setup_simplices(positions, s)
    a = np.eye(4)
    image = np.ones((2, 3, 4))
    out = np.full((2, 3, 2), 7.0)
    for floor in (-1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="evidence_floor"):
            tetvox.accumulate_samseg(setup, s, a, image, evidence_floor=floor, out=out)
    for bad in (image[0], image[..., :2].copy()):
        with pytest.raises(ValueError, match="likelihoods"):
            tetvox.accumulate_samseg(setup, s, a, bad, evidence_floor=0, out=out)
    with pytest.raises(ValueError, match="mask"):
        tetvox.accumulate_samseg(
            setup, s, a, image, mask=np.ones((3, 2), bool), evidence_floor=0, out=out
        )
    with pytest.raises(ValueError, match="channel_axis"):
        tetvox.accumulate_samseg(setup, s, a, image, channel_axis=1, evidence_floor=0, out=out)
    with pytest.raises(ValueError, match="moments"):
        tetvox.accumulate_samseg(setup, s, a, image, evidence_floor=0, out=out[:1])
    with pytest.raises(ValueError, match="simplices"):
        tetvox.accumulate_samseg(setup, s[:1], a, image, evidence_floor=0, out=out)
    for wrong in (image.astype(np.float32), image[::-1]):
        with pytest.raises(TypeError):
            tetvox.accumulate_samseg(setup, s, a, wrong, evidence_floor=0, out=out)
    assert (out == 7).all()


def test_torch_cpu() -> None:
    torch = pytest.importorskip("torch")
    positions, s = kuhn_grid(1, 2)
    setup = tetvox.setup_simplices(positions, s)
    a = torch.eye(4, dtype=torch.float64)
    image = torch.ones((2, 3, 4), dtype=torch.float64)
    mask = torch.ones((2, 3), dtype=torch.bool)
    value, moments = tetvox.accumulate_samseg(setup, s, a, image, mask=mask, evidence_floor=0)
    assert isinstance(moments, torch.Tensor) and value == 0 and not moments.any()
    with pytest.raises(TypeError, match="requires grad"):
        tetvox.accumulate_samseg(setup, s, a, image.requires_grad_(), evidence_floor=0)
