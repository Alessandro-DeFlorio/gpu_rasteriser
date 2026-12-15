"""Float64 NumPy reference for the backward pass of _common.interpolate (ADR 0009 ops 8-11).

Use the setup and raster from the same forward pass. The derivatives hold ownership fixed and
treat snapping as the identity at the snapped geometry (ADR 0006). A grid can also be a slice
or a sample of the original raster. This module is for small examples and tests.
"""

import _common
import numpy as np
import numpy.typing as npt

import tetvox

Real = npt.NDArray[np.float64]
Indices = npt.NDArray[np.int32]


def interpolate_vjp_values(
    simplex_id: Indices, bary: Real, simplices: Indices, grad_field: Real, num_vertices: int
) -> Real:
    """Apply W.T to grad_field (*grid, C), including zero rows for unused vertices in (N, C)."""
    owned = simplex_id >= 0
    vertices = simplices[simplex_id[owned]]
    pi = _common.full_bary(bary[owned])
    grad_values = np.zeros((num_vertices, grad_field.shape[-1]))
    np.add.at(grad_values, vertices, pi[:, :, None] * grad_field[owned][:, None, :])
    return grad_values


def interpolate_vjp_bary(
    simplex_id: Indices, simplices: Indices, values: Real, grad_field: Real
) -> Real:
    """Differentiate the field against the D stored weights. Return grad_bary (*grid, D)."""
    owned = simplex_id >= 0
    vertices = simplices[simplex_id[owned]]
    # Increasing any stored weight decreases pi_0 by the same amount.
    differences = values[vertices[:, 1:]] - values[vertices[:, :1]]
    grad_bary = np.zeros((*simplex_id.shape, simplices.shape[1] - 1))
    grad_bary[owned] = np.einsum("vmc,vc->vm", differences, grad_field[owned])
    return grad_bary


def simplex_moments(
    setup: tetvox.SimplexSetup[np.float64], simplex_id: Indices, bary: Real, grad_bary: Real
) -> Real:
    """Sum pi_i * grad_bary over each simplex's samples into moments (T, D + 1, D)."""
    owned = simplex_id >= 0
    pi = _common.full_bary(bary[owned])
    moments = np.zeros(setup.normals.shape)
    np.add.at(moments, simplex_id[owned], pi[:, :, None] * grad_bary[owned][:, None, :])
    return moments


def vertex_grad(
    setup: tetvox.SimplexSetup[np.float64], simplices: Indices, moments: Real, num_vertices: int
) -> Real:
    """Apply -A^(-T) per simplex, then sum incident contributions at each vertex (N, D)."""
    # Skipped records have unspecified normals and scale. Never read them.
    ok = setup.status == tetvox.SimplexStatus.OK
    inverse = setup.normals[ok, 1:] * setup.bary_scale[ok, None, None]
    grad_positions = np.zeros((num_vertices, moments.shape[-1]))
    # Each moment is stored as a row, so the product on the right uses A^(-1).
    np.add.at(grad_positions, simplices[ok], -moments[ok] @ inverse)
    return grad_positions


def backward(
    mesh: tetvox.SimplexMesh[np.float64],
    setup: tetvox.SimplexSetup[np.float64],
    simplex_id: Indices,
    bary: Real,
    grad_field: Real,
) -> tuple[Real, Real]:
    """Propagate grad_field (*grid, C) to independent positions (N, D) and values (N, C)."""
    n = len(mesh.positions)
    grad_values = interpolate_vjp_values(simplex_id, bary, mesh.simplices, grad_field, n)
    grad_bary = interpolate_vjp_bary(simplex_id, mesh.simplices, mesh.values, grad_field)
    moments = simplex_moments(setup, simplex_id, bary, grad_bary)
    return vertex_grad(setup, mesh.simplices, moments, n), grad_values
