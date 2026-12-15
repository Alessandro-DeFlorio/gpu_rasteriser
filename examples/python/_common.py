"""Helpers shared by the examples: synthetic meshes, grid shapes, interpolation and colouring.

Not part of the tetvox API. The examples import this module as `_common`, which works both when an
example runs as a script (its folder is on `sys.path`) and when it runs cell by cell in VS Code (the
interactive window starts in the file's folder).
"""

import itertools
from pathlib import Path
from typing import TypeVar

import numpy as np
import numpy.typing as npt

REPO_ROOT = Path(__file__).resolve().parents[2]
"""The repository root, where the local-only `atlases/` and `data/` live (ADR 0003)."""

F = TypeVar("F", np.float32, np.float64)


def kuhn_cube(dim: int) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """The unit dim-cube cut into dim! simplices along its main diagonal (Kuhn triangulation).

    Returns:
        corners (2^dim, dim): corner i at the bits of i; simplices (dim!, dim + 1) indices into
        corners, every simplex positively oriented as tetvox requires.
    """
    corners = np.array([[(i >> a) & 1 for a in range(dim)] for i in range(1 << dim)])
    simplices = np.array(
        [np.cumsum([0] + [1 << a for a in order]) for order in itertools.permutations(range(dim))]
    )
    edges = corners[simplices[:, 1:]] - corners[simplices[:, :1]]
    negative = np.linalg.det(edges) < 0
    simplices[negative, :2] = simplices[negative, 1::-1]
    return corners, simplices


def kuhn_grid(
    cells: int, dim: int, *, scale: float = 1.0, jitter: float = 0.0, seed: int = 0
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int32]]:
    """A conforming mesh of cells^dim Kuhn cubes of side `scale`, covering [0, cells * scale]^dim.

    With an integer `scale` and no jitter every vertex sits on a voxel centre and every cube
    diagonal runs through voxel centres: the most ties a rasteriser can meet. `jitter` moves each
    interior vertex by a uniform random amount in [-jitter, jitter] per axis; keep it below about
    a quarter of `scale` so that no simplex inverts.

    Returns:
        positions ((cells + 1)^dim, dim) float64 and simplices (dim! * cells^dim, dim + 1) int32.
    """
    corners, cube_simplices = kuhn_cube(dim)
    axes = [np.arange(cells + 1)] * dim
    lattice = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, dim)
    origins = lattice[np.all(lattice < cells, axis=1)]  # (cells^dim, dim) lowest cube corners
    cube_vertices = np.ravel_multi_index(
        tuple(np.moveaxis(origins[:, None, :] + corners[None], -1, 0)), (cells + 1,) * dim
    )  # (cells^dim, 2^dim) vertex index of each cube corner
    simplices = cube_vertices[:, cube_simplices].reshape(-1, dim + 1).astype(np.int32)
    positions = (lattice * scale).astype(np.float64)
    interior = np.all((lattice > 0) & (lattice < cells), axis=1)
    rng = np.random.default_rng(seed)
    positions[interior] += rng.uniform(-jitter, jitter, size=(int(interior.sum()), dim))
    return positions, simplices


def template_shape(*positions: npt.NDArray[F]) -> tuple[int, ...]:
    """The smallest grid holding every vertex: floor(max) + 1 voxels per axis, over all `positions`
    ((N, D) each). For a samseg atlas, whose corners are integers, this is its template grid."""
    top = np.max([p.max(axis=0) for p in positions], axis=0)
    return tuple(int(v) + 1 for v in np.floor(top))


def full_bary(bary: npt.NDArray[F]) -> npt.NDArray[F]:
    """Reconstruct pi_0 from the stored pi_1..pi_D, returning weights (..., D + 1)."""
    return np.concatenate((1 - bary.sum(axis=-1, keepdims=True), bary), axis=-1)


def interpolate(
    values: npt.NDArray[F],
    simplices: npt.NDArray[np.int32],
    simplex_id: npt.NDArray[np.int32],
    bary: npt.NDArray[F],
) -> npt.NDArray[F]:
    """Per-vertex values at each voxel centre: sum_j pi_j * values[vertex j of the owner].

    Stands in for tetvox's `interpolate` (ADR 0009 op 7) until it is built. Works on any part of a
    grid, e.g. one slice of `simplex_id` and `bary`.

    Args:
        values: (N, C) per-vertex values.
        simplices: (T, D + 1) the mesh's simplices.
        simplex_id: (*grid) owner of each voxel, -1 where unowned, as `tetvox.rasterize` returns.
        bary: (*grid, D) pi_1..pi_D, as `tetvox.rasterize` returns (pi_0 = 1 - their sum).

    Returns:
        (*grid, C) in the dtype of `values`, 0 where unowned.
    """
    owned = simplex_id >= 0
    vertices = simplices[simplex_id[owned]]  # (num_owned, D + 1)
    pi = full_bary(bary[owned])
    field = pi[:, :1] * values[vertices[:, 0]]
    for j in range(1, vertices.shape[-1]):
        field += pi[:, j, None] * values[vertices[:, j]]
    out = np.zeros((*simplex_id.shape, values.shape[1]), dtype=values.dtype)
    out[owned] = field
    return out


def id_colours(simplex_id: npt.NDArray[np.int32], seed: int = 0) -> npt.NDArray[np.float64]:
    """An RGB image (*grid, 3) of `simplex_id`: one random colour per simplex, white where -1."""
    palette = np.random.default_rng(seed).uniform(0.15, 0.95, size=(int(np.max(simplex_id)) + 2, 3))
    palette[-1] = 1.0  # index -1: unowned
    return palette[simplex_id]
