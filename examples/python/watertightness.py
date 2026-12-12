"""Watertightness: every voxel centre is owned by exactly one simplex, even on shared edges.

A naive inside test either counts a voxel centre lying on a shared edge (or vertex) once for every
simplex that touches it (closed test, >= 0) or for none of them (open test, > 0). tetvox breaks
these ties exactly (ADR 0006), so a mesh that tiles a region owns each of its voxel centres once.

Run cell by cell in VS Code, or as a script: `python examples/python/watertightness.py`.
"""

# %%
import _common
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from matplotlib.axes import Axes
from matplotlib.colors import ListedColormap, Normalize

import tetvox

CELLS_2D = 4  # cells per axis of the 2D mesh
SCALE_2D = 3  # pixels per cell; an integer, so every vertex and diagonal hits pixel centres
CELLS_3D = 8  # cells per axis of the 3D mesh (6 tets per cell)
SCALE_3D = 4  # voxels per cell
JITTER_3D = 0.6  # max random move of an interior vertex of the 3D mesh, voxels

# %%
# The worst case for ties: a 2D Kuhn grid whose vertices all sit on pixel centres, so many pixel
# centres lie exactly on shared edges and vertices (up to 6 triangles meet at a vertex).
positions, simplices = _common.kuhn_grid(CELLS_2D, 2, scale=SCALE_2D)
shape = _common.template_shape(positions)


def naive_claims(closed: bool) -> npt.NDArray[np.int64]:
    """Claims per pixel of the 2D mesh with a naive inside test: all edge functions >= 0 (closed)
    or > 0 (open). The edge functions are exact here: small integers in float64."""
    centres = np.indices(shape).reshape(2, -1).T.astype(np.float64)  # (P, 2)
    to_vertex = positions[simplices][:, None] - centres[None, :, None]  # (T, P, 3, 2)
    a, b = to_vertex[..., [1, 2, 0], :], to_vertex[..., [2, 0, 1], :]
    edge = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]  # (T, P, 3), all > 0 strictly inside
    inside = (edge >= 0).all(axis=-1) if closed else (edge > 0).all(axis=-1)
    return np.asarray(inside.sum(axis=0).reshape(shape))


def claim_counts(claims: npt.NDArray[np.integer]) -> dict[int, int]:
    """{claims per voxel: number of voxels with that many claims}."""
    values, counts = np.unique(claims, return_counts=True)
    return {int(v): int(c) for v, c in zip(values, counts, strict=True)}


setup = tetvox.setup_simplices(positions, simplices)
panels = {
    "naive closed test (>= 0)": naive_claims(closed=True),
    "naive open test (> 0)": naive_claims(closed=False),
    "tetvox.count_claims": tetvox.count_claims(setup, shape).astype(np.int64),
}
for title, claims in panels.items():
    print(f"{title:<26} {{claims: pixels}} = {claim_counts(claims)}")

# %%
# Claims per pixel centre. tetvox gives 1 everywhere in the half-open square
# [0, CELLS_2D * SCALE_2D)^2 and 0 on the far row and column, which belong to whatever mesh would
# continue this one.


# Claims 0 (a hole) dark grey, 1 (correct) light green, 2 to 6 (overlaps) orange to dark red.
CLAIMS_CMAP = ListedColormap(
    ["#404040", "#c7e9c0", "#fdae6b", "#f16913", "#d94801", "#a63603", "#7f2704"]
)
CLAIMS_NORM = Normalize(vmin=-0.5, vmax=6.5)  # one colour per integer 0..6


def show_claims(ax: Axes, claims: npt.NDArray[np.int64], title: str) -> None:
    """Claims as an image with the count written in each pixel, and the mesh on top."""
    ax.imshow(claims, cmap=CLAIMS_CMAP, norm=CLAIMS_NORM)
    for (i, j), count in np.ndenumerate(claims):
        colour = "w" if count == 0 else "k"
        ax.text(j, i, str(count), ha="center", va="center", fontsize=7, color=colour)
    ax.triplot(positions[:, 1], positions[:, 0], simplices, color="k", linewidth=0.6)
    ax.set_title(title)


fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
for ax, (title, claims) in zip(axes, panels.items(), strict=True):
    show_claims(ax, claims, title)

# %%
# The same in 3D on a jittered Kuhn grid of tetrahedra, and on one with every vertex on a voxel
# centre. count_claims tests every voxel of every tet's box, independently of the row solver that
# rasterize uses, and rasterize must own exactly the voxels claimed once.
for jitter in (0.0, JITTER_3D):
    positions_3d, tets = _common.kuhn_grid(CELLS_3D, 3, scale=SCALE_3D, jitter=jitter)
    shape_3d = _common.template_shape(positions_3d)
    setup_3d = tetvox.setup_simplices(positions_3d, tets)
    claims_3d = tetvox.count_claims(setup_3d, shape_3d)
    simplex_id_3d, _ = tetvox.rasterize(setup_3d, shape_3d)
    print(
        f"3D, {len(tets)} tets, jitter {jitter}: {{claims: voxels}} = {claim_counts(claims_3d)}; "
        f"rasterize owns exactly the voxels claimed once: "
        f"{np.array_equal(simplex_id_3d >= 0, claims_3d == 1)}"
    )

middle = shape_3d[0] // 2
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
axes[0].imshow(_common.id_colours(simplex_id_3d[middle]))
axes[0].set_title(f"jittered 3D mesh: simplex_id, slice axis 0 = {middle}")
image = axes[1].imshow(claims_3d[middle], cmap=CLAIMS_CMAP, norm=CLAIMS_NORM)
axes[1].set_title("claims on the same slice")
fig.colorbar(image, ax=axes[1], shrink=0.8)

plt.show()
