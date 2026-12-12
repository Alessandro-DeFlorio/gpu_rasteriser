"""Quickstart: rasterise a small 2D triangle mesh and look at what tetvox returns.

Run cell by cell in VS Code (the `# %%` markers), or as a script:
`python examples/python/quickstart_2d.py`. Every op works the same way in 1D, 2D and 3D; 2D is
simply the easiest to look at.
"""

# %%
import _common
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from matplotlib.axes import Axes

import tetvox

CELLS = 6  # cells per axis
CELL_SIZE = 5  # pixels per cell
JITTER = 1.0  # max random move of an interior vertex, pixels (below CELL_SIZE / 4: no inversion)
DTYPE = np.float32  # positions and values; np.float64 works the same way

# %%
# A mesh is positions (N, D) in pixel index space (pixel centres at integer points) and simplices
# (T, D + 1) int32, every simplex positively oriented. Each vertex carries values (N, C); here one
# linear field, which a piecewise-linear interpolator reproduces exactly.
positions_f64, simplices = _common.kuhn_grid(CELLS, 2, scale=CELL_SIZE, jitter=JITTER)
positions = positions_f64.astype(DTYPE)


def linear_field(p: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """f(p) = 0.3 p_0 - 0.2 p_1 + 1 at points p (..., 2)."""
    return 0.3 * p[..., 0] - 0.2 * p[..., 1] + 1.0


values = linear_field(positions_f64)[:, None].astype(DTYPE)  # (N, 1)
shape = _common.template_shape(positions)  # covers the mesh: (CELLS * CELL_SIZE + 1,) * 2
print(f"{len(positions)} vertices, {len(simplices)} triangles, grid {shape}")

# %%
# Step 1: per-simplex setup (snapping, face normals, ownership offsets). Done once per mesh
# position; every later op reads this record. Skipped simplices (inverted, or too large for the
# exact integer test) are reported, not raised.
setup = tetvox.setup_simplices(positions, simplices)
print("skipped:", tetvox.count_skipped(setup))

# %%
# Step 2: rasterise. simplex_id (*shape) is the owning triangle of each pixel centre (-1 where
# none), bary (*shape, 2) holds pi_1 and pi_2 (pi_0 = 1 - pi_1 - pi_2).
simplex_id, bary = tetvox.rasterize(setup, shape)
owned = simplex_id >= 0
print(f"owned pixels: {owned.sum()} of {owned.size}")
# The domain is half-open: the mesh covers [0, CELLS * CELL_SIZE]^2, and the pixel centres on its
# far edges belong to whatever mesh would continue it there, so here to nobody.
far_edges = np.zeros(shape, dtype=bool)
far_edges[-1, :] = far_edges[:, -1] = True
print("unowned pixels are exactly the far row and column:", np.array_equal(~owned, far_edges))

# %%
# Axis convention: array axis 0 is position column 0. imshow draws axis 0 downwards (rows) and
# axis 1 to the right, so the mesh is drawn with x = positions[:, 1] and y = positions[:, 0].
rows, cols = np.indices(shape)


def draw_mesh(ax: Axes, colour: str = "k") -> None:
    """Triangle edges in the image's coordinates."""
    ax.triplot(positions[:, 1], positions[:, 0], simplices, color=colour, linewidth=0.6)


fig, ax = plt.subplots(figsize=(6, 6))
ax.imshow(_common.id_colours(simplex_id))
draw_mesh(ax)
ax.plot(cols.ravel(), rows.ravel(), ".", color="k", markersize=1.5)
ax.set_title("simplex_id (one colour per triangle; white: unowned)")
ax.set_xlabel("axis 1")
ax.set_ylabel("axis 0")

# %%
# Barycentrics: each pi_j is 1 at vertex j of the owning triangle and 0 on the opposite edge.
pi = np.concatenate([1 - bary.sum(axis=-1, keepdims=True), bary], axis=-1)
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for j, ax in enumerate(axes):
    image = ax.imshow(np.ma.masked_where(~owned, pi[..., j]), vmin=0, vmax=1, cmap="viridis")
    draw_mesh(ax, "w")
    ax.set_title(f"pi_{j}")
    fig.colorbar(image, ax=ax, shrink=0.8)

# %%
# Interpolation: sum_j pi_j * values[vertex j]. For a linear field the result equals the field at
# every owned pixel centre, up to two small errors: rounding in DTYPE, and the snapping of the
# vertices to multiples of 2**-snap_bits pixel (ADR 0006: ownership and pi use the snapped
# geometry). Snapping moves a vertex by up to 2**-15 pixel at the default snap_bits = 14, so the
# error is up to about |grad f| * 3e-5, largest around the vertices that snapping moved most: the
# bumps in the error map. Pass snap_bits=24 to setup_simplices and it falls to DTYPE's rounding.
interpolated = _common.interpolate(values, simplices, simplex_id, bary)[..., 0]
exact = linear_field(np.stack([rows, cols], axis=-1).astype(np.float64))
error = np.where(owned, np.abs(interpolated - exact), 0.0)
print(f"max |interpolated - exact| over owned pixels: {error.max():.2e}")

fig, axes = plt.subplots(1, 2, figsize=(11, 5))
image = axes[0].imshow(np.ma.masked_where(~owned, interpolated), cmap="viridis")
draw_mesh(axes[0], "w")
axes[0].set_title("interpolated linear field")
fig.colorbar(image, ax=axes[0], shrink=0.8)
image = axes[1].imshow(np.ma.masked_where(~owned, error), cmap="magma")
axes[1].set_title(f"|interpolated - exact| ({np.dtype(DTYPE).name})")
fig.colorbar(image, ax=axes[1], shrink=0.8)

plt.show()
