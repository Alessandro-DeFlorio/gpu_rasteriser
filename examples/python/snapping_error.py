"""Snapping and interpolation error: what `snap_bits` costs in accuracy, and why.

tetvox snaps every vertex to a multiple of 2**-k voxel (k = `snap_bits`, default 14) before
rasterising, so that ownership can be decided exactly in integers (ADR 0006). Ownership and the
barycentrics both use the snapped vertices, so the interpolated field is that of a slightly moved
mesh. This example measures the error that causes on a small 2D mesh carrying a linear field, which
a piecewise-linear interpolator would otherwise reproduce exactly. The derivation is in
docs/knowledge/snapping-and-interpolation-error.md.

Run cell by cell in VS Code (the `# %%` markers), or as a script:
`python examples/python/snapping_error.py`.
"""

# %%
import _common
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt

import tetvox

CELLS = 6  # cells per axis
CELL_SIZE = 5  # pixels per cell
JITTER = 1.0  # max random move of an interior vertex, pixels (no inversion below CELL_SIZE / 4)
GRADIENT = np.array([0.3, -0.2])  # a in the linear field f(p) = a . p + 1
SLIDE_STEPS = 400  # positions of the sliding vertex in the staircase cell
SLIDE_LATTICE_STEPS = 4  # how many lattice steps of 2**-DEFAULT_SNAP_BITS the vertex slides

positions_f64, simplices = _common.kuhn_grid(CELLS, 2, scale=CELL_SIZE, jitter=JITTER)
shape = _common.template_shape(positions_f64)
pixels = np.moveaxis(np.indices(shape), 0, -1).astype(np.float64)  # (*shape, 2) pixel centres


def linear_field(p: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """f(p) = a . p + 1 at points p (..., 2)."""
    return np.asarray(p @ GRADIENT + 1.0, dtype=np.float64)


def interpolated(
    positions: npt.NDArray[_common.F], values: npt.NDArray[_common.F], snap_bits: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
    """The interpolated field (*shape) in float64 and the mask of owned pixels."""
    setup = tetvox.setup_simplices(positions, simplices, snap_bits=snap_bits)
    simplex_id, bary = tetvox.rasterize(setup, shape)
    field = _common.interpolate(values, simplices, simplex_id, bary)[..., 0]
    return field.astype(np.float64), simplex_id >= 0


# %%
# (a) Maximum error over the owned pixels against k, for both dtypes. The values are computed from
# the positions as tetvox sees them (after the cast to the dtype), so only snapping and the rounding
# inside tetvox remain. Snapping moves a vertex by at most 2**-(k+1) pixel per axis, and the error
# at a pixel is a . (a convex combination of the vertices' moves), so it is at most
# ||a||_1 * 2**-(k+1): the dashed line. Below it the dtype's rounding takes over.
ks = np.arange(tetvox.MAX_SNAP_BITS + 1)
bound = np.abs(GRADIENT).sum() * 2.0 ** -(ks + 1.0)
fig, ax = plt.subplots(figsize=(7, 5))
for dtype in (np.float32, np.float64):
    positions = positions_f64.astype(dtype)
    values = linear_field(positions.astype(np.float64))[:, None].astype(dtype)
    errors: list[float] = []
    for k in range(tetvox.MAX_SNAP_BITS + 1):
        field, owned = interpolated(positions, values, k)
        errors.append(float(np.max(np.abs(field - linear_field(pixels))[owned])))
    ax.semilogy(ks, errors, "o-", label=f"measured, {np.dtype(dtype).name}")
    at_default = errors[tetvox.DEFAULT_SNAP_BITS]
    print(f"{np.dtype(dtype).name}: max error {at_default:.2e} at the default k")
ax.semilogy(ks, bound, "k--", label="bound ||a||_1 2^-(k+1)")
ax.axvline(tetvox.DEFAULT_SNAP_BITS, color="grey", linewidth=0.8)
ax.set_xlabel("snap_bits k")
ax.set_ylabel("max |interpolated - exact| over owned pixels")
ax.set_title("Interpolation error of a linear field against snap_bits")
ax.legend()

# %%
# (b) Snapping makes the interpolated value a step function of the vertex positions. One interior
# vertex slides along axis 0 by a few lattice steps while its value stays fixed (as samseg's alphas
# stay attached to their vertex). At the default k the value at a pixel next to it changes only
# when the snapped vertex jumps by one lattice step of 2**-k pixel; at k = 24 it changes almost
# continuously. An optimiser therefore sees a piecewise-constant cost; tetvox's gradients are those
# of the snapped mesh (straight-through, ADR 0006).
values_f64 = linear_field(positions_f64)[:, None]
centre = np.array([CELLS // 2 * CELL_SIZE] * 2, dtype=np.float64)
vertex = int(np.argmin(np.linalg.norm(positions_f64 - centre, axis=1)))
row, col = (int(c) for c in np.round(positions_f64[vertex]))
pixel = (row + 1, col)  # a pixel centre next to the vertex
lattice_step = 2.0**-tetvox.DEFAULT_SNAP_BITS
offsets = np.linspace(0.0, SLIDE_LATTICE_STEPS * lattice_step, SLIDE_STEPS)
fig, ax = plt.subplots(figsize=(7, 5))
for k in (tetvox.DEFAULT_SNAP_BITS, tetvox.MAX_SNAP_BITS):
    trace: list[float] = []
    for offset in offsets:
        moved = positions_f64.copy()
        moved[vertex, 0] += offset
        trace.append(float(interpolated(moved, values_f64, k)[0][pixel]))
    ax.plot(offsets / lattice_step, np.array(trace) - trace[0], label=f"snap_bits = {k}")
ax.set_xlabel(f"displacement of vertex {vertex} along axis 0 (lattice steps of 2^-14 pixel)")
ax.set_ylabel(f"change of the interpolated value at pixel {pixel}")
ax.set_title("The interpolated value is a step function of the vertex position")
ax.legend()

# %%
# (c) Where the error lives (float64, default k). Within a simplex the error equals the linear
# interpolation of the per-vertex errors a . (v_i - snapped v_i), so it peaks at the vertices that
# snapping moved most: the dots show those per-vertex errors on the same colour scale.
field, owned = interpolated(positions_f64, values_f64, tetvox.DEFAULT_SNAP_BITS)
error = np.where(owned, field - linear_field(pixels), np.nan)
scale = 2.0**tetvox.DEFAULT_SNAP_BITS
vertex_error = (positions_f64 - np.rint(positions_f64 * scale) / scale) @ GRADIENT
limit = float(np.max(np.abs(vertex_error)))
fig, ax = plt.subplots(figsize=(6.5, 6))
image = ax.imshow(error, cmap="RdBu_r", vmin=-limit, vmax=limit)
ax.triplot(positions_f64[:, 1], positions_f64[:, 0], simplices, color="k", linewidth=0.4)
ax.scatter(
    positions_f64[:, 1],
    positions_f64[:, 0],
    c=vertex_error,
    cmap="RdBu_r",
    vmin=-limit,
    vmax=limit,
    edgecolors="k",
    s=40,
)
ax.set_title("signed error at k = 14 (dots: a . (v - snapped v) per vertex)")
fig.colorbar(image, ax=ax, shrink=0.8)

plt.show()
