"""Compare two objectives on a shared field using native float64 CPU interpolation and gradients.

Run as cells or with `python examples/python/differentiable_interpolation.py`. The two classes
are foreground and background. A displaced disk provides a synthetic observation for both costs.
"""

# %%
import _common
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from _costs import FieldCost, SamsegDataTerm, SquaredError
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import tetvox

CELLS = 8  # triangles on a square mesh with this many cells along each axis
SIDE = 8  # pixels per cell
JITTER = 1.0  # interior vertex jitter, in pixels
RADIUS = 15.0  # disk radius in pixels
WIDTH = 2.5  # width parameter of the logistic edge, in pixels
SHIFT = (-5.0, 9.0)  # displacement of the observation in (row, column) order
SHAPE = (CELLS * SIDE,) * 2
CENTRE = np.asarray(SHAPE) / 2


def disk(
    points: npt.NDArray[np.float64], centre: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Foreground and background probabilities (..., 2) at points (..., 2)."""
    distance = np.linalg.norm(points - centre, axis=-1)
    foreground = 1 / (1 + np.exp((distance - RADIUS) / WIDTH))
    return np.stack((foreground, 1 - foreground), axis=-1)


# %% Rasterise once and interpolate the two priors. Keep these values attached to the vertices
# when differentiating positions, just as a deformable atlas carries its alphas.
positions, simplices = _common.kuhn_grid(CELLS, 2, scale=SIDE, jitter=JITTER)
mesh = tetvox.SimplexMesh(positions, simplices, disk(positions, CENTRE))
setup = tetvox.setup_simplices(positions, simplices)
assert tetvox.count_skipped(setup) == (0, 0)
simplex_id, bary = tetvox.rasterize(setup, SHAPE)
field = tetvox.interpolate(simplex_id, bary, simplices, mesh.values)
active = simplex_id >= 0  # intersect with an image mask here if needed

# %% The same two channels serve as fixed class likelihoods or as a regression target.
pixels = np.moveaxis(np.indices(SHAPE, dtype=np.float64), 0, -1)
observation = disk(pixels, CENTRE + SHIFT)
costs: dict[str, FieldCost] = {
    "SAMSEG data term": SamsegDataTerm(observation),
    "Half-squared error": SquaredError(observation),
}
gradients: dict[str, npt.NDArray[np.float64]] = {}
for name, cost in costs.items():
    loss, grad_field = cost.value_and_grad(field, active)
    if grad_field is None:
        raise ValueError(f"{name} rejected the synthetic field (cost {loss})")
    # The value gradient uses the weights directly. For positions, differentiate with
    # respect to the stored weights, then reduce by simplex and apply the snapped geometry.
    grad_values = tetvox.interpolate_vjp_values(
        simplex_id, bary, simplices, grad_field, num_vertices=len(positions)
    )
    grad_bary = tetvox.interpolate_vjp_bary(simplex_id, simplices, mesh.values, grad_field)
    moments = tetvox.simplex_moments(setup, simplex_id, bary, grad_bary)
    grad_positions = tetvox.vertex_grad(setup, simplices, moments, num_vertices=len(positions))
    gradients[name] = grad_positions
    print(
        f"{name}  loss {loss:.3f}  ||grad_positions|| {np.linalg.norm(grad_positions):.3f}"
        f"  ||grad_values|| {np.linalg.norm(grad_values):.3f}"
    )

# %% The arrows show the descent direction for the data alone, before any deformation prior
# or boundary conditions. Use one scale so the relative magnitudes are visible.
longest = max(float(np.max(np.linalg.norm(g, axis=1))) for g in gradients.values())
scale = longest / SIDE  # draw the largest vector one cell long
row, col = positions.T
fig, axes = plt.subplots(1, len(gradients), figsize=(5.5 * len(gradients), 6.6), squeeze=False)
fig.subplots_adjust(left=0.035, right=0.965, top=0.85, bottom=0.1, wspace=0.1)
fig.suptitle("Position gradients on a shared field", fontsize=17, weight="bold", y=0.965)
edge_colour = "#00675b"
arrow_colour = "#b7370d"
for ax, (name, gradient) in zip(axes[0], gradients.items(), strict=True):
    ax.imshow(field[..., 0], cmap="Blues", vmin=0, vmax=2)
    ax.triplot(col, row, simplices, color="#476384", linewidth=0.6, alpha=0.45)
    ax.contour(observation[..., 0], levels=[0.5], colors=edge_colour, linestyles="--")
    ax.quiver(
        col,
        row,
        -gradient[:, 1],
        -gradient[:, 0],
        angles="xy",
        scale_units="xy",
        scale=scale,
        color=arrow_colour,
        width=0.007,
        minlength=0,
    )
    ax.set_title(name, fontsize=14)
    ax.set_axis_off()
fig.legend(
    handles=[
        Patch(color=plt.get_cmap("Blues")(0.5), label="Foreground prior"),
        Line2D([], [], color=edge_colour, linestyle="--", label="Observed boundary"),
        Line2D([], [], color=arrow_colour, marker=">", markevery=[1], label="Negative gradient"),
    ],
    loc="lower center",
    bbox_to_anchor=(0.5, 0.015),
    ncol=3,
    frameon=False,
)
plt.show()
