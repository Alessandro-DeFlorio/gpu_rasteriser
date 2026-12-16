"""A samseg atlas: rasterise the adult tetrahedral atlas on its template grid and look at slices.

The atlas carries per-vertex class priors (samseg "alphas"). Rasterising gives each voxel its tet
and barycentrics, and interpolating the alphas with them gives the prior of every class at every
voxel. Slices are shown in template voxel axes (axis 0 first), not in an anatomical orientation.

Needs the local-only atlas `atlases/adult_template/atlas_adult.npz` (ADR 0003); without it the
example prints a message and stops. Run cell by cell in VS Code, or as a script:
`python examples/python/samseg_atlas.py`.
"""

# %%
import sys
import time

import _common
import matplotlib.pyplot as plt
import numpy as np

import tetvox

ATLAS = _common.REPO_ROOT / "atlases" / "adult_template" / "atlas_adult.npz"
PRIOR_CLASS = "Left-Cerebral-White-Matter"  # the class whose prior is shown

if not ATLAS.exists():
    print(f"{ATLAS} not found (atlases/ is local only, ADR 0003); nothing to show.")
    sys.exit(0)

# %%
# load_atlas_npz returns a SamsegAtlas: the tetvox mesh (positions in template voxel coordinates,
# tets, alphas as per-vertex values) plus samseg's own data (affine, names, colours, ...).
atlas = tetvox.load_atlas_npz(ATLAS)
mesh = atlas.mesh
shape = _common.template_shape(mesh.positions)  # (181, 217, 181): the atlas corners are integers
print(f"{len(mesh.positions)} vertices, {len(mesh.simplices)} tets, {len(atlas.names)} classes")
print(f"template grid {shape}, {np.prod(shape)} voxels")

# %%
# Setup and rasterisation, timed. The first calls allocate their outputs, and pay one-off costs
# (page faults on the new arrays, starting the OpenMP threads). The second calls write into the
# same arrays through out=, as each step of an optimisation loop would.
start = time.perf_counter()
setup = tetvox.setup_simplices(mesh.positions, mesh.simplices)
middle = time.perf_counter()
simplex_id, bary = tetvox.rasterize(setup, shape)
end = time.perf_counter()
print(f"allocating:   setup {1e3 * (middle - start):.1f}, rasterize {1e3 * (end - middle):.1f} ms")

start = time.perf_counter()
tetvox.setup_simplices(mesh.positions, mesh.simplices, out=setup)
middle = time.perf_counter()
tetvox.rasterize(setup, shape, out=(simplex_id, bary))
end = time.perf_counter()
print(f"reusing out=: setup {1e3 * (middle - start):.1f}, rasterize {1e3 * (end - middle):.1f} ms")
print("skipped:", tetvox.count_skipped(setup))
print(f"owned voxels: {(simplex_id >= 0).sum()} of {simplex_id.size}")

# %%
# Three orthogonal slices through the middle of the grid. On each: the owning tet, the most
# probable class (argmax of the interpolated alphas) in the atlas colours, and one class prior.
# Voxels no tet owns (only the far layer of each axis) are white in the first two rows and blank in
# the third. FreeSurfer's colour for cerebral white matter is near-white too.
prior_index = atlas.names.index(PRIOR_CLASS)
class_colours = atlas.colors[:, :3] / 255.0
slices: list[tuple[tuple[int | slice, ...], str, tuple[str, str]]] = [
    (np.s_[shape[0] // 2, :, :], "axis 0", ("axis 1", "axis 2")),
    (np.s_[:, shape[1] // 2, :], "axis 1", ("axis 0", "axis 2")),
    (np.s_[:, :, shape[2] // 2], "axis 2", ("axis 0", "axis 1")),
]
fig, axes = plt.subplots(3, 3, figsize=(13, 13), layout="constrained")
for column, (index, normal, (vertical, horizontal)) in enumerate(slices):
    ids = simplex_id[index]
    owned = ids >= 0
    # Slices across axis 1 or 2 are strided. The native ops require C-contiguous inputs.
    priors = tetvox.interpolate(
        np.ascontiguousarray(ids), np.ascontiguousarray(bary[index]), mesh.simplices, mesh.values
    )  # (rows, cols, K)
    labels = class_colours[priors.argmax(axis=-1)]
    labels[~owned] = 1.0
    axes[0, column].imshow(_common.id_colours(ids))
    axes[0, column].set_title(f"simplex_id\nslice across {normal}", fontsize=9)
    axes[1, column].imshow(labels)
    axes[1, column].set_title(f"most probable class\nslice across {normal}", fontsize=9)
    prior = axes[2, column].imshow(
        np.ma.masked_where(~owned, priors[..., prior_index]), cmap="magma", vmin=0, vmax=1
    )
    axes[2, column].set_title(f"prior of {PRIOR_CLASS}\nslice across {normal}", fontsize=9)
    for ax in axes[:, column]:
        ax.set_xlabel(horizontal)
        ax.set_ylabel(vertical)
fig.colorbar(prior, ax=axes[2], shrink=0.6, label="prior")

plt.show()
