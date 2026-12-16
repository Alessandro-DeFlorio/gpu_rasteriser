"""Deformation loop: re-rasterise a samseg mesh at every step of a deformation, like an optimiser.

samseg fits its atlas to an image by moving the mesh vertices with gradient descent; each cost
evaluation needs the mesh rasterised at the new positions. No per-step trajectory of a real run
was saved (docs/knowledge/samseg-runs.md), so this example moves the vertices linearly from the
start mesh to the final mesh of a real run, which has realistic displacements (median 1.4, max
8.5 voxels). At every step it times setup and rasterisation into reused buffers (out=), checks
watertightness, counts skipped tets and measures how many voxels change owner.

Needs the local-only run `data/samseg_runs/mcrib_sub-001_ses-1mo/` (ADR 0003); without it the
example prints a message and stops. Run cell by cell in VS Code, or as a script:
`python examples/python/deformation_loop.py`. The whole example takes a few seconds on the CPU.
"""

# %%
import os
import sys
import time

import _common
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt

import tetvox

RUN = _common.REPO_ROOT / "data" / "samseg_runs" / "mcrib_sub-001_ses-1mo"
NUM_STEPS = 100  # samseg runs up to 100 gradient-descent steps per outer iteration

if not (RUN / "mesh_start.npz").exists():
    print(f"{RUN} not found (data/ is local only, ADR 0003); nothing to show.")
    sys.exit(0)

# %%
# The start mesh (after affine registration) and the final mesh (after deformation) of one subject.
# Both are in template voxel coordinates and share their tets. The start mesh's alphas (41 classes)
# are the per-vertex values; they move with the vertices.
start_atlas = tetvox.load_atlas_npz(RUN / "mesh_start.npz")
final_atlas = tetvox.load_atlas_npz(RUN / "mesh_final.npz")
start, final = start_atlas.mesh.positions, final_atlas.mesh.positions
simplices = start_atlas.mesh.simplices
print(f"{len(start)} vertices, {len(simplices)} tets")
print("same tets in both meshes:", np.array_equal(simplices, final_atlas.mesh.simplices))
displacement = np.linalg.norm(final - start, axis=1)
print(f"displacement: median {np.median(displacement):.2f}, max {displacement.max():.2f} voxels")
shape = _common.template_shape(start, final)
print(f"grid {shape}, {np.prod(shape)} voxels")

# %%
# Step 0 allocates every output; later steps write into the same arrays through out=.
setup = tetvox.setup_simplices(start, simplices)
simplex_id, bary = tetvox.rasterize(setup, shape)
claims = tetvox.count_claims(setup, shape)
middle_slice = np.s_[:, :, shape[2] // 2]
start_slice = (simplex_id[middle_slice].copy(), bary[middle_slice].copy())
previous_id = simplex_id.copy()
positions = start.copy()

setup_ms: list[float] = []
rasterize_ms: list[float] = []
changed: list[float] = []  # fraction of voxels whose owner changed since the previous step
max_claims: list[int] = []
owned: list[int] = []  # voxels claimed exactly once
skipped: list[int] = []
for step in range(1, NUM_STEPS + 1):
    s = step / NUM_STEPS
    positions[...] = (1 - s) * start + s * final
    t0 = time.perf_counter()
    tetvox.setup_simplices(positions, simplices, out=setup)
    t1 = time.perf_counter()
    tetvox.rasterize(setup, shape, out=(simplex_id, bary))
    t2 = time.perf_counter()
    setup_ms.append(1e3 * (t1 - t0))
    rasterize_ms.append(1e3 * (t2 - t1))
    # Diagnostics, outside the timed part.
    changed.append(float(np.mean(simplex_id != previous_id)))
    previous_id[...] = simplex_id
    tetvox.count_claims(setup, shape, out=claims)
    max_claims.append(int(np.max(claims)))
    owned.append(int(np.count_nonzero(claims == 1)))
    skipped.append(sum(tetvox.count_skipped(setup)))

# %%
# Timing per step, and the invariants. Watertight means no voxel claimed twice (max claims 1) and
# no hole: the mesh boundary does not move, so the number of voxels claimed once stays constant.
threads = os.environ.get("OMP_NUM_THREADS", f"OpenMP default; {os.cpu_count()} CPUs")
print(f"{NUM_STEPS} steps, threads: {threads}")
total_ms = np.add(setup_ms, rasterize_ms)
for name, ms in (("setup_simplices", setup_ms), ("rasterize", rasterize_ms), ("both", total_ms)):
    print(f"  {name:<16} median {np.median(ms):6.1f} ms   p95 {np.percentile(ms, 95):6.1f} ms")
print(f"max claims over all steps: {max(max_claims)} (1 = no overlap)")
print(f"voxels claimed once: {min(owned)} to {max(owned)} (constant = no hole)")
print(f"skipped tets over all steps: {max(skipped)}")
print(f"voxels changing owner per step: median {100 * np.median(changed):.2f} %")

steps = np.arange(1, NUM_STEPS + 1)
fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
axes[0, 0].plot(steps, setup_ms, label="setup_simplices")
axes[0, 0].plot(steps, rasterize_ms, label="rasterize")
axes[0, 0].plot(steps, total_ms, label="both")
axes[0, 0].set(title="time per step", xlabel="step", ylabel="ms", ylim=(0, None))
axes[0, 0].legend()
axes[0, 1].plot(steps, 100 * np.asarray(changed))
axes[0, 1].set(title="voxels whose owner changed since the previous step", xlabel="step")
axes[0, 1].set(ylabel="% of grid", ylim=(0, None))
axes[1, 0].plot(steps, max_claims, label="max claims per voxel")
axes[1, 0].plot(steps, skipped, label="skipped tets")
axes[1, 0].set(title="overlaps and skipped tets (expected: 1 and 0)", xlabel="step")
axes[1, 0].set(ylim=(-0.5, 2.5))
axes[1, 0].legend()
axes[1, 1].plot(steps, np.asarray(owned) - owned[0])
axes[1, 1].set(title=f"voxels claimed once, minus {owned[0]} (expected: 0)", xlabel="step")

# %%
# The most probable class on one slice, at the start and at the end of the deformation, and the
# voxels where it differs.
class_colours = start_atlas.colors[:, :3] / 255.0


def label_image(
    ids: npt.NDArray[np.int32], pis: npt.NDArray[np.float32]
) -> npt.NDArray[np.float64]:
    """RGB image (rows, cols, 3) of the most probable class on a slice of `ids` (rows, cols) and
    `pis` (rows, cols, 3), white where no tet owns the voxel."""
    # The final axis-2 slice is strided, while the saved start slice is already contiguous.
    priors = tetvox.interpolate(
        np.ascontiguousarray(ids), np.ascontiguousarray(pis), simplices, start_atlas.mesh.values
    )
    image = class_colours[priors.argmax(axis=-1)]
    image[ids < 0] = 1.0
    return image


start_labels = label_image(*start_slice)
final_labels = label_image(simplex_id[middle_slice], bary[middle_slice])
differs = np.any(start_labels != final_labels, axis=-1)
fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
axes[0].imshow(start_labels)
axes[0].set_title("most probable class, start mesh")
axes[1].imshow(final_labels)
axes[1].set_title("most probable class, final mesh")
axes[2].imshow(differs, cmap="gray_r")
axes[2].set_title(f"differs ({100 * differs.mean():.1f} % of the slice)")
for ax in axes:
    ax.set(xlabel="axis 1", ylabel="axis 0")

plt.show()
