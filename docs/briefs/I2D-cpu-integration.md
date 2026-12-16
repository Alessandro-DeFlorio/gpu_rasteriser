# Phase 2D handoff — CPU integration, examples, C++ consumer and optimisation pilot

**Owner decisions settled on 2026-12-16.** This brief closes Phase 2 on branch
`differentiable-interpolation` from the reviewed [Phase 2C baseline](I2C-cpu-geometry-backward.md)
(`6dfd436`, 487 passing Python tests with two multi-GPU skips). See
[ADR 0015](../decisions/0015-cpu-interpolation.md), [I2-cpu-interpolation.md](I2-cpu-interpolation.md)
and [ROADMAP.md](../ROADMAP.md#in-progress).

## Launch instructions

> Implement Phase 2D on `differentiable-interpolation`: migrate all five runnable Python examples
> to native CPU `tetvox` interpolation/gradient ops, move the NumPy reference oracle to
> `tests/interpolation_reference.py`, extend the installed C++ consumer (`examples/cpp/main.cpp`)
> to exercise CPU ops 7–11, update user and project documentation, and run an early CPU
> GD/Adam optimisation and step-timing pilot in gitignored `scratch/`.
> Read [CLAUDE.md](../../CLAUDE.md), [architecture.md](../architecture.md),
> [interpolation-mvp.md](../interpolation-mvp.md), [ADR 0015](../decisions/0015-cpu-interpolation.md)
> and [build.md](../knowledge/build.md).
> All Phase 2D design choices are settled below; if any new ambiguity arises mid-task, stop and ask
> rather than guessing. Do **not** modify `csrc/` library/binding code, `src/tetvox/`, CUDA kernels,
> Torch autograd, or the deferred 1D `setup_simplex` overflow. Stop after full verification and the
> handback report (before committing or merging to `main`).

Verify the clean Phase 2C baseline from the repository root first:

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate tetvox-dev
git status --short --branch
git log -1 --oneline
python -m pytest -q -rs
```

Expected baseline: branch `differentiable-interpolation` at `6dfd436`, 487 passed, 2 skipped.

## Settled Phase 2D decisions (2026-12-16)

### 1. Migrate all five Python examples to native `tetvox` ops

Remember the argument order difference between the old helper and the public API:
`_common.interpolate(values, simplices, simplex_id, bary)` becomes
`tetvox.interpolate(simplex_id, bary, simplices, values)`.

1. **[`examples/python/differentiable_interpolation.py`](../../examples/python/differentiable_interpolation.py)**
   - Replace `_common.interpolate` and `_interpolation.backward` with explicit calls to all five
     native CPU operations:
     - `tetvox.interpolate(simplex_id, bary, simplices, mesh.values)`
     - `tetvox.interpolate_vjp_values(simplex_id, bary, simplices, grad_field, num_vertices=len(positions))`
     - `tetvox.interpolate_vjp_bary(simplex_id, simplices, mesh.values, grad_field)`
     - `tetvox.simplex_moments(setup, simplex_id, bary, grad_bary)`
     - `tetvox.vertex_grad(setup, simplices, moments, num_vertices=len(positions))`
   - Keep both unchanged pilot costs (`SamsegDataTerm`, `SquaredError` from `_costs.py`) and the
     shared-field figure. Remove the `import _interpolation` line and update the module docstring
     and comments so they describe the native CPU operations rather than the NumPy backward pass.
   - Verify that printed `loss`, `||grad_positions||`, and `||grad_values||` match the Phase 2C
     float64 NumPy pilot output (within floating-point reduction tolerance, ~1e-12).
2. **[`examples/python/quickstart_2d.py`](../../examples/python/quickstart_2d.py)**
   - Replace `_common.interpolate(values, simplices, simplex_id, bary)[..., 0]` with
     `tetvox.interpolate(simplex_id, bary, simplices, values)[..., 0]`.
3. **[`examples/python/snapping_error.py`](../../examples/python/snapping_error.py)**
   - Replace `_common.interpolate(values, simplices, simplex_id, bary)[..., 0]` with
     `tetvox.interpolate(simplex_id, bary, simplices, values)[..., 0]`.
   - Note in the handback report whether the float32 error at high `k` changes slightly because
     native CPU `interpolate` widens weighted sums to `double` before rounding once to `float32`
     (ADR 0015), whereas `_common.interpolate` accumulated in `float32`.
4. **[`examples/python/samseg_atlas.py`](../../examples/python/samseg_atlas.py)**
   - Replace `_common.interpolate(mesh.values, mesh.simplices, ids, bary[index])` with
     `tetvox.interpolate(np.ascontiguousarray(ids), np.ascontiguousarray(bary[index]), mesh.simplices, mesh.values)`.
     Axis-1 and axis-2 slices of the 3D raster are non-contiguous; making them C-contiguous
     explicitly at the call site is the settled contract ([I2 brief](I2-cpu-interpolation.md#decisions-and-rationale)).
5. **[`examples/python/deformation_loop.py`](../../examples/python/deformation_loop.py)**
   - Replace `_common.interpolate(start_atlas.mesh.values, simplices, ids, pis)` inside
     `label_image` with
     `tetvox.interpolate(np.ascontiguousarray(ids), np.ascontiguousarray(pis), simplices, start_atlas.mesh.values)`
     (`final_labels` passes a non-contiguous axis-2 slice).

### 2. Move the NumPy reference oracle to `tests/interpolation_reference.py`

Match the pattern of [`tests/exact_reference.py`](../../tests/exact_reference.py) so `examples/python/`
contains no dead code:

- Create `tests/interpolation_reference.py` containing:
  - `full_bary` and `interpolate` (moved from `examples/python/_common.py`), and
  - `Real`, `Indices`, `interpolate_vjp_values`, `interpolate_vjp_bary`, `simplex_moments`,
    `vertex_grad`, and `backward` (moved from `examples/python/_interpolation.py`).
- **Preserve exact oracle semantics** in `interpolate(values, simplices, simplex_id, bary)`:
  reconstruct `pi = full_bary(bary[owned])` in `bary.dtype` (preserving float32 `1 - sum(bary)`),
  multiply and sum against `values` promoting to `values.dtype`, and return `values.dtype`.
  [`tests/test_interpolation_cpu.py`](../../tests/test_interpolation_cpu.py) relies on passing
  `values.astype(np.float64)` alongside `float32` `bary`. Use separate dtype `TypeVar`s (e.g. `F`
  and `B`, both constrained to `(np.float32, np.float64)`) so `mypy --strict` passes without casts.
- Delete `examples/python/_interpolation.py`.
- Remove `full_bary` and `interpolate` from `examples/python/_common.py`, keeping the mesh, grid
  shape and colour helpers (`REPO_ROOT`, `F`, `kuhn_cube`, `kuhn_grid`, `template_shape`,
  `id_colours`) and keeping `examples/python/_costs.py` in place (both are used by the examples).
- Update imports in:
  - [`tests/test_interpolation.py`](../../tests/test_interpolation.py)
  - [`tests/test_interpolation_cpu.py`](../../tests/test_interpolation_cpu.py)
  - [`tests/test_interpolation_vjp_cpu.py`](../../tests/test_interpolation_vjp_cpu.py)
  - [`tests/test_interpolation_geometry_cpu.py`](../../tests/test_interpolation_geometry_cpu.py)
  to `import interpolation_reference as ref` (and replace `_common.interpolate` / `_common.full_bary`
  calls in tests with `ref.interpolate` / `ref.full_bary`). Keep all test assertions and tolerances
  unchanged.
- Keep `pythonpath = ["examples/python"]` in [`pyproject.toml`](../../pyproject.toml) (tests still
  import `_common.kuhn_grid` and `_costs`), and update the comment above it to explain that it
  shares example mesh helpers and pilot costs with tests.

### 3. Extend the installed C++ consumer (`examples/cpp/main.cpp`)

Extend `rasterize_kuhn_cube<D>()` in [`examples/cpp/main.cpp`](../../examples/cpp/main.cpp) to link
and verify all five CPU interpolation/gradient operations (`float`, `D = 1, 2, 3`,
`tetvox::ChannelLayout::last`) against both installed CMake packages (`build/cpp` and
`build/cpp-cpu-only`):

- Construct `tetvox::ConnectivityView<D>{simplices.data(), num_vertices, num}` and a 2-channel
  exact linear vertex field $f_c(p) = \sum_{d=0}^{D-1} a_{c,d} p_d + b_c$ (using small dyadic
  coefficients such as `0.25f`, `-0.5f`, `0.125f` so every vertex value and voxel centre value is
  exact in `float` on the integer Kuhn cube `[0, side]^D`, with zero snapping error).
- Run all five ops in sequence:
  1. `tetvox::cpu::interpolate(simplex_id.data(), bary.data(), connectivity, values.data(), voxels, channels, tetvox::ChannelLayout::last, field.data())`
  2. Build a non-trivial per-voxel upstream gradient `grad_field` (`voxels * channels`): set
     distinct non-zero channel weights on owned voxels (e.g., deterministic linear/varying weights
     or constant per-channel weights) and put a non-zero sentinel (e.g. `100.0f`) on unowned voxels
     to confirm unowned samples are ignored.
  3. `tetvox::cpu::interpolate_vjp_values(...)` → `grad_values` (`num_vertices * channels`)
  4. `tetvox::cpu::interpolate_vjp_bary(...)` → `grad_bary` (`voxels * D`)
  5. `tetvox::cpu::simplex_moments(...)` → `moments` (`num * (D + 1) * D`)
  6. `tetvox::cpu::vertex_grad(...)` → `grad_positions` (`num_vertices * D`)
- Verify exact analytic invariants using a named tolerance constant (e.g. `constexpr float kTol = 1e-5f`
  with a comment noting `float` rounding over `side^D` owned voxels):
  - **Forward:** `field[i, c]` matches $f_c(x_i)$ at every owned voxel (`simplex_id[i] >= 0`) and
    is exact `0.0f` at every unowned voxel.
  - **Value VJP:** partition of unity
    $\sum_v \text{grad\_values}[v, c] = \sum_{x \text{ owned}} \text{grad\_field}[x, c]$ per
    channel, and adjoint dot-product identity
    $\langle \text{grad\_values}, \text{values} \rangle = \langle \text{grad\_field}_{\text{owned}}, \text{field}_{\text{owned}} \rangle$.
  - **Bary VJP:** at every owned voxel `i` with owner `s = simplex_id[i]`,
    `grad_bary[i, m]` matches $\sum_c (f_c(v_{s,m+1}) - f_c(v_{s,0}))\,\text{grad\_field}[i, c]$
    for `m = 0..D-1`, and is exact `0.0f` at every unowned voxel.
  - **Geometry VJP (`simplex_moments` + `vertex_grad`):** exact translation-shift identity
    $\sum_v \text{grad\_positions}[v, d] = -\sum_{x \text{ owned}} \sum_c \text{grad\_field}[x, c]\, a_{c,d}$
    for each axis `d = 0..D-1` (shifting all vertices by $+\delta p$ shifts the linear field
    everywhere inside by $-a_c \cdot \delta p$), plus all entries finite.
- Print a concise per-dimension status line and fail (`return false`) if any check fails. Keep the
  file tidy and `clang-format`-clean.

### 4. Early CPU GD/Adam optimisation & timing pilot in `scratch/`

Write a self-contained throwaway script in gitignored `scratch/phase2d_optim_pilot.py` (leave it in
`scratch/` for the owner to inspect/re-run; verify `git status` remains clean of untracked files).

Run two reproducible CPU checks using **only** the public `tetvox` ops 1–11 (no Torch autograd
wrapper; use either a small NumPy Adam implementation or leaf CPU tensors with `torch.optim.Adam`
assigning `.grad = ...`):

1. **2D disk registration (correctness & ergonomics check):**
   - Start from the 2D jittered Kuhn mesh and displaced foreground/background disk of
     `examples/python/differentiable_interpolation.py`, keeping boundary vertices fixed via a
     boolean mask on `grad_positions`.
   - Test both `SquaredError` and `SamsegDataTerm` with plain gradient descent and Adam (say
     50–100 steps, fixed seed), checking `tetvox.count_skipped(setup)` before `rasterize` on every
     trial step (halving/backtracking the step if any simplex inverts or goes outside window).
   - Optionally include a lightweight 2D mesh-quality regulariser (e.g., quadratic displacement or
     edge-length spring, or 2D area-preserving Ashburner-style term) if pure data-term updates
     fold simplices quickly — report clearly what happens both with and without regularisation so
     Phase 3 knows what friction to expect.
   - Report initial loss, final loss, step count, skipped/rejected trial count, runtime per step,
     and any API/optimisation friction observed (line search, fold rejection, ownership flips,
     boundary masks, `out=` reuse).
2. **3D adult-atlas CPU step timing breakdown (if `atlases/adult_template/atlas_adult.npz` exists):**
   - Warm up once, then time 10 iterations in `float32` reusing `out=` buffers on the default
     OpenMP thread count (report `OMP_NUM_THREADS` / CPU count, median and p95 ms per op, and
     approximate buffer/RSS footprint):
     - **Fixed-mesh value fitting** (raster computed once and reused): `interpolate` → simple
       `SquaredError` value+grad → `interpolate_vjp_values` → Adam/GD update.
     - **Moving-mesh position fitting** (full step): `setup_simplices` → `count_skipped` →
       `rasterize` → `interpolate` → simple `SquaredError` value+grad → `interpolate_vjp_bary` →
       `simplex_moments` → `vertex_grad` → Adam/GD update.
   - Note: on the full `181×217×181 × 44` grid, dense `float32` `field` and `grad_field` are
     ~1.25 GiB each (~2.5 GiB together). Check available RAM first; if the full 44-class dense grid
     fits comfortably, measure it directly (and optionally also measure an 8-channel subset or
     active-voxel gather to show memory-bandwidth scaling). If memory is tight, report why and
     measure an 8-channel subset plus the 8,192-sample 44-channel gather.

### 5. Documentation updates

Keep all links valid and follow the repo's documentation protocol (`CLAUDE.md`):

- [`README.md`](../../README.md): update the intro paragraph (currently says the differentiable
  interpolation example uses a float64 NumPy reference) to reflect that it now runs on the native
  CPU ops.
- [`examples/python/README.md`](../../examples/python/README.md): update the "Differentiable
  interpolation" section to describe the native CPU `tetvox` ops and point to
  `tests/interpolation_reference.py` for the independent NumPy test oracle.
- [`docs/interpolation-mvp.md`](../interpolation-mvp.md): update the opening paragraph to note
  that Phases 2A–2D are complete, the examples use native CPU ops, the C++ consumer covers ops
  7–11, and the NumPy reference lives in `tests/interpolation_reference.py`.
- [`docs/architecture.md`](../architecture.md): update "Executable reference for ops 7–11" and
  any reference to `examples/python/_interpolation.py` / `examples/cpp/` coverage.
- [`docs/knowledge/snapping-and-interpolation-error.md`](../knowledge/snapping-and-interpolation-error.md):
  fix the stale link to `examples/python/_interpolation.py` (pointing to
  `tests/interpolation_reference.py` instead) and add a concise **Phase 2D integration and CPU
  optimisation pilot** subsection recording the 2D registration summary, 3D adult-atlas per-op CPU
  step timings, and any `snapping_error.py` float32 observation.
- [`docs/briefs/I2-cpu-interpolation.md`](I2-cpu-interpolation.md): update the top status header
  to note Phase 2D is complete and link this brief. (Do not alter historical 2B/2C briefs.)
- [`docs/ROADMAP.md`](../ROADMAP.md): move Phase 2D from `In progress` to `Done`, list Phase 3 as
  the next item, remove resolved ergonomics item 3 ("Migrate examples in Phase 2D"), and note any
  concrete Phase 3 friction surfaced by the `scratch/` pilot.

## Verification and handback

Run all quality gates and verify there are no stale references or unintended changes:

```bash
scripts/check.sh -rs
python examples/python/differentiable_interpolation.py   # with MPLBACKEND=Agg, check printed norms
MPLBACKEND=Agg python examples/python/quickstart_2d.py
MPLBACKEND=Agg python examples/python/snapping_error.py
MPLBACKEND=Agg python examples/python/samseg_atlas.py
MPLBACKEND=Agg python examples/python/deformation_loop.py
grep -rn "_interpolation\|_common\.interpolate\|_common\.full_bary" examples/ tests/ README.md pyproject.toml || true
git diff --exit-code 6dfd436 -- csrc/ src/
git diff --check
git status --short --branch
```

In the handback report include:
1. Summary of changed/moved/deleted files and confirmation that `csrc/` and `src/` are untouched.
2. Output of `scripts/check.sh -rs` (test counts, C++ consumer output in both CUDA and CPU-only builds, and headless example runs).
3. Comparison of `differentiable_interpolation.py` printed metrics against Phase 2C and any `snapping_error.py` float32 note.
4. Full results of the `scratch/phase2d_optim_pilot.py` runs (2D GD/Adam trajectories & friction notes + 3D adult-atlas per-op CPU timing table and peak memory).
5. Any new open questions or recommendations for Phase 3.

Stop after verification and the report so the owner/reviewer can inspect, commit Phase 2D, and
fast-forward merge `differentiable-interpolation` into `main`.
