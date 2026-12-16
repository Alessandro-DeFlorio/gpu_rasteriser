# Phase 2C handoff — CPU geometry gradients (`simplex_moments` and `vertex_grad`)

**Completed and reviewed on 2026-12-16.** This brief records the implementation
instructions and [Phase 2B baseline](I2B-cpu-interpolation-backward.md). See
[ADR 0015](../decisions/0015-cpu-interpolation.md), the
[independent review](../knowledge/build.md#phase-2c-review) and the
[geometry measurements](../knowledge/snapping-and-interpolation-error.md#native-cpu-geometry-gradients-phase-2c).
The [Phase 2 plan](I2-cpu-interpolation.md#implementation-sequence) continues with 2D.

## Launch instructions

> Implement only ops 10 (`simplex_moments`) and 11 (`vertex_grad`) on CPU in C++ and
> Python, completing the native CPU backward chain for differentiable interpolation.
> Preserve the NumPy pilot and examples from `94c4916` untouched as the test oracle.
> Read [CLAUDE.md](../../CLAUDE.md), the [architecture](../architecture.md),
> [ADR 0015](../decisions/0015-cpu-interpolation.md), the
> [derivation](../knowledge/samseg-math.md#differentiable-interpolation),
> [snapping and interpolation error](../knowledge/snapping-and-interpolation-error.md)
> and the [build notes](../knowledge/build.md). All Phase 2C design choices are settled
> below; if any new ambiguity arises mid-task, stop and ask rather than guessing.
> Stop after verification and the review report (before committing or starting Phase 2D).
> Leave example migration, installed C++ consumer updates (beyond temporary `scratch/`
> probes), Torch autograd, CUDA backward kernels, layout tuning and the deferred 1D
> setup overflow for their own phases.

Run from the repository root and verify the clean Phase 2B baseline first:

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate tetvox-dev
git status --short --branch
git log -1 --oneline
git diff --exit-code 94c4916 -- examples/python tests/test_interpolation.py
python -m pytest -q -rs tests/test_interpolation.py tests/test_interpolation_cpu.py tests/test_interpolation_vjp_cpu.py
```

The Phase 2B baseline is 163 passing interpolation tests (19 pilot, 64 forward, 80 VJP)
and 411 total Python tests with two multi-GPU skips.

## Agreed contract

Let `G` be the sample shape (rank 1 through `D`), `S` the simplex count, `N` the vertex
count and `D ∈ {1, 2, 3}` the simplex dimension inferred from `setup` (and checked
against `simplices` on op 11). Both Python calls also take keyword-only `out=None` and
`stream=None` (ignored on CPU).

| Python call | Output & computation |
|---|---|
| `simplex_moments(setup, simplex_id, bary, grad_bary)` | `(S, D + 1, D)` in the call's real dtype. Reconstruct `π₀…π_D` in storage dtype, widen to `double` and sum `π_j(x) grad_bary(x)` over owned samples `x` of each simplex `s`. |
| `vertex_grad(setup, simplices, moments, *, num_vertices)` | `(N, D)` in the call's real dtype. For each `ok` simplex `s`, form `A_inv = normals[s, 1:] * bary_scale[s]` in `double` once per simplex, multiply `-moments[s, j] @ A_inv` in `double` and scatter-add into vertex `simplices[s, j]`. Require `num_vertices` even with `out=`. |

### Settled Phase 2C decisions (ADR 0015)

1. **C++ signatures in `tetvox::cpu` ([cpu.hpp](../../csrc/include/tetvox/cpu.hpp)).**
   Keep arguments in Python order with raw output pointers last:
   ```cpp
   template <Real T, std::size_t D>
   void simplex_moments(const SimplexSetupView<T, D>& setup, const int32_t* simplex_id,
                        const T* bary, const T* grad_bary, int64_t num_samples, T* moments);

   template <Real T, std::size_t D>
   void vertex_grad(const SimplexSetupView<T, D>& setup, const ConnectivityView<D>& connectivity,
                    const T* moments, T* grad_positions);
   ```
   Instantiate each op for `float` and `double` and `D = 1, 2, 3`. This gives six
   specializations per op per archive, 12 per archive and 24 across both packages.

2. **Shared host/device procedure in [interpolation.hpp](../../csrc/include/tetvox/interpolation.hpp).**
   Use `tetvox::simplex_inverse` to compute `A_inv` in `double` from
   `normals[1…D]` and `bary_scale`, then `tetvox::corner_position_grad` to evaluate
   `-m @ A_inv` for each active corner moment row. Both procedures are `TETVOX_HD`
   so CPU and Phase 4 CUDA share one sign and row/column convention (`normals[s, 1:]` holds
   the rows of `A_s⁻¹ / bary_scale[s]`, matching `-(moments @ inverse)` in
   [`_interpolation.py`](../../examples/python/_interpolation.py)). Compile-check
   `interpolation.hpp` with `nvcc -arch=native` across all six `(T, D)` pairs as in Phase 2A.

3. **Automatic allocation (`out=None`) and pre-allocation checks.**
   Follow the upstream cotangent: `simplex_moments` allocates like `grad_bary`, and
   `vertex_grad` allocates like `moments`. Before allocating `out`, reject `requires_grad`
   and CUDA arrays across **all** inputs — including all seven arrays of `setup` — and
   validate ranks/dimensions needed to form the output shape (`num_vertices >= 0`, valid `D`,
   matching `setup` simplex count) so bad calls never allocate large buffers.

4. **Validation order, skipped records and zero-upstream shortcuts.**
   Run all validation before touching outputs or taking any empty/zero shortcut:
   - `simplex_moments`: check `0 <= setup.num_simplices <= INT32_MAX`, `num_samples >= 0`,
     and `PTRDIFF_MAX` byte bounds for `simplex_id` (`int32_t`), `bary` and `grad_bary` (`T`),
     and `(S, (D + 1) * D)` in **`double`** (even for `float` and even when
     `num_samples == 0`). Scan `simplex_id` in parallel and throw `std::invalid_argument` if
     any entry is outside `[-1, S)` **or** names a simplex with
     `setup.status[owner] != SimplexStatus::ok` — **unconditionally, even if `grad_bary[i]`
     is all zeros**.
   - `vertex_grad`: check `detail::check_connectivity_counts(num_vertices, connectivity.num_simplices)`,
     require `connectivity.num_simplices == setup.num_simplices`, check `PTRDIFF_MAX` byte
     bounds for `simplices` (`int32_t`), `moments` (`T`), `normals` (`int64_t`) and `(N, D)`
     in **`double`** (even when `S == 0`), and run `detail::check_vertex_indices(connectivity)`
     across **all `S` rows** of `simplices` (including rows whose `status != ok`).
   - Empty-work bypass: if output size is `0`, return after validation. If `num_samples == 0`
     in op 10 (with `S > 0`) or `num_simplices == 0` in op 11 (with `N > 0`), fill the output
     directly with `T{0}` and return **without allocating** the `double` scratch vector.
   - Zero-upstream shortcuts: in op 10 skip unowned samples (`owner == -1`) and samples whose
     entire `D`-vector `grad_bary[i]` is `T{0}` before reading `bary[i]`. In op 11 skip
     records with `setup.status[s] != SimplexStatus::ok` **before** reading `normals`,
     `bary_scale` or `moments[s]`; for `ok` simplices, skip any corner `j` whose `D`-vector
     `moments[s, j]` is entirely `T{0}` before multiplying or issuing atomics. (A row containing
     `NaN` alongside zeros is not all-zero because `NaN != 0` is `true`, so `NaN` propagates
     through ordinary arithmetic.)

5. **OpenMP and reduction precision.**
   Parallelise op 10 over samples and op 11 over simplices (`schedule(static)`), retaining the
   serial build path when OpenMP is disabled. Accumulate via `std::atomic_ref<double>::fetch_add`
   with `std::memory_order_relaxed` directly into zeroed `double` outputs, or into one zeroed
   `std::vector<double>` scratch buffer of the output element count for `float`, casting once
   to `float` after the parallel reduction. Overwrite every output element on reuse (including
   empty/skipped simplex rows and unused vertices).

## Implementation and review checklist

1. **C++ headers & implementation.**
   - Add the `TETVOX_HD` per-simplex/corner geometry-backward helper to
     [interpolation.hpp](../../csrc/include/tetvox/interpolation.hpp).
   - Declare `simplex_moments` and `vertex_grad` in [cpu.hpp](../../csrc/include/tetvox/cpu.hpp)
     with exact contract comments and implement + explicitly instantiate them in
     [interpolation_cpu.cpp](../../csrc/src/interpolation_cpu.cpp).
2. **Nanobind bindings & Python wrappers.**
   - Bind `simplex_moments` and `vertex_grad` for `float` and `double` (CPU device) in
     [module.cpp](../../csrc/bindings/module.cpp), reusing `setup_args()` / `make_view<T, D>`,
     `with_dim`, `sample_count<D>` and `require_sample_shape` (remembering zero-extent checks
     before multiplying extents). Release the GIL.
   - Add typed wrappers `simplex_moments` and `vertex_grad` in
     [interpolation.py](../../src/tetvox/interpolation.py) and export them in
     [`__init__.py`](../../src/tetvox/__init__.py) (`__all__`).
   - Regenerate [\_core.pyi](../../src/tetvox/_core.pyi) in the default CUDA-enabled build.
3. **Tests (`tests/test_interpolation_geometry_cpu.py` or extending VJP tests cleanly).**
   - Compare ops 10 and 11 independently against [`examples/python/_interpolation.py`](../../examples/python/_interpolation.py)
     across `D ∈ {1, 2, 3}` and `dtype ∈ {float32, float64}`, including single-channel and
     zero-channel upstream chains, 1D–3D slices/subsets of 3D rasters, empty sample grids,
     empty meshes (`S = 0`, `N > 0` and `S = 0`, `N = 0`), shared faces, repeated owners and
     trailing unused vertices.
   - Use deterministic Higham reduction bounds (`check_reduction` from
     [test_interpolation_vjp_cpu.py](../../tests/test_interpolation_vjp_cpu.py)):
     $\gamma_{k_s + 1}$ for op 10 (`k_s` owned samples in simplex `s`) and
     $\gamma_{D k_v + 2}$ for op 11 (`k_v` `ok` incident corners at vertex `v`). Stress
     cancellation (`2**12`) and high fan-in (`8,192` samples in one simplex for op 10;
     `8,192` simplices sharing one vertex for op 11).
   - Dedicated hazard & contract tests:
     - **Poisoned skipped simplices (op 11):** mesh with `inverted` and `outside_window`
       records whose `setup.normals` are overwritten with `INT64_MAX`, `setup.bary_scale`
       with `NaN`, and `moments[skipped]` with `NaN` → `vertex_grad` produces finite exact
       results from the `ok` simplices.
     - **Skipped owner rejection (op 10):** `simplex_id` naming an `inverted` or
       `outside_window` simplex raises `ValueError` even when `grad_bary` is all zeros,
       leaving a prefilled `out=` buffer untouched.
     - **Zero-upstream nonfinite shielding:** op 10 with `grad_bary[i] == 0` and `bary[i] = NaN`
       produces `0`; partially zero `grad_bary[i]` or `moments[s, j]` with one `NaN`
       propagates `NaN`.
     - **Output reuse & validation:** prefilled `NaN` `out=` buffers overwritten completely;
       rejected calls (bad shapes, mismatched dtypes, non-contiguous views, CUDA tensors,
       `requires_grad=True` on any input or `setup` field or `out=`, out-of-range vertex or
       owner IDs, `simplices` count disagreeing with `setup`) leave prefilled `out=` intact;
       mixed NumPy + CPU Torch allocation follows `grad_bary` (op 10) and `moments` (op 11);
       custom CPU DLPack wrapper works via `out=`.
   - **Full native chain (ops 7 → cost → 8 & 9 → 10 → 11):**
     Run both unchanged pilot costs ([`_costs.py`](../../examples/python/_costs.py):
     `SquaredError` and `SamsegDataTerm`) through the complete native CPU chain and verify:
     - float64 continuous linear-solve finite differences at snapped positions (`D = 1, 2, 3`),
     - 1-lattice-unit step through `setup_simplices → rasterize → interpolate` with unchanged
       owners,
     - direct Van Leemput §2.1 SAMSEG formula (`A⁻ᵀ Σ_x π_i r̄`) on synthetic meshes and on the
       optional 8,192-sample 44-class adult atlas fixture.

## Verification and handback

```bash
python -m nanobind.stubgen -m tetvox._core -o src/tetvox/_core.pyi
OMP_DYNAMIC=FALSE OMP_NUM_THREADS=1 python -m pytest -q -k interpolation
OMP_DYNAMIC=FALSE OMP_NUM_THREADS=4 python -m pytest -q -k interpolation
scripts/check.sh -rs
git diff --exit-code 94c4916 -- examples/python tests/test_interpolation.py
git diff --check
git status --short --branch
```

In addition to `scripts/check.sh -rs`:
1. Compile-check `tetvox/interpolation.hpp` with `nvcc -arch=native` for all six `(T, D)`
   instantiations in a temporary probe under `scratch/`.
2. Run temporary Debug C++ consumers against both `build/cpp/install` and
   `build/cpp-cpu-only/install` testing ops 10 and 11 in every `(T, D)`, output overwrite,
   empty grids/meshes, zero scratch allocations (`operator new` count) when `num_samples == 0`
   or `num_simplices == 0`, mismatched `setup.num_simplices != connectivity.num_simplices`,
   skipped-owner rejection, poisoned skipped records, and `PTRDIFF_MAX / sizeof(double)` size
   boundaries. Check `nm -C --defined-only` for all 24 new symbol instantiations.
3. Run the isolated CPU-only serial Python build without OpenMP
   (`-DTETVOX_ENABLE_CUDA=OFF -DCMAKE_DISABLE_FIND_PACKAGE_OpenMP=TRUE`, see
   [build.md](../knowledge/build.md#cpu-interpolation-checks)) across the full interpolation
   test suite.
4. Remove all temporary `scratch/` probes after verification.
5. Measure and record max errors vs the unrounded `float64` pilot, multi-thread spread (20
   runs), 1-thread and 4-thread median/p95 timings, and `double` scratch bytes for ops 10 and
   11 (plus full backward chain 8–11) on the **Disk**, **Adult** (8,192 samples) and
   **Cancellation** workloads using the exact method of
   [snapping-and-interpolation-error.md](../knowledge/snapping-and-interpolation-error.md#native-cpu-interpolation-gradients-phase-2b).
6. Update [snapping-and-interpolation-error.md](../knowledge/snapping-and-interpolation-error.md),
   [build.md](../knowledge/build.md), [architecture.md](../architecture.md) and
   [ROADMAP.md](../ROADMAP.md), then stop and report for review before committing.
