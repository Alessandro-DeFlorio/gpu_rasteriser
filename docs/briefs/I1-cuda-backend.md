# Brief I1 — First CUDA backend for the rasterisation ops 1–6

Implementation brief for the `implementer` agent. Branch: **`cuda-backend`** (created from `main`
by the launching session). Work one phase at a time; each phase ends at a review gate where the
launching session reviews, runs `/check` and `/code-review`, reports to the owner and commits.

**Status (2026-12-15). All three phases are implemented on `cuda-backend`.**
The phase descriptions below preserve the original requirements and starting state. For current
work, start with the [roadmap](../ROADMAP.md#in-progress). The remaining gate is review and
owner approval before merging into `main`. The original phase 3 launch instructions are obsolete.

- [ADR 0012](../decisions/0012-cuda-backend-contract.md) covers streams, validation and torch.
  [ADR 0013](../decisions/0013-k3-launcher.md) records why the public ops use launcher (c).
  Commit `e074ced` preserves the other launchers, tuning grid and alternate row solver.
- [CUDA backend notes](../knowledge/rasteriser-cuda.md) cover the final implementation,
  verification, kernel resources and timings. [Build notes](../knowledge/build.md) cover the
  environment, toolchain and local data requirements.

## Goal
`tetvox::cuda::*`, the CUDA twins of `tetvox::cpu::*` (ADR 0007, 0009, 0010): `setup_simplices`,
`count_skipped`, `locate`, `barycentrics`, `rasterize`, `count_claims`. They are templates
`<Real T, std::size_t D>`, explicitly instantiated for float/double × D = 1, 2, 3, and identical
to the CPU ops apart from a required trailing `cudaStream_t`. **Every output is bit-identical to
the CPU backend.** That holds by construction, because both backends call the shared
`__host__ __device__` procedures in `csrc/include/tetvox/raster.hpp`. Python reaches the ops
through the existing wrappers, which dispatch on the arrays' device.

## Read first
- `CLAUDE.md`, `docs/ROADMAP.md`, `docs/architecture.md`.
- ADRs 0004–0012. The most relevant:
  - 0006: rule and arithmetic;
  - 0008: validation and the multi-claim policy;
  - 0009: the op inventory and C++/Python shape;
  - 0010: dimension-generic code; the CUDA points D1–D5;
  - **0012: this item's contract** (streams, devices, validation, temporary memory, defaults).
- `docs/knowledge/rasteriser-cpu.md`, all of it. Especially:
  - "Notes for the CUDA backend";
  - "Measured in research R3": a minimal K3 on this GPU took about 5.4 ms on the adult atlas,
    bit-identical to the CPU; the row kernel used 70 registers and no local memory; the header
    compiles as device code without `--expt-relaxed-constexpr`;
  - the departures from ADR 0009, e.g. why `row_span` takes an extent, not a `GridShape`.
- `docs/knowledge/build.md` (toolchain gotchas).
- `docs/research/R3-dimension-generic-rasteriser.md` §5.1 (the GPU prototype's method).
- `docs/research/R4-nvdiffrast-lessons.md`: the Recommendation and §6. **Copy no nvdiffrast
  code** (licence, ADR 0010 D5); cite Laine & Karras 2011 and Laine et al. 2020 next to any idea
  taken from them.

## Code to reuse
- `csrc/include/tetvox/raster.hpp`:
  - `in_snap_range`, `snap`, `setup_simplex`, `plane_values`, `owns`, `barycentric`,
    `row_span`;
  - `detail::load_record` / `detail::store_record`.
  Device code must call these, never reimplement them.
- `csrc/include/tetvox/types.hpp`: views, `GridShape<D>`, `SimplexStatus`, the bit-budget
  constants, `TETVOX_HD`, `TETVOX_FORCEINLINE`.
- `csrc/src/cpu.cpp`:
  - the op structure, the validation order and its messages: `check_shape`, the index pre-pass in
    `setup_simplices`, `valid_simplex_id`;
  - the grid indexing helpers (`num_rows`, `row_indices`, `voxel_index`).
  Share host helpers between the two backends instead of copying them, where that is cleaner.
- `csrc/bindings/module.cpp`: `with_dim`, `require`, the array aliases. Add `nb::device::cuda`
  overloads beside the CPU ones.
- `src/tetvox/raster.py`: `_empty`, `_arrays`, the wrappers.
- `tests/conftest.py` (`kuhn_cube`, `kuhn_grid`, `distinct_atlas`, `adult_atlas`),
  `tests/exact_reference.py`, `tests/test_raster.py` (the CPU tests to mirror or parametrise).
- `examples/cpp/main.cpp` (phase 3).

## Phase 1 — correct GPU ops with launcher (a)
Build:
- `csrc/include/tetvox/cuda.hpp`: the declarations, as ADR 0012 says (`<cuda_runtime_api.h>`;
  `#error` in a CPU-only build).
- `csrc/src/cuda.cu`, added to `tetvox_core` when `TETVOX_CUDA_ENABLED`. It contains:
  - `setup_simplices`: a validation pre-pass over the simplex indices (device reduction +
    readback, throws before writing), then one thread per simplex: `in_snap_range` on the unsnapped
    positions, `snap`, `setup_simplex`, `store_record`. Also check `snap_bits` and the counts on
    the host, as the CPU does.
  - `count_skipped`: a device reduction and a readback.
  - K3 launcher **(a)**: clear the outputs (`simplex_id` = −1, π = 0); count the box rows per
    simplex; exclusive-scan the counts (cub is allowed); read back the total; then one thread per
    row: binary search for its simplex, `row_span`, then write `simplex_id` and/or π for each owned
    voxel. `locate`, `barycentrics` (π from a given `simplex_id`, after its validation pre-pass)
    and `rasterize` are built on it. Temporary buffers use `cudaMallocAsync` on the stream.
  - `count_claims`: zero the buffer, then `owns` at every clipped-box voxel of every ok simplex,
    with `atomicAdd`. It is independent of `row_span`, as on the CPU.
  - Launch error checking as ADR 0012 says. Empty meshes and grids launch nothing.
  - Threads per block and similar values are named `constexpr` constants with a comment (CLAUDE.md:
    no bare tunable literals).
- Bindings: CUDA overloads for every op with a `stream` argument (a `uintptr_t` handle). Check
  that every array is on one device (`ValueError`); a guard makes that device current and restores
  the previous one. Regenerate `src/tetvox/_core.pyi`.
- Python (`raster.py`):
  - the `stream: int | None = None` keyword on every op, resolved as ADR 0012 says (torch current
    stream, else 0; ignored for CPU arrays);
  - `_empty` allocates torch tensors (CPU and CUDA, on the input's device, with a numpy-to-torch
    dtype map) besides numpy;
  - torch is an optional import: tetvox must still import and work without torch;
  - the types stay `mypy --strict` clean.
- Tests (a new `tests/test_raster_cuda.py`, or the CPU tests parametrised over the backend). Skip
  without torch or a CUDA device:
  - every op's outputs bit-identical to the CPU (`np.array_equal` on every record field,
    `simplex_id`, π and claims) for D = 1, 2, 3 and both dtypes, on the small meshes, the Kuhn
    grids on voxel centres, the jittered Kuhn grids, and the bit-budget and snap-range boundaries;
  - exhaustive exactly-once on the GPU for the five distinct atlas meshes;
  - the same `ValueError`s as the CPU tests (snap bits, simplex indices, invalid `simplex_id`,
    shapes);
  - correct results when called inside `with torch.cuda.stream(s):` and with an explicit
    `stream=`;
  - arrays on different devices give `ValueError` (only testable with two GPUs: skip
    otherwise; with one GPU, CPU/GPU mixtures must give `TypeError`);
  - `requires_grad=True` tensors fail in the DLPack export (ROADMAP deferred item 3: confirm it
    and report the actual error);
  - `out=` reuse with torch CUDA tensors allocates nothing new.
- Docs:
  - `docs/knowledge/rasteriser-cuda.md`: facts, registers and local memory per kernel
    (`-Xptxas -v` or `cuobjdump`), first timings on the adult atlas measured with CUDA events;
  - `docs/architecture.md`; the ROADMAP status.

Acceptance:
- `scripts/check.sh` passes in both build configurations;
- every new test passes;
- no kernel uses local memory unexpectedly (report the numbers).

## Phase 2 — launcher candidates and benchmark (ADR 0010 D1, D2, D4)
Build launchers (b) and (c) **beside** (a), selected internally (e.g. a template parameter in
`tetvox::cuda::detail`), so that all three can be timed in one binary:
- **(b)** persistent blocks that take chunks of rows through a device-side counter (one
  `atomicAdd` per chunk). The block count comes from `cudaOccupancyMaxActiveBlocksPerMultiprocessor`
  × the number of SMs.
- **(c)** persistent blocks that take batches of simplices, with the row counts scanned in shared
  memory: no global scan, no readback, no binary search over T.
- Chunk/batch size and threads per block are named `constexpr` template parameters.

`benchmarks/k3_launchers.cu` (built by CMake with CUDA; it may link the CPU backend for reference)
has two modes:
- **check** (fast; `scripts/check.sh` runs it): every candidate × two chunk sizes against the CPU
  `rasterize`, bit for bit, on Kuhn grids on voxel centres and jittered Kuhn grids, D = 1, 2, 3,
  both dtypes.
- **time** (run by hand): CUDA events, warm-up, at least 50 repetitions; report min, median and
  p95 of `locate` and `rasterize` per candidate. Cases:
  - the adult atlas on its template grid (181×217×181);
  - the adult atlas scaled to 256³;
  - 2D jittered Kuhn meshes on 4096² with small (≈4 px) and large (≈64 px) triangles;
  - a 100-step deformation loop on the mcrib run (`data/samseg_runs/`, positions moved linearly
    from start to final as in `examples/python/deformation_loop.py`), timing setup + rasterize
    per step. This shows what (a)'s readback costs inside a loop.
  - Data files the benchmark needs are read from `atlases/` and `data/`; cases whose data is
    missing are skipped with a message.
- **D2:** a variant of `row_span` with the division-free empty-row reject (R4 §6, item 4). Time
  it on the CPU (`rasterize`, `locate`; rotate the variants' order, as in rasteriser-cpu.md) and
  on the GPU. It must not change any result.
- Tune the chunk size and the threads per block of the leading candidate over a small grid of
  values.

Output:
- a timing table and the method in `docs/knowledge/rasteriser-cuda.md`;
- a **draft** `docs/decisions/0013-k3-launcher.md` (status "proposed") recommending the
  launcher, its constants and the D2 verdict, with the numbers.

The owner decides. Acceptance: `scripts/check.sh` passes, including the benchmark's check mode.

## Phase 3 — consolidate (handoff, 2026-12-14)
This section is self-contained, for a new session that has none of the earlier conversation. Read
"Read first" above, then ADR 0012 (with its amendments), ADR 0013 (accepted),
`docs/knowledge/rasteriser-cuda.md` in full (especially "K3 launchers" and "Owner decisions on
phase 2") and ROADMAP "In progress".

### State at handoff
- Branch `cuda-backend`, pushed to origin; `main` is at `9b6878d`. Commits on the branch:
  - `f4cd426`: phase 1 as built;
  - `f39035e`: the phase 1 fix round;
  - `e074ced`: phase 2 as built, with every launcher candidate;
  - then the commit that accepts ADR 0013 and writes this handoff.
- `scripts/check.sh` passes at `e074ced`: 232 tests passed and 2 skipped (they need two GPUs; the
  dev laptop has one), and the benchmark's check mode passes (14 candidates × 24 cases, bit for
  bit against the CPU).
- The public ops still run launcher (a) (`ScanLauncher<threads_per_block>`, 256 threads) with
  `row_span`. Launchers (b) and (c) and the reject-first solver exist only for the benchmark.
- Dev machine: one RTX PRO 1000 Blackwell laptop GPU (`sm_120`), conda env `tetvox-dev` with CUDA
  torch 2.12, system nvcc 13.5 (`CUDACXX`). Local data is present: `atlases/` and
  `data/samseg_runs/mcrib_sub-001_ses-1mo/`.

### 1. Apply the owner's decisions (ADR 0013, accepted as recommended)
1. **Launcher (c)** for `locate` and `rasterize`: `SimplexBatchLauncher<128, 64>` with
   `min_batches_per_block = 16`.
   - Remove launchers (a) and (b) and everything only they use (`ScanLauncher`,
     `RowChunkLauncher`, `row_chunks_kernel`, the global row scan and its cub include if nothing
     else needs them). `simplex_of_row` stays, because (c) uses it.
   - The losers remain in `e074ced`, which ADR 0013 cites.
2. **D2 rejected:** remove `detail::row_span_reject_first` (public header `raster.hpp`),
   `detail::solve_row` and the `RejectFirst` parameters (`cpu_raster.hpp`, `k3_launchers.cuh`),
   plus whatever of `benchmarks/cpu_row_solvers.*` only served D2.
   - The CPU ops must come back to their phase 1 machine code, or show no timing change against
     `f39035e`. Compare with `objdump`, as phase 1 did.
3. **128 threads per block** for every one-thread-per-index kernel: `setup_simplices`,
   `count_skipped`, the validation pre-passes, `barycentrics`, `count_claims`.
4. **Keep the one-launch `std::runtime_error`** in `for_each`. At 128 threads it is unreachable
   below about 2.7·10¹¹ items. Say so in the comment.
5. **Keep** `TETVOX_BUILD_BENCHMARKS` (default OFF, CUDA only) and zlib in `environment.yml`.
6. **Leave the default memory pool alone:** document that an op allocating a temporary costs
   about 0.115 ms of host time after a synchronisation, in `cuda.hpp`'s header comment and in the
   README's C++ section.
7. **`locate` and `rasterize` no longer wait for the stream.** Update:
   - the header comment of `tetvox/cuda.hpp`;
   - the "Which calls wait" table in `rasteriser-cuda.md`;
   - `architecture.md`;
   - the `raster.py` module docstring, if it says otherwise.

   `setup_simplices` and `barycentrics` still wait for their validation pre-pass, and
   `count_skipped` for its result (ADR 0012).
8. **ADR amendment notes**, dated, with a pointer to ADR 0013:
   - ADR 0006 ("no atomics, no sorting, no persistent state"): ownership now uses one atomic per
     batch on a work counter and persistent blocks; there are still no atomics on the outputs and
     no sorting.
   - ADR 0009: which ops synchronise, and the only K3 temporary is now the 8-byte counter.
   - ADR 0012: the sentence that left `locate`/`rasterize` synchronisation to the launcher.
   - ADR 0010: D1, D2 and D4 are resolved by ADR 0013.
9. **Benchmark after consolidation.**
   - Check mode: the launcher configuration the library ships (use the same alias as `cuda.cu`,
     so the two cannot drift), plus (c) with a second batch size (ADR 0010 D4) and the small-mesh
     rule's cases.
   - Time mode: the winner on the same cases as phase 2, so later changes can be compared with
     the table in `rasteriser-cuda.md`. Drop the tuning grid, or keep it with named constants
     (finding 6 below).

### 2. Fix the phase 2 review findings (`/code-review high`, 2026-12-14)
1. **(important)** `resident_blocks` can return 0 when one block of the chosen size does not fit
   on a multiprocessor. (c)'s launch then divides by zero (SIGFPE), and (b) launches 0 blocks.
   Throw `std::runtime_error` when it is 0.
2. `benchmarks/npz.hpp` reads the zip directory and local headers without bounds checks and does
   not detect zip64, although its comment promises a `std::runtime_error`. Check every offset and
   size against the buffer, and reject `0xFFFFFFFF` sizes and offsets (zip64) with `fail()`.
3. The time mode of `k3_launchers` ignores an unknown section name and exits 0. Reject it and
   print the usage.
4. The comment in `cuda_common.cuh` says `threads_per_block` is not used by the K3 kernels, but
   `cuda.cu` ships `ScanLauncher<threads_per_block>`. After item 1.1 the comment must match the
   code, and the check mode must cover the shipped configuration (item 1.9).
5. Whether the check mode reaches the regimes it means to test (batch equal to `BatchSimplices`,
   batch larger than the block, batch of 1) depends on the GPU's resident block count. Size the
   meshes from the queried count, or assert that each intended regime is reached.
6. Bare tuning literals in the benchmark: `add_tuning_candidates<64|128|256|512>` and
   `add_small_mesh_candidate<1…32>`. Use named constexpr arrays with an origin comment (CLAUDE.md),
   or remove them with the tuning grid.
7. `benchmarks/CMakeLists.txt` compiles `TETVOX_REPOSITORY="${PROJECT_SOURCE_DIR}"` unescaped, so
   a path with a quote or a backslash breaks. Use a header generated by `configure_file`.

### 3. New test: the deformed mesh of a real samseg run (owner, 2026-12-14)
Until now, the exhaustive 3D tests use only the five undeformed atlas templates.
- **Data:** `data/samseg_runs/mcrib_sub-001_ses-1mo/mesh_start.npz` and `mesh_final.npz`, loaded
  with `tetvox.load_atlas_npz`, as in `examples/python/deformation_loop.py`.
  - N = 33,882, T = 210,872, the same tets in both meshes.
  - Template voxel coordinates, with bounding box `[0,140]×[0,168]×[0,143]` before and after.
  - Vertex displacement up to 8.53 voxels (`docs/knowledge/samseg-runs.md`).
  - Add a fixture that skips when the run is absent, like `local_atlas` in `tests/conftest.py`.
- **For both meshes, on the CPU and on the GPU** (default `snap_bits`), on the template grid
  (`atlas_grid_shape` in `tests/test_raster.py`, or `_common.template_shape` in the examples):
  - no skipped simplex (none at k = 14 was measured; `snapping-and-interpolation-error.md`);
  - claims ≤ 1 everywhere, and `simplex_id >= 0` exactly where claims == 1;
  - if the boundary vertices stay on the box faces (verify it), exactly-once on the half-open
    box and none on the far layers, as in `test_atlas_owned_exactly_once`. If they do not, say why
    and test what does hold;
  - every GPU output equal to the CPU's, bit for bit;
  - barycentrics valid (`assert_barycentrics_valid`) and equal to `tests/exact_reference.py` on
    a random sample of owned voxels (fixed seed).

### 4. C++ example, README and docs
- `examples/cpp/main.cpp`: in CUDA builds, also run the CUDA ops on the 1D, 2D and 3D Kuhn cubes,
  with device buffers and a stream, and compare every output bit for bit with the CPU (ADR 0004).
  The CPU-only configuration must keep building and running (`check.sh` runs both).
- README:
  - "From C++/CUDA": the `tetvox::cuda::*` ops, the trailing stream, the current-device rule,
    which ops wait, and the memory pool note;
  - the Python side: `stream=`, the torch allocation, the `requires_grad` `TypeError`, CPU/GPU
    dispatch by the arrays' device.

  Keep it short.
- `docs/knowledge/rasteriser-cuda.md`:
  - the final state: one launcher, constants, the kernel table from `scripts/kernel_stats.py`
    (no local memory; report the registers of the (c) kernel);
  - final timings of the public ops on the adult atlas through the Python API, float32 and
    float64, measured as in phase 1: `setup_simplices`, `locate`, `rasterize`, `barycentrics`,
    `count_claims`, setup + `rasterize`, and the host return time;
  - remove the phase-2-only notes that no longer hold.
- `docs/architecture.md`, `docs/knowledge/build.md` (any new toolchain facts), and the ROADMAP
  "In progress" entry.

### Acceptance and gate
- `scripts/check.sh` passes in both build configurations: every test, including the new
  deformed-mesh tests (they run here, since `data/` is present), the benchmark's check mode and
  the C++ example on CPU and GPU.
- No kernel uses local memory.
- **If you run as the `implementer` agent:** do not commit, push or merge. End with the report of
  your agent instructions, including any unsettled decision (stop and ask) and the internal
  details the owner may veto.
- **The launching session** then:
  - reviews the work, runs `/check` and `/code-review high`, and has the findings fixed;
  - commits on `cuda-backend` and pushes;
  - **asks the owner before fast-forwarding `cuda-backend` into `main`** (owner, 2026-12-14).
- After the owner approves the merge:
  - push `main`;
  - delete the branch locally and on origin, as was done for earlier branches;
  - move the CUDA item to "Done" in the ROADMAP.

## Out of scope
- Ops 7–12 (interpolation, gradients, accumulation).
- The deformation prior.
- The torch autograd wrapper.
- CI and wheels.
- A cupy allocation path.
