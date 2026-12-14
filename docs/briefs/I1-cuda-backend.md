# Brief I1 — First CUDA backend for the rasterisation ops 1–6

Implementation brief for the `implementer` agent. Branch: **`cuda-backend`** (created from `main`
by the launching session). Work one phase at a time; each phase ends at a review gate where the
launching session reviews, runs `/check` and `/code-review`, reports to the owner and commits.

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

## Phase 3 — consolidate (after the owner picks the launcher)
- Keep only the chosen launcher; the losers stay in the phase-2 commit, which ADR 0013 cites. The
  benchmark keeps its check mode with two chunk sizes (ADR 0010 D4) and its time mode for the
  winner.
- Apply the D2 verdict.
- `examples/cpp/main.cpp`: in CUDA builds, run the CUDA ops on the 1D, 2D and 3D Kuhn cubes and
  compare them bit for bit with the CPU (ADR 0004).
- README ("From C++/CUDA": the stream parameter); `docs/architecture.md`; ROADMAP. Add amendment
  notes to ADRs 0006 and 0009 if the chosen launcher changes what they say (atomics,
  synchronisation).

Acceptance: `scripts/check.sh` passes in both build configurations; every test of phases 1–2 passes.

## Out of scope
- Ops 7–12 (interpolation, gradients, accumulation).
- The deformation prior.
- The torch autograd wrapper.
- CI and wheels.
- A cupy allocation path.
