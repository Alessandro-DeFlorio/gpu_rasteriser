# Roadmap

Every agent session reads this file first and updates it last. Status: `todo` / `doing` / `done` /
`blocked(<why>)`.

## Done
- 2026-11-23 Repo bootstrap: build chain (scikit-build-core + CMake + CUDA + nanobind), conda dev
  env, check script, docs skeleton, ADRs 0001–0003, researcher agent and skills.
- 2026-11-23 Atlas loader (`TetMesh`, `load_atlas_npz`) and `scripts/inspect_atlas.py`; findings in
  `docs/knowledge/atlas-format.md`.
- 2026-11-23 Owner review of R2 and the open questions of R1/R2: decisions in ADR 0005, R2 addendum
  (run-time costs, prior split, curvature policies, float64, channel layout). ADR 0004: C++ is a
  first-class interface and Python is optional.
- 2026-11-23 One real samseg run copied to `data/samseg_runs/` (start and final mesh, timings);
  facts in `docs/knowledge/samseg-runs.md`.
- 2026-11-23 Owner approved R1's core proposal: ADR 0006 (exact SoS tie-break, k = 14 snapping with
  int64 tests, K3 row kernel first). Python `out=` convenience confirmed (ADR 0005).
- 2026-11-23 Build restructure for ADR 0004: `TETVOX_BUILD_PYTHON` option, exported
  `tetvox::tetvox` package (component `cpp`, kept out of the wheel), `examples/cpp/` consumer built
  and run by `scripts/check.sh`, static cudart only on `_core`, version set only in `project()`.
  The `native` CUDA-arch default now works in plain CMake builds too (`build.md`).
- 2026-11-23 `TetMesh` split (ADR 0005). `TetMesh` (positions, tetrahedra, `values`) is the
  generic mesh. `SamsegAtlas` (`samseg.py`) holds a `TetMesh` (composition) plus affine,
  `can_move`, names, colours, labels and stiffness. Owner decisions: generic name `values` (not
  `alphas`), `values` required (`(N, 0)` when there is no data), dtypes f32/i32/f32, no checks in
  the Python constructor, prior-normaliser keys ignored entirely. CLAUDE.md gained the
  "Decisions and assumptions" rule.
- 2026-11-23 Review of the earlier CPU rasteriser `meshing_cxx` (owner and supervisor), measured on
  the adult atlas: watertight up to ×4 scale, silent int64 overflow at ×5, several departures from
  ADR 0005/0006 (`docs/knowledge/meshing-cxx-reference.md`). Owner decisions in ADR 0007: public
  CPU backend with the same contract as CUDA, sharing ADR 0006's header; snapping rounds to nearest
  with ties to even; axes named 0, 1, 2 with axis 0 first in the tie-break; `TETVOX_ENABLE_CUDA`;
  OpenMP; `TETVOX_REAL` precision switch; output contract (`tet_id`, π, counts, optional
  `visits`); invalid-input policy.
- 2026-11-23 Owner answers to ADR 0007's open sub-decisions and to new ones (ADR 0008): the
  interface is dtype-generic (float32 and float64 at run time, replacing `TETVOX_REAL`);
  `device_count()` returns 0 in CPU-only builds plus `tetvox::cuda_enabled`; window test
  `span ≤ 2^(k+L)` per tet with no grid limit and grid-independent classification; k run-time unless
  compile time is measurably faster; R1 §2.5 barycentrics; multi-claimed voxels unspecified;
  validation rules; packaging; check.sh builds the CPU-only configuration; test tolerances. Open:
  the public shape of `rasterize` (point B).
- 2026-11-23 Owner approved the op inventory and the rasterisation API (ADR 0009, settles ADR 0008
  point B). Per-element `__host__ __device__` procedures (`snap`, `setup_tet`, `plane_values`,
  `owns`, `barycentric`, `row_span`) and one-thing array ops: `setup_tets` (exposed per-tet record,
  unclipped origin, per-tet `status`, the only op taking `snap_bits`), `count_skipped`, `locate`,
  `barycentrics`, `rasterize` (= both, bit for bit), `count_claims` (diagnostic, replaces
  `visits`), then `interpolate`, `interpolate_vjp_values`, `interpolate_vjp_bary`, `tet_moments`,
  `vertex_grad`, `accumulate<Cost>`. C++ view structs + `Real`-constrained templates instantiated
  for float/double; CUDA twin adds only a stream. Python mirrors the C++ names, takes arrays,
  `out=` all or nothing. `load_atlas_npz(dtype=float32)`, generic `TetMesh[F]`.

- 2026-11-24 ADRs 0007–0009 merged into `main` (fast-forward, local). Owner: build the next items
  as a prototype; the questions found while reviewing them are discussed once it exists (Open
  questions, "deferred to the prototype").
- 2026-11-24 Build options (ADR 0007/0008): `TETVOX_ENABLE_CUDA`, generated `tetvox/config.hpp`,
  `tetvox.cuda_enabled`, `device_count()` = 0 in CPU-only builds, `tetvoxConfig.cmake` exporting
  `tetvox_CUDA_ENABLED` and requiring CUDA only when built with it, `examples/cpp` working in both,
  `check.sh` building both. Dtype-generic `TetMesh[F]`, `SamsegAtlas[F]`,
  `load_atlas_npz(dtype=float32)` (ADR 0009). Details in `build.md`.

- 2026-11-24 Shared header + CPU backend (ADR 0006–0009), prototype: `types.hpp`, `raster.hpp`
  (`snap`, `setup_tet`, `plane_values`, `owns`, `barycentric`, `row_span`, `__host__ __device__`),
  `cpu.hpp`/`cpu.cpp` (ops 1–6, float and double, OpenMP), nanobind overloads, Python wrappers
  (`tetvox.setup_tets` … `count_claims`, `TetSetup`, `TetStatus`, `SkippedTets`). Every test of the
  item passes, including exhaustive exactly-once on the five distinct atlas meshes; the k
  benchmark shows no difference in the parallel op (run-time k kept, owner to confirm). The C++
  example rasterises a Kuhn cube in both build configurations. Facts and timings in
  `rasteriser-cpu.md`. Not done: allocation of outputs for torch inputs (torch is not in
  `tetvox-dev`; numpy only, other frameworks pass `out=`).

- 2026-11-24 Research R3 (dimension-generic rasteriser: generic code is bit-identical to the 3D
  header and as fast on CPU and GPU; 4D needs `__int128` per sample) and R4 (nvdiffrast: no code can
  be copied under its licence; ranked ideas for the CUDA backend). Owner decisions on both decision
  lists in ADR 0010: 1D, 2D and 3D public with one interface, capped at 3; neutral `simplex` names
  with no aliases; `template <Real T, std::size_t D>`; fixed int64/`__int128` (no CMake option);
  proven bit budget; rows along the last axis; the K3 launcher stays open until the CUDA item
  benchmarks the candidates.
- 2026-11-24 Dimension-generic header and CPU backend (ADR 0010), branch `dim-generic`: every
  procedure and op written once for D ∈ {1, 2, 3}, renamed (`setup_simplices`, `SimplexSetup`,
  `simplex_id`, `SimplexMesh`, …), rows along the last axis, `row_span` and the face-normal helpers
  force-inlined. 3D outputs on the adult atlas are bit-identical to the previous code (both dtypes);
  host and device agree for D = 1, 2, 3 (scratch nvcc check). `rasterize` about 9 % faster, setup
  within noise, `count_claims` 2–3 % slower (`rasteriser-cpu.md`). Tests parametrised over D,
  including exhaustive exactly-once on jittered 1D/2D/3D Kuhn grids and the bit-budget boundaries
  per D; the C++ example rasterises a Kuhn cube in 1D, 2D and 3D in both build configurations.
- 2026-12-12 `dim-generic` (build options, CPU backend, R3/R4, ADR 0010, dimension-generic code)
  merged into `main` (fast-forward) and pushed.
- 2026-12-12 Python examples (ADR 0011), branch `examples-python`: `examples/python/` with
  `quickstart_2d`, `watertightness`, `samseg_atlas` and `deformation_loop` as `# %%` cell scripts
  with matplotlib figures, run headless by `check.sh`; helpers in `_common.py`; matplotlib and
  ipykernel in `environment.yml` and the `dev` extra; `scratch/` gitignored. The deformation loop
  on the mcrib run is watertight at every one of 100 steps; timings in `rasteriser-cpu.md`.
- 2026-12-14 `examples-python` merged into `main` (fast-forward) and pushed; branch deleted. Owner
  confirmed k (`snap_bits`) as a run-time parameter (ADR 0008). CLAUDE.md and the researcher agent
  describe tetvox as 1D–3D (ADR 0010).
- 2026-12-14 CUDA torch in `tetvox-dev` (conda-forge `pytorch` 2.12, cuda129 build, sm_120; pin and
  `CUDACXX` explained in `build.md`). The torch allocation path is built with the CUDA backend
  (ADR 0012).
- 2026-12-14 Snapping and interpolation error documented: derivation, bound
  `‖∇g‖₁·2^-(k+1)`, measurements on the quickstart mesh and the samseg meshes, choice of k
  (`docs/knowledge/snapping-and-interpolation-error.md`); README "Accuracy";
  `examples/python/snapping_error.py`.
- 2026-12-14 ADR 0012 (CUDA backend contract: Python stream, device, GPU validation with a sync
  pre-pass, `cudaMallocAsync`). `implementer` agent (Fable, xhigh) and brief
  `docs/briefs/I1-cuda-backend.md` for the CUDA item.

## In progress
- doing — First CUDA backend for ops 1–6 (ADR 0009, 0010, 0012), for D = 1, 2, 3, stream as the
  last parameter, bit-identical to the CPU backend. Brief `docs/briefs/I1-cuda-backend.md`
  (implementer agent, three phases with owner review gates, branch `cuda-backend`).
  - Phase 1, correct GPU ops with launcher (a): **reviewed and committed (f4cd426, 2026-12-14);
    fix round done.** `tetvox/cuda.hpp`, `csrc/src/cuda.cu`, shared helpers in
    `csrc/src/common.hpp`, CUDA bindings with a stream and a device guard, `stream=` and torch
    allocation in the Python wrappers, `tests/test_raster_cuda.py` (105 tests: 103 pass, the two
    that need two GPUs are skipped), `scripts/kernel_stats.py`. Outputs equal the CPU's bit for
    bit for D = 1, 2, 3 and both dtypes, including the five distinct atlas meshes, which are owned
    exactly once on the GPU. No kernel uses local memory. Adult atlas, float32, medians:
    `setup_simplices` 0.65 ms, `rasterize` 5.98 ms, both 6.22 ms (CPU in the same run: 5.1 and
    24.6 ms). Facts, the kernel table and the timings are in `docs/knowledge/rasteriser-cuda.md`.
    Fix round (owner answers and review findings): tensors that require grad raise `TypeError`
    (ADR 0012, amendment 1); the binding switches device only when needed and restores the
    previous one only if it has a context (amendment 2); outputs allocated for an explicit
    `stream` are recorded on it with torch; a negative simplex count is an empty mesh, as on the
    CPU; the stream test keeps its stream busy with `torch.cuda._sleep` instead of relying on a
    slow kernel. Not testable on the dev laptop (one GPU): the `ValueError` for arrays on
    different CUDA devices, and the device switch and restore (their two tests are written and
    skipped, never run).
  - Phase 2, launcher candidates and benchmark: **built and measured (2026-12-14); awaiting the
    owner's review and decisions (draft ADR 0013, status proposed).** Launchers (b) (persistent
    blocks taking chunks of rows) and (c) (persistent blocks taking batches of simplices, with a
    block-local scan) beside (a) in `csrc/src/k3_launchers.cuh`, chosen by a template parameter;
    the reject-first row solver `detail::row_span_reject_first` (D2) beside `row_span`;
    `benchmarks/k3_launchers.cu` (CMake option `TETVOX_BUILD_BENCHMARKS`, needs zlib) with a
    check mode that `check.sh` runs (14 candidates on 4 meshes, D = 1, 2, 3, both dtypes, each
    equal to the CPU `rasterize` bit for bit) and a time mode. **The public ops still run
    launcher (a) with `row_span` and 256 threads per block.**
    Results (dev laptop GPU, float32, medians in ms, `locate` / `rasterize`, (a), (b), (c)):
    adult atlas 4.05 / 5.23, 4.07 / 5.02, 3.75 / 4.56 (float64: 3.98 / 7.79, 3.97 / 6.99, 3.62 /
    6.99); stretched to 256³ 6.62 / 9.35, 6.69 / 8.84, 5.99 / 7.98; 2.1 M 4-voxel triangles 3.75
    / 4.77, 3.59 / 4.57, 3.01 / 4.15; 8,192 64-voxel triangles: tie; mcrib loop step 2.81, 2.75,
    2.61. On meshes of a few large simplices (a) is the fastest: (c) is 21–23 % slower with 48
    tetrahedra on 256³, 2.4–2.5× with 6, 1.8× with 8 triangles on 4096² and 5.6–6.1× with 2;
    (b), with its fixed chunk, 2.4 to 3.3× on the 2 and 8 triangles. (b) and (c) return to the
    caller without waiting ((a): 0.45–0.93 ms). Reject first: CPU `locate` 6–8 % slower on small
    triangles and 3–5 % faster on the atlas; GPU `rasterize` 4–8 % slower on the atlas. Tables,
    method and limits in `rasteriser-cuda.md` ("K3 launchers").
    Recommended in the draft: launcher (c) with 128 threads and batches of 64 simplices (the
    main target is meshes of 10⁵ to 10⁶ simplices), with the option of launcher (a) below some
    number of simplices if coarse meshes matter; keep `row_span`; 128 threads per block for the
    other kernels.
    **Owner decisions pending:** the launcher; its constants (threads, batch, the small-mesh
    rule and its constant 16); D2; threads per block of the one-thread-per-index kernels; work
    larger than one launch; the benchmark's build option and zlib dependency; whether tetvox
    touches the default memory pool's release threshold (`cudaMallocAsync` costs 0.115 ms of
    host time after each synchronisation).
  - Phase 3, todo (after the owner decides on draft ADR 0013): keep the chosen launcher and
    remove the others, apply the D2 verdict and the constants, extend `examples/cpp/` to run the
    CUDA ops on the Kuhn cubes (ADR 0004), README, amendment notes to ADRs 0006, 0009 and 0012.
    Work larger than one launch (more than 2³¹ − 1 blocks) throws `std::runtime_error` today;
    it can only happen with launcher (a)'s row count or with buffers above 1 TB.

## Next
- todo — `interpolate`, `interpolate_vjp_values`, `interpolate_vjp_bary`, `simplex_moments`,
  `vertex_grad` (ADR 0009 ops 7–11, generic in D per ADR 0010); `accumulate<Cost>` on `setup` +
  shape with the curvature policy parameter (only `None` implemented, R2 addendum A4); optional
  torch autograd wrapper (forward `setup_simplices` + `rasterize`, backward `simplex_moments` +
  `vertex_grad`). Scatters combine atomics per (warp, simplex) first, then per block is measured
  (ADR 0010 D3); zero-gradient early exit (R4).
- todo — Deformation prior as a separate per-tet op (3D only until analysed, ADR 0010), including
  the fold check (R2 addendum A2). Decide whether it reads the snapped geometry of `SimplexSetup`
  (ADR 0009).
- todo — CI (lint, mypy, compile-only CUDA build in a CUDA container); prebuilt wheels
  (cibuildwheel) before first release.
- todo — Decide on a rendered example gallery (sphinx-gallery over `examples/python/`, ADR 0011)
  before the first release. Once ops 7–11 exist: replace `_common.interpolate` with
  `tetvox.interpolate` and add a gradient example.

## Experiments (benchmarks that settle open choices)
- Channel layout `(X, Y, Z, K)` vs `(K, X, Y, Z)` for K ∈ {8, 16, 44} (R2 addendum A6).
- Raster buffer: 3 stored barycentrics (current choice) vs 4 vs `tet_id` only and recompute
  (`locate` + `barycentrics`, ADR 0009).
- float32 vs two-level vs float64 per-tet moments: error against a float64 CPU reference, and time
  (R2 addendum A5).
- Tet-parallel vs voxel-parallel accumulation.
- (R1) Snapping precision k ∈ {8…16}: ownership and cost on the start and final meshes of
  `data/samseg_runs/`, on positions interpolated between them, and with random jitter.
- (R1) K3 vs K4: deferred. It needs a real per-evaluation trajectory, which we get for free once
  tetvox runs inside the owner's rebuilt pipeline. The owner's current POC is being rebuilt and is
  not to be modified. Existing data suggest K3 is enough (`samseg-runs.md`).
- (R1) int64 division speed on GPUs other than the dev laptop.

## Open questions
- `SimplexMesh.values` is required, so a mesh without data uses shape `(N, 0)`. Make it optional if
  that proves awkward (a small, local change).
- How far to take curvature after `None` (`GaussNewton` is the cheapest next step, R2 addendum A4).
- R3's tight bit budget (`2k + 3L ≤ 61` in 3D) needs a full proof before use; the proven bound is
  kept (ADR 0010).
- API ergonomics found while writing the examples (ADR 0011); owner to decide whether any becomes
  API:
  1. Every user computes the grid shape covering a mesh by hand (`_common.template_shape`:
     `floor(max) + 1` per axis).
  2. `rasterize` returns π₁..π_D only; users rebuild π₀ = 1 − Σ for display or interpolation.
  3. No `interpolate` yet (op 7, planned); the examples carry a numpy stand-in.
  (Item 4, the snapping error in the user documentation, is done: 2026-12-14.)
- Deferred to the prototype (owner, 2026-11-24). Each is built provisionally as noted and must be
  confirmed or changed:
  1. `TETVOX_ENABLE_CUDA=ON` without a CUDA compiler: provisionally CMake's own configure error
     (recommended; a silent CPU-only fallback is the alternative).
  2. `barycentrics` and the caller's `simplex_id`: is a value outside `[−1, T)`, one naming a
     skipped simplex, or one whose box does not contain the voxel checked (pre-pass,
     `invalid_argument`; recommended, and built that way) or a documented precondition? The box
     condition was added while building: without it a wrong id can overflow int64 in
     `plane_values`.
  3. Settled 2026-12-14 (ADR 0012, amendment 1): torch tensors with `requires_grad=True` passed
     to plain ops raise `TypeError` in the Python wrappers ("... requires grad; pass
     tensor.detach()"), for inputs, setup fields and `out=`, on both backends. The DLPack export
     alone does not stop them: nanobind 3.1.0 falls back to `torch.utils.dlpack.to_dlpack`
     (`rasteriser-cuda.md`).
  4. Settled 2026-11-24: `f_j ∈ [0, 1]` (ADR 0008 is right; ADR 0009's table corrected). Exact in
     float32 for `snap_bits ≤ 24` (`rasteriser-cpu.md`).
