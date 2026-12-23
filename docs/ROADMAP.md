# Roadmap

Every agent session reads this file first and updates it last. Status: `todo` / `doing` / `done` /
`blocked(<why>)`.

## Resume here (2026-12-23)

Phases 2, 3 and 5 (`differentiable-interpolation`, `cuda-samseg-cost`) are merged into `main`.
The current priority is **speed for a complete cost and position gradient**, while keeping a
general route for other objectives.
Measure from updated positions to the final gradient, including validation and setup.

- **Available now.** For fixed alphas and a moving mesh use
  [the fused call](../README.md#fit-positions-with-the-fused-samseg-cost), on the CPU since `86b7ef5`
  and on CUDA since Phase 5B. On the real seven-class snapshot it beats the CPU prototype in
  float64, and on the laptop GPU a complete evaluation takes 7.3 ms against 13.6 for the CUDA
  prototype. The win comes from avoiding channel fields and per-voxel moment atomics. Keep the
  generic ops for field reuse, Python losses and gradients of vertex values.
- **Read before changing numerics.** [ADR 0016](decisions/0016-cpu-accumulation.md)
  records the explicit evidence floor, rejection rules and C++ cost interface.
  The [measurements](knowledge/samseg-data-term-benchmark.md#native-cpu-operation)
  separate arithmetic precision from input rounding. On the real float32 input, widened
  interpolation gave 67 zero active mixtures without a floor and
  [native CUDA gave 70](knowledge/samseg-data-term-benchmark.md#cuda-forward-precision).
- **Phase 3 contract settled.** Owner settled R6 decisions D1–D5 in
  [ADR 0017](decisions/0017-cuda-interpolation.md) (D1 = C native `T` math in Ops 7/9 +
  `Temporary<double>` L2 atomics in Ops 8/10/11; D2 = A `DFMA`; D3 = B async CUDA ops
  7–11 without device index pre-passes; D4 = A host `check_disjoint` on CPU and CUDA;
  D5 = A layered test guards; D6–D8 deferred to Phase 3D / Phase 5 profiling) and set
  the delivery order to **Phase 3 (CUDA ops 7–11) → Phase 5/6 (CUDA SAMSEG cost + R5
  profiling) → Phase 4 (PyTorch autograd)**.
- **Phase 3B complete in `97b7dcc`.** CUDA `interpolate_vjp_values` and
  `interpolate_vjp_bary` (ops 8–9) follow ADR 0017 and its Phase 3B decisions. See the
  [kernels, timings and accuracy](knowledge/rasteriser-cuda.md#interpolation-gradients),
  the [checks](knowledge/build.md#phase-3b-checks) and the
  [review](knowledge/build.md#phase-3b-review), which approved it and left five
  observations for the owner.
- **Ops 7–9 tuned after Phase 3B (`82ec7c0`).** A kernel pass changed thread mappings
  only: no API, ADR or CPU change. On the 44-channel adult atlas in float32, op 7
  channels last went from 18.6 to 4.9 ms and op 9 from 21.5 to 5.1 ms, and op 8
  channels first from 90.5 to 42.6 ms, level with channels last. See the
  [mappings, thresholds and timings](knowledge/rasteriser-cuda.md#kernel-tuning-of-ops-79)
  and the [checks](knowledge/build.md#ops-79-kernel-tuning-checks). Owner confirmed all
  three tuning choices on 2026-12-21
  ([ADR 0017](decisions/0017-cuda-interpolation.md#ops-79-tuning-decisions-2026-12-21)).
- **Phase 3C complete and reviewed.** CUDA `simplex_moments` and
  `vertex_grad` (ops 10–11) follow the 2026-12-21
  [owner decisions](decisions/0017-cuda-interpolation.md#phase-3c-decisions-2026-12-21).
  See [geometry results](knowledge/rasteriser-cuda.md#geometry-gradients) and
  [independent review](knowledge/build.md#phase-3c-review). All ten multi-GPU
  tests passed on two V100s.
- **Phase 3D complete.** The [CUDA chain](knowledge/cuda-interpolation-integration.md)
  passed the disk and adult template checks. Full float32 atlas steps on the laptop
  took 96.2 ms for values with a fixed raster and 84.8 ms for positions including
  skip and claim validation. The caller's squared error accounted for about 50 ms
  in each. See the [checks](knowledge/build.md#phase-3d-checks) and
  [owner-approved float64 limits](decisions/0017-cuda-interpolation.md#phase-3d-decisions-2026-12-21).
- **Phase 5A measured (2026-12-21).** Phase 5A of the
  [CUDA SAMSEG brief](briefs/I5-cuda-samseg-cost.md) compared a reduced kernel on the full
  raster (R), a mask-aware raster (M) and three fused traversals under one complete protocol
  ([results](knowledge/samseg-data-term-benchmark.md#cuda-candidates-for-accumulate_samseg-phase-5a-measured-2026-12-21)).
  On the real snapshot a complete evaluation takes 6.7 ms with the fused traversal F3, 7.5 ms
  with R on a faster exact row solver, 8.9 ms with R and 12.0 ms with the CUDA prototype. F3
  also wins on the adult template on the laptop, a V100 and an A100, and needs 31 instead of
  143 MiB of pool. At 44 synthetic classes it is slower than R on the laptop (10–14 %), about
  equal on the A100 and faster on the V100; R on the faster solver is 15–21 % ahead of it on the
  laptop and 9 % on the A100. The mask-aware raster and naive fusion lost.
- **Phase 5A.1 measured (2026-12-21).** It answered the review of 5A
  ([results](knowledge/samseg-data-term-benchmark.md#layouts-class-counts-and-float64-phase-5a1-measured-2026-12-21)).
  F3 as measured in 5A loses with channels first at 7 and 8 classes on the snapshot, because its
  shared memory displaces the L1 cache. With 16-bit row spans (F3s_p8) it does not: 8.4 against
  9.1 ms for the raster route on the real snapshot, 7.8 against 9.2 ms with channels last. With
  channels last it also wins at every class count up to 44, except for a tie at 44 on the A100. With
  channels first and many classes the raster route is faster (1.5 to 4.7 times at 44). The two
  defects the review found are fixed, and the driver now checks the row solver on random rows.
- **Phase 5B built (2026-12-23).** That kernel is now CUDA `accumulate_samseg`, in 1D, 2D and 3D
  ([ADR 0018](decisions/0018-cuda-samseg-cost.md),
  [results](knowledge/samseg-data-term-benchmark.md#the-shipped-operation-phase-5b-measured-2026-12-23),
  [checks](knowledge/build.md#phase-5b-checks)). The same head on eight times the voxels (0.5 mm) takes
  29 ms on the laptop, against 58 for the prototype, and with the adult template and 8 classes 22 ms
  on a V100 and 16 on an A100. The candidates are removed. `49424b8` holds them. The launching session
  reviewed it in `8b5b27f` and repeated the gates and laptop timings.
- **Prototype on every GPU (2026-12-23).** With a mesh that
  [moves before every evaluation](knowledge/samseg-data-term-benchmark.md#a-moving-mesh-and-the-prototype-on-every-gpu)
  tetvox takes 0.44 to 0.54 of the time of `meshing_cu` on the laptop, 0.29 to 0.66 on a V100 and 0.23 to
  0.59 on an A100, with 7 to 44 classes at 1 and 0.5 mm. Earlier timings used fixed positions, which
  changes nothing.
- **Next step.** Continue with the rest of Phase 5/6 or Phase 4 ([Next](#next)).
- **Verify.** [Build and test notes](knowledge/build.md#cuda-interpolation-checks) work without
  private inputs. [Benchmark instructions](knowledge/samseg-data-term-benchmark.md#reproducing)
  list local dependencies and the files each run replaces.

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

- 2026-12-15 Merged the first CUDA backend for ops 1–6 (ADR 0009, 0010, 0012, 0013)
  from `cuda-backend` (fast-forward).
  All three phases and review fixes passed the checks. See the [I1 brief](briefs/I1-cuda-backend.md).
  - Phase 1 (`f4cd426` and `f39035e`) added the CUDA ops, device guard, Python stream and torch
    support, byte comparisons with the CPU and validation checks. Phase 2 (`e074ced`) compared
    the launchers and row solvers. The owner accepted ADR 0013 on 2026-12-14.
  - Phase 3 keeps only persistent simplex batches with `row_span`, 128 threads, up to 64
    simplices per batch and a target of 16 batches per resident block. Other kernels also use
    128 threads. `locate` and `rasterize` no longer wait for the stream. K3 uses one 8-byte
    counter. The default pool is unchanged. CPU disassembly matches `f39035e` exactly.
  - All seven phase 2 findings addressed. The benchmark checks the shipped alias and a
    200-simplex batch on grids sized from occupancy. Its time mode retains the phase 2 meshes.
    The C++ consumer compares all six CUDA ops bit for bit with CPU results in 1D, 2D and 3D.
  - Review of `a8829f8` reproduced stale IDs in all 262,144 elements of a reused torch output.
    Explicit writers now wait for prior uses on the allocation stream and record each output
    for its lifetime. Both validation kernels set their failure flag atomically. CUDA Python
    builds require Toolkit 12.5 or newer. [ADR 0014](decisions/0014-cuda-ownership.md)
    clarifies the one-claim limit for CUDA `locate` and `rasterize` without changing CPU semantics.
  - `scripts/check.sh` passed both C++ package configurations and 30 benchmark cases at both
    batch sizes. Python passed 248 tests with two multi-GPU skips. A separate CPU-only Python
    build passed 134 tests. Both mcrib endpoint meshes pass exhaustive ownership, exact sampled
    barycentrics and CPU/GPU parity in both dtypes. No kernel uses local memory.
  - Adult atlas through Python, float32 / float64 medians in ms, `rasterize` 5.28 / 7.08,
    setup + `rasterize` 5.48 / 8.29. Details, host times, register counts and the known cost
    for coarse meshes are in [rasteriser-cuda.md](knowledge/rasteriser-cuda.md).

- 2026-12-15 [Differentiable interpolation pilot](../examples/python/differentiable_interpolation.py).
  The float64 NumPy reference for ops 7–11 runs on the CPU raster. SAMSEG and half-squared error
  use the same backward pass for vertex positions and values. The
  [derivation](knowledge/samseg-math.md#differentiable-interpolation) connects both to R2 and
  the PDF. [Tests](../tests/test_interpolation.py) cover 1D–3D and an optional sample of the
  44-class adult atlas. Reconstructing π₀ can introduce tiny negative weights
  ([measurements](knowledge/snapping-and-interpolation-error.md#4-rounding-of-the-dtype)).
  `scripts/check.sh` passed both C++ builds, the CUDA comparisons and all Python examples.
  Pytest passed 267 tests including the 19 pilot cases, with two multi-GPU skips.

- 2026-12-15 Phase 2A on `differentiable-interpolation`. Native CPU `interpolate`
  (op 7) with [ADR 0015](decisions/0015-cpu-interpolation.md), public host/device
  procedures, C++ API, Python wrapper and stubs. The [forward tests](../tests/test_interpolation_cpu.py)
  cover both layouts, both dtypes, D = 1–3, subsets, validation and output reuse.
  The 8,192-sample atlas comparison matched the NumPy oracle with widened value
  arithmetic after rounding ([measurements](knowledge/snapping-and-interpolation-error.md#native-cpu-forward-interpolation-phase-2a)).
  `scripts/check.sh` passed, including both C++ builds and 328 Python tests with two
  multi-GPU skips. A separate CPU-only build without OpenMP passed all 80 interpolation
  tests. Temporary C++ checks exercised op 7 and invalid counts, size products and
  layouts against both installed libraries. nvcc compiled both shared procedures for
  all six dimension and dtype combinations. The NumPy pilot is unchanged.

- 2026-12-16 Phase 2A review fixes. Empty sample grids short-circuit before multiplying
  extents, and C++ bounds array byte sizes by `PTRDIFF_MAX`. With `out=None`, invalid
  channel axes and CUDA inputs are rejected before field allocation. The 64 forward
  tests include mixed devices, non-contiguous views and mismatched real dtypes.
  `scripts/check.sh` passed both C++ builds and 331 Python tests with two multi-GPU
  skips. The CPU-only build without OpenMP passed all 83 interpolation tests. Temporary
  C++ checks passed against both installed libraries, including the signed size boundary.
  See the [validation notes](knowledge/build.md#cpu-interpolation-checks) and
  [layout measurements from review](research/briefs/R5-interpolation-efficiency.md#e-vertex-and-field-layout).

- 2026-12-16 [Phase 2B](briefs/I2B-cpu-interpolation-backward.md) on
  `differentiable-interpolation` completed and reviewed. The independent CPU
  `interpolate_vjp_values` and `interpolate_vjp_bary` are available in C++ and Python.
  [ADR 0015](decisions/0015-cpu-interpolation.md) records argument order, allocation
  from `grad_field` and the reduction comparison rule. The NumPy pilot is unchanged.
  All four [audit observations](knowledge/build.md#phase-2b-review) were addressed,
  including direct zeroing without scratch for empty samples.
  The [80 VJP cases](../tests/test_interpolation_vjp_cpu.py) bring the interpolation
  suite to 163 passes with one and four OpenMP threads and without OpenMP.
  `scripts/check.sh -rs` passed both C++ builds and 411 Python tests with two multi-GPU
  skips. Temporary [C++ probes](knowledge/build.md#phase-2b-review) passed
  against both installed libraries. See the [synthetic and atlas results](knowledge/snapping-and-interpolation-error.md#native-cpu-interpolation-gradients-phase-2b)
  for error, variability, timing and scratch storage.

- 2026-12-16 [Phase 2C](briefs/I2C-cpu-geometry-backward.md) completed and
  [reviewed](knowledge/build.md#phase-2c-review) on `differentiable-interpolation`.
  Native CPU `simplex_moments`
  and `vertex_grad` complete ops 7–11 in C++ and Python. The unchanged pilot costs
  passed continuous and lattice-step checks, and SAMSEG agreed with the direct
  §2.1 formula including the 8,192-sample adult atlas. All 239 interpolation tests
  passed with one and four OpenMP threads and in the isolated serial build.
  `scripts/check.sh -rs` passed with 487 tests and two multi-GPU skips. Both
  [installed C++ probes and the nvcc check](knowledge/build.md#phase-2c-geometry-checks)
  passed. See the [measurements](knowledge/snapping-and-interpolation-error.md#native-cpu-geometry-gradients-phase-2c)
  for numerical errors, parallel variation, timings and scratch bytes. The
  [sparse geometry experiment](research/briefs/R5-interpolation-efficiency.md#c-selective-and-shared-backward-passes)
  remains open for R5.

- 2026-12-16 [Phase 2D](briefs/I2D-cpu-integration.md) completes CPU integration on
  `differentiable-interpolation`. Five [Python examples](../examples/python/README.md)
  use native interpolation, with both disk costs exercising ops 7–11. The
  [NumPy reference](../tests/interpolation_reference.py) lives with the tests. The
  [installed C++ consumer](../examples/cpp/main.cpp) passed the 1D–3D analytic checks
  in both builds. `scripts/check.sh -rs` passed the CUDA comparisons, headless examples
  and 487 tests with two multi-GPU skips. The [CPU pilot](knowledge/snapping-and-interpolation-error.md#phase-2d-integration-and-cpu-optimisation-pilot)
  compared GD and Adam on the disk and measured step times and memory for the full
  44-channel adult atlas.

- 2026-12-16 [SAMSEG data term benchmark](knowledge/samseg-data-term-benchmark.md) against the
  two prototype rasterisers (`meshing_cu`, `meshing_cxx`) on a real 7-class samseg snapshot
  (246×170×176, 3.69 M masked voxels, the adult mesh). The owner's bar: one evaluation (cost and
  position gradient) at least as fast as the prototypes. Experiment code in
  [`benchmarks/samseg_data_term/`](../benchmarks/samseg_data_term/); no library code changed.
  - GPU, median per evaluation: CUDA prototype 11.4–12.9 ms. tetvox raster + *reduced* cost
    kernel (R5 §D) 8.4 ms in float32, 8.7 ms with float32 arithmetic and double atomics, 12.1 ms
    in all-double. tetvox raster + generic chain (ops 7, cost, 9–11) 13.2 ms in float32 and
    21.4 ms in double. With 44 classes (synthetic likelihoods): prototype 23.8, reduced
    20.6–28.9, generic 70–89 ms.
  - CPU, 14 threads: CPU prototype 103–106 ms. tetvox with the NumPy cost 586–658 ms, of which
    the cost is three quarters; with a C++/OpenMP cost 137–144 ms (float64), 103–121 ms (float32).
    A [CPU follow-up](knowledge/samseg-data-term-benchmark.md#cpu-follow-up) measured 88 ms
    in float64 by combining the channel computations on the existing raster and 39 ms by
    accumulating moments during rasterisation. Both are local experiments.
  - Accuracy: the experiment kernels match the CPU ops on identical inputs (generic double
    bit-identical). Against a float64 referee tetvox's gradient is within 3e-4 in the
    well-conditioned cases and the prototype's is 1.7 % and 9.5 % off. On the full real data the
    gradient is dominated by voxels with an almost-zero mixture and no implementation matches
    the referee. The CUDA prototype leaves 20 interior voxels of this mesh unowned.

- 2026-12-16 [CPU op 12](decisions/0016-cpu-accumulation.md) implemented ahead of Phase 6.
  The public C++ cost template and Python `accumulate_samseg` reuse setup and `vertex_grad`.
  [Full FP64 evaluations](knowledge/samseg-data-term-benchmark.md#native-cpu-operation)
  took 39–41 ms for seven classes and 83–116 ms for 44 synthetic classes. Generic operations
  remain available for reuse and value gradients. The [full checks](knowledge/build.md#fused-cpu-costs)
  passed 518 tests with two multi-GPU skips. A separate serial CPU build passed the
  installed C++ consumer and 50 focused Python tests.

- 2026-12-17 Phase 3A in `12c7f72` on `differentiable-interpolation`. Native CUDA forward
  interpolation is available from C++ and Python for D = 1–3, float32 and float64,
  both field layouts. CPU ops 7–11 and CUDA op 7 reject overlapping outputs.
  The [forward benchmark](knowledge/rasteriser-cuda.md#forward-interpolation) measured
  18.66 ms channels last and 6.87 ms channels first on the 44-channel adult atlas in float32. Maximum
  absolute error against CPU was 1.192e−7. [Checks](knowledge/build.md#cuda-interpolation-checks)
  passed 602 tests with three multi-GPU skips and 414 tests in the serial CPU build.
  [Review](knowledge/build.md#phase-3a-review) moved device selection after shape
  validation and updated the CUDA header. All sanitizer runs reported zero errors.

- 2026-12-17 Phase 3B on `differentiable-interpolation` after `db62a11`. Native CUDA
  `interpolate_vjp_values` and `interpolate_vjp_bary` are available from C++ and Python
  for D = 1–3, float32 and float64, both field layouts. Op 8 adds widened products with
  double atomics, op 9 computes in the input dtype and shares its body with the CPU,
  whose outputs kept every byte.
  [On the 44-channel adult atlas](knowledge/rasteriser-cuda.md#gradient-measurements)
  in float32, op 8 took 44.6 ms channels last and 90.5 ms channels first for 1.23·10⁹
  atomic updates and matched the CPU in every element. Op 9 took 21.7 and 8.3 ms with a
  maximum absolute error of 2.384e−7. The aggregate test guards of op 8 are derived from
  the elementwise interval. [Checks](knowledge/build.md#phase-3b-checks) passed 716
  tests with six multi-GPU skips and 414 tests in the serial CPU build. All sanitizer
  runs reported zero errors. Committed as `97b7dcc`.
  [Review](knowledge/build.md#phase-3b-review) approved the code unchanged. It repeated
  the checks, compared 600 random cases with the CPU and found that float64 partial
  sums near `DBL_MAX` overflow in an order-dependent way in op 8.

- 2026-12-17 Kernel tuning of CUDA ops 7–9 on `differentiable-interpolation`, after a
  candidate harness kept in `a6cde9e`. Thread mappings only: the public API, ADRs 0015
  and 0017 and the CPU outputs (240 SHA-256 digests) are unchanged.
  - Op 7 channels last shares a sample between four lanes of a warp in float32 from 8
    channels and two in float64 from 12. Float32 op 9 channels last uses four lanes
    from 16 channels with a ballot and a fixed shuffle tree. Op 8 runs sample-major in
    both layouts.
  - [On the 44-channel adult atlas](knowledge/rasteriser-cuda.md#public-timings-after-tuning),
    channels last: float32 op 7 18.6 → 4.9 ms, float64 24.9 → 18.4 ms, float32 op 9
    21.5 → 5.1 ms. Channels first: op 8 90.5 → 42.6 ms in float32 and 96.8 → 44.9 ms in
    float64, float32 op 7 6.9 → 5.8 ms and op 9 8.3 → 6.3 ms. Op 8 channels last and
    float64 op 9 are unchanged. Float32 op 8 still matches the CPU in every element.
  - All 40 kernels have a zero-byte stack frame and no spills.
    [Checks](knowledge/build.md#ops-79-kernel-tuning-checks) passed 822 tests with six
    two-GPU skips. Five mutations each failed tests, and every sanitizer run reported
    zero errors.

- 2026-12-21 [Phase 3C](briefs/I3C-cuda-geometry-backward.md) on
  `differentiable-interpolation` after `82ec7c0`. CUDA `simplex_moments` and
  `vertex_grad` complete the generic CUDA ops 7–11 in C++ and Python. CPU checks
  are shared and both digests across 377 outputs were unchanged. The CUDA scatters use direct
  double atomics, one thread per sample or simplex and per-corner zero checks in
  op 11. DFMA stayed inside the original intervals on every fixture.
  - [Adult atlas](knowledge/rasteriser-cuda.md#geometry-measurements), 44 channels
    last, op 10 / op 11 medians in ms, float32 5.115 / 0.481 and float64
    5.301 / 0.412. Both float32 calls matched CPU exactly on identical inputs.
    All 52 interpolation kernels had zero stack frame and spill bytes.
  - [Verification](knowledge/build.md#phase-3c-checks) passed 903 tests with ten
    two-GPU skips, 414 tests in the isolated serial build, both C++ consumers and
    240 installed API probe checks. All five sanitizer runs reported zero errors.
  - [Independent review](knowledge/build.md#phase-3c-review) passed, including
    a separate 388-check C++ probe and all ten multi-GPU tests on two V100s.
    [V100 and A100 results](knowledge/rasteriser-cuda.md#phase-3c-cluster-measurements)
    include float32 scatter p95 and float64 layout differences for Phase 3D.

- 2026-12-21 [Phase 3D](briefs/I3D-cuda-integration.md) on
  `differentiable-interpolation` after `9b0c875`. Added [detached CUDA fits](../benchmarks/interpolation_steps.py)
  and [chain tests](../tests/test_interpolation_chain_cuda.py). Both costs passed
  continuous and snapped finite differences. On the full adult template the
  float32 relative L2 errors against CPU were 4.72e−9 for values and 4.58e−8
  for positions with zero final gradient spread in 20 launches.
  - [R6 controls](knowledge/cuda-interpolation-integration.md#r6-candidate-comparisons)
    measured wide-channel op 9, op 10 grouping and local loads, and sparse op 11.
    Pool retention reduced small-grid scatter p95 on V100 and A100. These remain
    benchmark comparisons. Compiled interpolation instructions were unchanged.
  - [Checks](knowledge/build.md#phase-3d-checks) passed 937 tests locally and
    the ten two-GPU cases on Triton. All sanitizer runs were clean.

- 2026-12-21 `differentiable-interpolation` (native ops 7–11 on CPU and CUDA, fused CPU
  SAMSEG cost, ADRs 0015–0017) merged into `main` (fast-forward) and pushed.
  `scripts/check.sh` passed 937 tests with ten two-GPU skips before the merge.

- 2026-12-23 [Phase 5B](briefs/I5-cuda-samseg-cost.md#phase-5b--ship-the-chosen-kernel) on
  `cuda-samseg-cost` after `8c0bab6`. CUDA `accumulate_samseg` is available from C++ and Python for
  D = 1–3, float32 and float64, both likelihood layouts and an optional mask. It rasterises and
  evaluates the cost in one pass and stores no raster ([ADR 0018](decisions/0018-cuda-samseg-cost.md)).
  - [On the real snapshot](knowledge/samseg-data-term-benchmark.md#the-shipped-operation-phase-5b-measured-2026-12-23)
    in float32 a complete evaluation through Python takes 0.53–0.54 of the prototype's time in three
    sessions, and 0.97–1.02 of the time of the measured candidates at 7, 8 and 44 classes. At 0.5 mm
    it takes 0.50 of the prototype's time and needs 31 MiB of pool instead of 930 for the raster route.
  - In 1D and 2D it is 2.5 to 7.0 times as fast as the generic chain. Float32 position gradients
    differ from the CPU by at most 1e−7 relative L2, float64 ones by 3e−16.
  - At 44 classes the first version was up to 8 % slower than its candidate. Reading the classes in
    chunks of one cache sector [fixed that](knowledge/samseg-data-term-benchmark.md#loads-per-voxel).
  - [Checks](knowledge/build.md#phase-5b-checks) passed 1,116 tests with twelve two-GPU skips and
    414 tests in the serial CPU build. All sanitizer runs were clean. CPU results kept every byte.
  - [On a V100 and an A100](knowledge/samseg-data-term-benchmark.md#v100-and-a100-at-both-sizes) with
    channels last it beats the raster route at both sizes, 8 and 44 classes. All two-GPU tests passed
    on two V100s.

- 2026-12-23 `cuda-samseg-cost` (CUDA `accumulate_samseg`, fast row solver, ADR 0018, 0.5 mm and
  moving-mesh benchmarks) merged into `main` (fast-forward) and pushed. Independent audit verified
  the implementation, tests and benchmarks; `scripts/check.sh` passed 1,116 tests with twelve
  two-GPU skips before the merge.

## In progress

Phase 5B is merged into `main`. Next is the rest of Phase 5/6 or Phase 4 (PyTorch autograd).

## Next
- todo — Rest of Phase 5/6 (combined CUDA performance & SAMSEG track, moved ahead of Phase 4).
  The SAMSEG data term is done on both backends (ADRs 0016 and 0018). Left are
  a custom cost on CUDA (`accumulate<Cost>`), reuse across objectives and the open R5 items
  (explicit reuse, derivative selection and vertex/field layouts). Revisit a curvature
  policy when needed (R2 addendum A4). Measure grouped op 10 on realistic masked
  workloads before adopting it. Keep the op 9 tree independent of sample count
  under ADR 0017.
- todo — Move `rasterize` and `locate` to the fast row solver, which Phase 5B shipped with tests
  (about 1.2 of 3.3 ms on the SAMSEG snapshot, same results). The owner agreed to treat this as a
  separate item.
- todo — Phase 4. Add optional Torch autograd over CPU and CUDA (moved after Phase 5/6 so
  underlying CUDA ops, layouts and fast paths are settled by profiling first). Exercise the
  [six optimisation experiments](interpolation-mvp.md#optimisation-experiments), including
  Adam, affine pullbacks and constrained transforms defined in Python. Evaluate the need
  for a convenience sampling call before finalising the Torch interface. Keep setup
  diagnostics accessible before rasterisation and test fixed boundary masks. In the
  disk pilot, halving invalid updates left 54–80 of 100 accepted steps unchanged on the
  snapped lattice without regularisation. Test how callers detect stalled trials and
  retry without advancing Adam state. The edge penalty prevented folds in this pilot.
- todo — Deformation prior as a separate per-tet op (3D only until analysed, ADR 0010), including
  the fold check (R2 addendum A2). Decide whether it reads the snapped geometry of `SimplexSetup`
  (ADR 0009).
- todo — CI (lint, mypy, compile-only CUDA build in a CUDA container); prebuilt wheels
  (cibuildwheel) before first release.
- todo — Decide on a rendered example gallery (sphinx-gallery over `examples/python/`, ADR 0011)
  before the first release.

## Deferred
- todo — Fix the shared 1D overflow in [`setup_simplex`](../csrc/include/tetvox/raster.hpp)
  separately from the differentiable interpolation branch.
  At `snap_bits=14`, the segment from `-2**48` to `+2**48` with indices `[[0, 1]]` is within
  range. Both backends reported it inverted and returned `[-1, -1, -1]` on a three-sample grid.
  The snapped difference is 2⁶³. The determinant subtraction runs in int64 before widening.
  Review the `plane_at_origin` subtraction as part of the fix.

## Experiments (benchmarks that settle open choices)
- [R6 — CUDA interpolation and gradient reductions](research/briefs/R6-external-differentiable-mesh-libs.md).
  The [draft report](research/R6-external-differentiable-mesh-libs.md) informed ADR 0017.
  Phase 3A preserves the [forward comparison](../benchmarks/interpolation.cu).
  R6 §2.3 corrects a factor-of-ten error in the op 8 throughput estimate.
  Phase 3D rebuilt the [remaining controls](../benchmarks/interpolation_controls.cu)
  and [compared them with the shipped kernels](knowledge/cuda-interpolation-integration.md#r6-candidate-comparisons).
- [R5 — Interpolation efficiency](research/briefs/R5-interpolation-efficiency.md). Compare
  mask placement, reuse and validation, selective and combined gradients, and generic,
  reduced and fused cost evaluation. Possible speedups remain open pending measurements.
  First measurement of §D for SAMSEG position gradients
  ([benchmark](knowledge/samseg-data-term-benchmark.md)): reduced 8.4–12.1 ms against generic
  13.2–21.4 ms at 7 classes, and 20.6–28.9 against 70–89 ms at 44.
- Vertex storage `(N,C)` vs `(C,N)` independently of the field layout, including backward.
- Channel layout `(X, Y, Z, K)` vs `(K, X, Y, Z)` for K ∈ {8, 16, 44} (R2 addendum A6).
- Raster buffer: 3 stored barycentrics (current choice) vs 4 vs `tet_id` only and recompute
  (`locate` + `barycentrics`, ADR 0009).
- float32 vs two-level vs float64 per-tet moments: error against a float64 CPU reference, and time
  (R2 addendum A5). Measured for the SAMSEG reduced kernel on one mesh: float32 and double
  moment atomics gave the same gradient error (set by snapping) and differ by 0.25 ms
  ([benchmark](knowledge/samseg-data-term-benchmark.md#against-an-independent-float64-referee)).
  R6 measured the two-level variant as slower than direct double atomics. ADR 0017
  selects double atomics for generic CUDA reductions. The reduced cost policy remains open.
- Tet-parallel vs voxel-parallel accumulation.
- (R1) Snapping precision k ∈ {8…16}: ownership and cost on the start and final meshes of
  `data/samseg_runs/`, on positions interpolated between them, and with random jitter.
- (R1) K3 vs K4: deferred. It needs a real per-evaluation trajectory, which we get for free once
  tetvox runs inside the owner's rebuilt pipeline. The owner's current POC is being rebuilt and is
  not to be modified. Existing data suggest K3 is enough (`samseg-runs.md`).
- (R1) int64 division speed on GPUs other than the dev laptop. Partly answered in Phase 5A:
  on the laptop the four divisions of `row_span` are 2.0 of the 3.3 ms of the K3 traversal on
  the SAMSEG snapshot; on a V100 and an A100 a raster without them (and without clearing the
  weights) was 0.3–0.4 ms shorter
  ([measurements](knowledge/samseg-data-term-benchmark.md#where-r-spends-its-time)).

## Open questions
- From the [SAMSEG benchmark](knowledge/samseg-data-term-benchmark.md) (2026-12-16), for the
  owner (for Phase 5/6):
  1. Settled 2026-12-17: run Phase 3 (generic CUDA ops 7–11) first, then Phase 5/6
     (CUDA SAMSEG cost + R5 profiling) ahead of Phase 4 (PyTorch autograd).
  2. Settled 2026-12-21 in [ADR 0018](decisions/0018-cuda-samseg-cost.md): per-voxel
     arithmetic in the input dtype with double reductions.
  3. Evidence floor: the CUDA prototype adds `FLT_EPSILON` to the mixture, the CPU prototype
     `DBL_EPSILON`, the tetvox NumPy cost nothing. The cost moves by 3.4 % between the extremes
     on the real snapshot, and the floor caps the gradient where the mixture is almost zero.
     Settled 2026-12-21 for the fused call on both backends: a required argument, zero
     allowed (ADR 0018). The choice of default policy for other routes remains open.
  4. Settled 2026-12-21: the [fused CPU contract](decisions/0016-cpu-accumulation.md) is
     accepted.
  5. Mask-aware rasterisation (R5 §A): half the image is masked out and rasterising is half of
     the reduced evaluation. Measured in Phase 5A: it loses, because reading the mask in the
     raster costs more than the stores it saves.
- Settled 2026-12-21 in [ADR 0018](decisions/0018-cuda-samseg-cost.md): all questions of Phases 5A and
  5A.1, including the strategy (decisions 7–17). Decision 17 was amended on 2026-12-23 to include
  the 0.5 mm cluster bound (up to 5.3 times the raster route on a V100 at 44 classes with channels
  first), keeping the single fused kernel. Left for later if needed: a raster route for channels
  first with many classes.
- Phase 3D is on `main` without a recorded independent review, unlike Phases 3A–3C.
- Settled 2026-12-21 in
  [ADR 0017](decisions/0017-cuda-interpolation.md#ops-79-tuning-decisions-2026-12-21):
  the three ops 7–9 kernel-tuning choices (op 9 float32 channels-last 4-lane reduction,
  internal compile-time thresholds/lanes, no dispatch on `M`) and the float64
  partial-sum overflow contract near `DBL_MAX` for scatter ops 8, 10 and 11.
- Revisit ADR 0015's provisional backward shortcut for an exactly zero upstream vector.
  Check both its effect on nonfinite data and its performance at different sparsities in R5.
- `SimplexMesh.values` is required, so a mesh without data uses shape `(N, 0)`. Make it optional if
  that proves awkward (a small, local change).
- How far to take curvature after `None` (`GaussNewton` is the cheapest next step, R2 addendum A4).
- R3's tight bit budget (`2k + 3L ≤ 61` in 3D) needs a full proof before use; the proven bound is
  kept (ADR 0010).
- API ergonomics found while writing the examples (ADR 0011); owner to decide whether any becomes
  API:
  1. Every user computes the grid shape covering a mesh by hand (`_common.template_shape`:
     `floor(max) + 1` per axis).
  2. `rasterize` returns π₁..π_D only. Users still rebuild π₀ = 1 − Σ for display.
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
