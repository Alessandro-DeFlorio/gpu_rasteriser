# Brief I5 — Fast CUDA SAMSEG data term

Prepared 2026-12-21 for the `implementer` agent. Branch **`cuda-samseg-cost`**, created from
`main` after Phases 2–3 were merged. Three phases, each ending at a review gate:

- **5A** builds the candidate kernels side by side in the benchmark, profiles them and
  recommends one. No library code changes. Done in `57af7c7`.
- **5A.1** settles what the review of 5A left open about the strategy. No library code changes.
  Done in `49424b8`.
- **5B** ships the chosen one as CUDA `accumulate_samseg`. Built on 2026-12-23 from the section
  below ([results](../knowledge/samseg-data-term-benchmark.md#the-shipped-operation-phase-5b-measured-2026-12-23),
  [checks](../knowledge/build.md#phase-5b-checks)). Awaiting review. Still open: the V100 and A100
  timings with the shipped kernel, and the two-GPU tests.

## Goal

One evaluation of the SAMSEG data term on the GPU, from updated positions to the position
gradient and the cost on the host, faster than the owner's CUDA prototype on the real
seven-class snapshot and correct against the CPU operation. The owner's words on the bar:
"if we are not at least as fast there is little point".

| Route, float32, median ms | 7 classes, real | 44 classes, synthetic |
|---|---:|---:|
| Prototype `meshing_cu` (varies by session) | 11.4–12.9 | 23.8 |
| Reduced kernel on the full raster, float32 arithmetic, double atomics | 8.68 | 20.63 |
| … of which `rasterize` | 4.2 | 4.2 |
| … of which reduced kernel and gradient scatter | 4.02 | 15.91 |

These are the [existing measurements](../knowledge/samseg-data-term-benchmark.md#gpu-timings)
on the development laptop. The reduced kernel is experiment code without validation.

## Read first

- [ADR 0018](../decisions/0018-cuda-samseg-cost.md), the contract. All 17 decisions are settled.
- [ADR 0016](../decisions/0016-cpu-accumulation.md) and
  [accumulate_cpu.cpp](../../csrc/src/accumulate_cpu.cpp), the CPU operation to match.
- [The data term benchmark](../knowledge/samseg-data-term-benchmark.md), all of it: inputs,
  protocol, accuracy, limits, how to run.
- [ADR 0014](../decisions/0014-cuda-ownership.md), [ADR 0013](../decisions/0013-k3-launcher.md),
  [ADR 0017](../decisions/0017-cuda-interpolation.md).
- [Raster notes](../knowledge/rasteriser-cuda.md), especially the K3 launcher and op 10 sections, and
  the [Phase 3D measurements](../knowledge/cuda-interpolation-integration.md).
- [Derivation](../knowledge/samseg-math.md#swapping-costs) and [R5 §A and §D](../research/briefs/R5-interpolation-efficiency.md).

Code to build on:

- [samseg_kernels.cu](../../benchmarks/samseg_data_term/samseg_kernels.cu) (`reduced_kernel`),
  [bench_gpu.py](../../benchmarks/samseg_data_term/bench_gpu.py),
  [build.sh](../../benchmarks/samseg_data_term/build.sh).
- [k3_launchers.cuh](../../csrc/src/k3_launchers.cuh): `raster_row`, `num_rows_of`,
  `simplex_of_row`, `WorkCounter`, `resident_blocks` and the batch-size rule.
- [cuda_common.cuh](../../csrc/src/cuda_common.cuh): `for_each`, `Temporary`, `fill_bytes`,
  `read_back`. The benchmark may include these private headers, as
  [interpolation_controls.cu](../../benchmarks/interpolation_controls.cu) does.

## Phase 5A — candidates and profiling

### Define the evaluation before timing anything

Every candidate runs the same steps, so that the winner's number survives in the library:

1. public `setup_simplices` from updated positions;
2. rejection of skipped simplices;
3. the data term, ending in the public output format: `moments` as `(S, 4, 3)` in `T` and
   the cost as a host `double`, with the evidence test of ADR 0018, decision 4;
4. public `vertex_grad`.

The current experiment does less than this. It never rejects anything, its gradient kernel
reads the double sums directly without narrowing them, and it reuses raster and scratch
buffers allocated outside the loop. An operation with the ADR 0018 signature must allocate
such buffers itself. On this grid the float32 raster needs 112 MiB and the double moments
31 MiB, and the default pool returns its memory to the driver at each wait. Measure what that
costs per evaluation. A candidate that needs no raster buffer may gain more here than in
the kernel. Do not change the pool settings.

Time the old experiment once under the old protocol first, to confirm that the machine
reproduces about 8.7 ms, then add the missing steps.

### Candidates

| Id | Data term | What to find out |
|---|---|---|
| R | Shipped `rasterize` into temporaries, then the reduced kernel | Baseline under the complete protocol |
| M | As R, but the raster skips voxels outside the mask before computing or writing weights | Half of this image is outside the mask. The row solve remains, so the saving is below half of 4.2 ms |
| F | K3 traversal evaluating the cost at each owned, selected voxel, with no raster buffers | Whether the saved writes and reads outweigh uneven work |

F is where the design work is. Try variants where the profile points to them, and drop the
ones that lose. Starting ideas, none of them measured:

- A row belongs to one simplex. Sum its moments in registers and scatter once per row
  instead of once per voxel.
- A block owns whole simplices of its batch. Sum their moments in shared memory and write
  each simplex once, with no global atomics.
- Rows differ in length and most voxels of a box row can be unowned or masked, so threads
  idle while others loop over channels. Queue the owned voxels of a batch in shared memory
  and share them evenly between the threads.
- The channel loop makes the K3 kernel larger. More registers mean fewer resident blocks.
  The batch size and block size of ADR 0013 were tuned for ownership alone.
- The four alpha rows are the same for every voxel of a simplex.

If writing the weights dominates R or M, also try `locate` followed by recomputing the
weights in the voxel kernel.

F has one property to verify and record: when claims overlap it writes no shared raster, so
it has no data race of the kind ADR 0014 excludes. R and M rasterise, so they must reject
skipped simplices before launching. Measure that extra wait.

### Measure

- **Profile first.** Attribute the time of R before writing F, and report what limits each
  candidate (memory, atomics, divergence, occupancy), its registers and spills. Hardware
  counters are [not available to this user on the laptop](../knowledge/build.md#gotchas), so `ncu` fails
  there. Use ablation kernels timed with CUDA events (ownership only, no atomics, no channel
  loop, no weight writes), counts gathered in the kernels (rows, owned and selected voxels
  per row, atomics issued, idle lanes) and the compiler's register report. `ncu` has
  not been tried on Triton. Do not try to change the driver's permissions.
- **Cases.** The real 7-class snapshot decides. Also 44 synthetic classes, the same meshes
  without a mask and with an empty mask, the adult template grid, and the 6 and 48
  tetrahedra covering 256³ from the K3 benchmark, where contention and imbalance are worst.
  Report the 7-class snapshot in float64 for the chosen candidate.
- **Protocol.** Interleave the candidates in random order within each round, with warm-up
  and at least 50 rounds. Median and p95 of wall time for complete evaluations, CUDA events
  for stages, and peak pool memory. Run the prototype in the same session, since its median
  moves between sessions. Keep other GPU work off the machine.
- **Accuracy.** Compare the cost, moments and gradient with CPU `accumulate_samseg` on
  identical float32 inputs. It widens to double, so it isolates arithmetic from snapping.
  The existing reduced kernel gave a gradient relative L2 of 9.0e−8. Any candidate much worse
  needs an explanation. Report the 20-launch spread, and the low-evidence voxels with and
  without the floor (this decides the second open question of ADR 0018).
- **Other GPUs.** Once two or fewer candidates remain, time them once on a V100 and an A100
  under the [Triton rules](../knowledge/build.md#cluster-checks-triton): A100 and below,
  short jobs, clean up afterwards. Use the adult template with synthetic likelihoods.
  **The snapshot comes from a real samseg run. Treat it as subject data and keep it on this
  machine.** If the cluster is unreachable, say so and carry on.

### Deliver at the gate

- The candidates and driver under `benchmarks/samseg_data_term/`, reproducible from its
  commands. Keep the losing kernels until the owner has decided.
- A results section in [the benchmark notes](../knowledge/samseg-data-term-benchmark.md): tables, what
  limits each candidate, negative results, and limits of the evidence.
- A recommendation for each open question of ADR 0018, with numbers. Do not edit its
  decisions or mark anything accepted.
- `scripts/check.sh` passes. Library sources are unchanged.

Then stop. The launching session reviews, reports to the owner and commits.

## Phase 5A.1 — follow-up before the strategy decision

5A recommended the fused traversal F3. An external review confirmed its results and found gaps
that can change that choice. The names R, R_fast, F1_row, F3 and `Held` are those of the
[5A results](../knowledge/samseg-data-term-benchmark.md#the-candidates). Work only in
`benchmarks/samseg_data_term/` and `docs/`. `csrc/`, `src/` and `tests/` stay unchanged.

### State at handoff

- F3 returns 0 instead of `+inf` on an empty grid with a skipped simplex. Confirmed.
  `accumulate_fused` does not launch the kernel when the grid has no voxels. ADR 0018, decision 4,
  and the CPU operation return `+inf` and zero moments.
- `is_fast_operand` overflows `int64_t` for values above `INT64_MAX − 2⁴⁷`, which is undefined
  behaviour. The review says valid setups stay below that. Its range is also asymmetric.
- F3 uses 167 registers in float32 (the notes say 157, which is `F3_h0`) and 254 of 255 in
  float64, with no spills.
- The review saw moments vary between launches in float64, for R and F3. The 5A notes measured
  float32 only.
- The review ran `accuracy` on `coarse6`, `coarse48`, `snapshot7_nomask`,
  `snapshot7_emptymask` and `adult44` (gradient relative L2 at most 6.6e−8), and
  `compute-sanitizer` memcheck and synccheck on F3 without errors. These are not in the notes.
- Class sweep on the snapshot with synthetic classes, laptop, 40 interleaved rounds, median ms of
  a complete evaluation (launching session, 2026-12-21). `F3_h0` never holds alphas:

| Classes | F3 | F3_h0 | R_fast | R | F1_row |
|---:|---:|---:|---:|---:|---:|
| 7 | 7.67 | 8.59 | 8.64 | 9.74 | 11.38 |
| 8 | 7.74 | 8.15 | 8.63 | 9.82 | 11.22 |
| 9 | 9.19 | 8.88 | 8.88 | 10.18 | 11.55 |
| 12 | 9.62 | 9.30 | 9.11 | 10.32 | 12.00 |
| 16 | 10.88 | 10.62 | 10.03 | 11.23 | 12.10 |

### Do

1. **Fix first**, so that every timing uses the corrected code: the empty-grid result, and a range
   test in unsigned arithmetic with the symmetric bound `|v| < 2⁴⁷`. Add both cases to the
   driver's checks.
2. **Solver check in the repository.** Extend `verify` with random rows compared bit for bit with
   `row_span` on the device and on the host, covering 1D–3D, the fallback path, quotients and boxes
   next to 2¹⁹, and operands next to ±2⁴⁷ and the `int64_t` limits. `scratch/i5/solver_stress.cpp`
   is a starting point. Phase 5B will turn it into a test.
3. **Channels first.** Give the candidates a compile-time likelihood layout: `(C, X, Y, Z)` as in
   the CPU operation. Alphas stay `(N, C)`. Time R, R_fast, F3 and F3_h0 in both layouts on the
   snapshot (7 real classes, 8 and 44 synthetic) and the adult template (8 and 44), in float32.
   If F3 loses channels first at 7 or 8 classes, find out why with an ablation, and try the
   cheap remedies the profile points to.
4. **More than eight classes.** Compare F3 with its present run-time branch, F3_h0, and caches of
   12 and 16 classes, at 7, 8, 9, 12, 16, 24, 32 and 44 classes, against R_fast. Channels last.
   A choice between kernels by class count happens at launch, not inside the kernel.
5. **Float64.** Caches of 8, 4 and 0 classes on the 7-class snapshot, in both layouts. Report
   registers, spills and resident blocks.
6. **Correctness of what remains.** `accuracy` in both layouts on every case, the 20-launch
   spread in both dtypes, `properties`, and memcheck and synccheck on the recommended kernels.
7. **Other GPUs.** Items 3 and 4 once on a V100 and an A100, adult template only, under the
   [Triton rules](../knowledge/build.md#cluster-checks-triton). Never copy the snapshot or
   anything derived from its image. If the cluster is unreachable, say so and carry on.

Same protocol as 5A: interleaved random order, warm-up, at least 50 rounds for any number that
goes into a table, only rows of one session compared. Nothing else may run on the GPU during a
timing.

### Deliver at the gate

- Corrected notes: the 167 and 254 registers, the crossover at nine classes, repeatability per
  dtype, the review's extra checks, and a section with the new tables, including what lost.
- A recommendation for each question in the
  open table of [ADR 0018](../decisions/0018-cuda-samseg-cost.md) (now decisions 13–17), with
  numbers. Do not edit its decisions.
- The updated ROADMAP status and open question. `scripts/check.sh` passes.

Then stop. The launching session reviews, reports to the owner and commits.

## Phase 5B — ship the chosen kernel

### State at handoff (2026-12-21)

- Branch `cuda-samseg-cost`, pushed. Everything measured so far is benchmark code. `csrc/`, `src/`,
  `tests/` and `examples/` are unchanged since `main` (`e5bb1fb`).
- `scripts/check.sh` passed on the code of `49424b8`: 937 tests, ten skipped for want of a second
  GPU.
- The kernel to ship is `F3s_p8` in float32 and `F3s_h0` in float64, both in
  `benchmarks/samseg_data_term/fused.cuh` (`queued_kernel`) and launched from `candidates.cu` beside it
  (`accumulate_fused`, `launch_batches`, `ShortSpans`), removed since and kept in `49424b8`. It exists
  for 3D only.
- All decisions are in [ADR 0018](../decisions/0018-cuda-samseg-cost.md). Read also
  [What limited F3](../knowledge/samseg-data-term-benchmark.md#what-limited-f3) and
  [For Phase 5B](../knowledge/samseg-data-term-benchmark.md#for-phase-5b).

### Build

1. **C++ operation.** `cuda::accumulate_samseg` in [`cuda.hpp`](../../csrc/include/tetvox/cuda.hpp) with
   the arguments of `cpu::accumulate_samseg` plus the trailing stream, for float and double, D = 1–3,
   both layouts and an optional mask. Document next to it: the ownership precondition and that
   `count_claims` checks it (decision 5), the unchecked connectivity indices (8), the two rejected
   floors (10 and 16), that it waits for the stream and cannot be captured in a graph (4), that the
   cost can vary in its last digits (12), and that channels last is faster with many classes (17).
   The notes at the top of that header list which operations wait. Add this one.
2. **Kernel.** Generalise it to D dimensions in a private header under `csrc/src/`, with the entry
   point in its own `.cu` file. Move `fast_row_span.hpp` there as well. Leave out the ablations, the
   counters, the padding and the `branch` variant. Take the mixture formula from one
   `__host__ __device__` function shared with the CPU, provided that the CPU output bytes stay the
   same.
3. **Block memory.** Put the block's shared arrays in one struct. Assert at compile time that the
   16-bit version stays within 9,752 bytes, a named constant whose comment gives the measurement.
4. **Long rows.** When the last grid axis has more than 65,535 voxels, launch the same kernel with
   `int64_t` spans. This replaces the 32-bit fallback of the candidates, which limited a row to
   2³¹ − 1 voxels. It was 12 % slower than 32 bits on the long grid, still 2.2 times as fast as the
   raster route, and leaves no limit to check or document.
5. **Skipping within a row.** Pass 2 walks from the first selected voxel of a row to the start of
   the lane's share. Without a mask, advance the voxel index and the plane values by the whole
   offset at once. The plane values are exact integers, so the result does not change. This matters
   in 1D, where a segment is one long row. With a mask the walk stays.
6. **Host checks**, all before any write: those of the CPU operation except the vertex indices, the
   sizes of the double sums, the launch size, the overlap of `moments` with every input including
   the mask and the setup arrays, and the floor. A floor is rejected when its value in `T` is
   infinite, or is zero although the floor is not. The CPU operation keeps its behaviour, including
   for floors and overlap.
7. **Bindings and Python.** Bind it per backend in [`module.cpp`](../../csrc/bindings/module.cpp), with
   the shape checks before the device scope, and regenerate the stub.
   [`accumulate_samseg`](../../src/tetvox/interpolation.py) accepts CUDA arrays like ops 7–11. Update
   its docstring and the module docstring, which say CPU only.

### Watch the resource limits

On the laptop three blocks per multiprocessor fit up to exactly **168 registers** (65,536 registers,
128 threads per block, allocated in steps of eight). Shared memory beyond **9,752 bytes** per block
displaces the L1 cache. Neither shows up in a test, and both are easy to lose while generalising.

| 800 more bytes of shared memory, laptop, float32 | Change |
|---|---:|
| 44 classes, channels last | +70 % |
| 8 classes on the adult template, channels first | +30 % |
| Real snapshot, 7 classes, channels first | +18 % |
| Real snapshot, 7 classes, channels last | +2 % |

- Print registers, spills, shared bytes and resident blocks of **every** instantiation from a
  benchmark, with `cudaFuncGetAttributes` as `resources` in the present driver does.
  `scripts/kernel_stats.py` reports registers and spills but not shared memory, and the section size
  in the object file is 1 KiB larger than what the kernel declares.
- The limits belong to this GPU and compiler. Record the table in the notes, but do not make the
  gate fail on registers. If a 3D float32 kernel needs more than 168, fix it or report it.
- The timing comparison under [Accept only if](#accept-only-if) is what decides.

### Checkpoint before the tests

Owner request, 2026-12-23. After items 1–7 build and a smoke comparison with the CPU operation
passes, and before writing the full test suite:

1. print the resource table above for every instantiation;
2. time the public operation against its candidate, float32, real snapshot, 7 classes, both layouts,
   and the prototype in the same session.

Continue if the 3D float32 kernels need at most 168 registers and 9,752 shared bytes and the times
are within 3 % of the candidates. Otherwise find the cause and fix it first. If it cannot be fixed
without changing a settled decision, stop and report. Put the checkpoint numbers in the final report.

### Large grids: the same head at 0.5 mm

Owner request, 2026-12-23. Everything so far was timed on grids of about 7 million voxels, nominally
1 mm isotropic. Time the same head volume at half the voxel size: twice the extent on each axis,
eight times the voxels, the same mesh.

- **Positions.** Voxel centres are the integer points (ADR 0005), so the affine that keeps the volume
  is `x' = 2x + 0.5` on each axis. Compose it with the affine of the case (the snapshot has one, the
  adult template grid does not) and apply the result to the vertices on the GPU, in the dtype of
  the case. A plain `2x` would shift the head by a quarter of a coarse voxel.
- **Images.** For the snapshot, repeat each voxel of the likelihoods and of the mask 2 × 2 × 2
  (nearest neighbour), which keeps the real distribution of values. For the adult template, draw
  synthetic likelihoods at the full size, on the device.
- **What to time.** The complete evaluation as defined in 5A, from image-space positions to
  `vertex_grad`. Report separately the affine on the vertices and the pull-back of the gradient to
  template space (`Aᵀ g`), and the total with both, since an optimiser pays for them too.

| Case | Grid | Likelihoods, float32 | Where |
|---|---|---|---|
| Snapshot, 7 real classes | 492 × 340 × 352 = 58.9 M | 1.5 GiB | Laptop only |
| Adult template, 8 classes | 362 × 434 × 362 = 56.9 M | 1.7 GiB | Laptop, V100, A100 |
| Adult template, 44 classes | same | 9.3 GiB | V100 with 32 GB and A100; does not fit the laptop |

- Run each case at both sizes in one session, float32, both layouts, one layout in memory at a time.
  Add float64 at 7 or 8 classes where it fits.
- Compare with the candidate and, on the laptop snapshot, with the prototype. If the prototype
  cannot run at this size, say why. Also time the raster route R_fast where memory allows.
- Report median and p95, peak pool memory, the ratio to the 1 mm time, and time per owned and
  selected voxel. Eight times the voxels need not cost eight times as much, because the setup and
  the gradient depend on the mesh only. Say which part grows and by how much.
- Check correctness too: cost, moments and gradient against CPU `accumulate_samseg` at 7 or 8
  classes, no skipped simplices, and at most one claim per voxel with `count_claims`. A tetrahedron
  now holds about eight times as many voxels, so rows are twice as long and sums have more terms.
- There is no numeric target beyond the owner's bar: on the 0.5 mm snapshot the public operation
  should be at least as fast as the prototype. If it is not, report it before the clean-up.
- Run these cases before the candidates are removed, and keep them in the benchmark that remains.

### Tests

On the pattern of [`test_accumulate_cpu.py`](../../tests/test_accumulate_cpu.py) and
[`test_interpolation_geometry_cuda.py`](../../tests/test_interpolation_geometry_cuda.py). Compare with the
CPU operation. The float32 bounds are elementwise intervals derived beforehand (decision 9), covering
the contraction, weights, mixture, logarithm, division and sums. If a result falls outside, stop and
report the excess. Do not widen the bound to fit.

- Parity over dtypes, D = 1–3, layouts, with and without a mask, and 1, 7, 8, 9 and 44 classes, so
  that both sides of the eight held classes are covered.
- **No classes:** the mixture is the floor alone. The candidates already agree with the CPU here.
- **Empty inputs:** no simplices, an extent of zero on each axis, and that same empty grid with a
  skipped simplex, which must return `+inf` and zero moments.
- **Rejected trials** with poisoned outputs: each skip reason, a zero mixture with floor zero, and
  nonfinite alphas and likelihoods.
- **Floors** in float32: 1e−300 and 1e39 raise and leave the output untouched, while the largest
  float32 value and the smallest subnormal are accepted. In float64 the first two are accepted.
- **Rows** of 65,535, 65,536 and more voxels, in 1D and 3D.
- **1D rows shared by many lanes,** with and without a mask, where the offset of item 5 is used.
- Twenty launches: moments within the bounds, cost within its accepted variation.
- Overlap with every input, explicit and default streams, mixed devices, two GPUs, tensors that
  require a gradient, other DLPack frameworks, coarse meshes with many voxels per simplex, and the
  adult atlas when present.
- **Row solver.** Turn `benchmarks/samseg_data_term/solver_check.hpp` (in `49424b8`) into a
  `check` mode of a CMake benchmark target that `scripts/check.sh` runs, as it does for
  `k3_launchers`: device and host on the same random rows, few enough to take a few seconds. Run it
  once with 2²⁶ rows per dimension and the undefined-behaviour sanitizer and record the result.

### Accept only if

1. `scripts/check.sh` passes, and so do the [Phase 3D checks](../knowledge/build.md#phase-3d-checks)
   adapted to the new operation: memcheck, initcheck and synccheck, one and four OpenMP threads, and
   the build without CUDA.
2. Through the public Python API, on the real seven-class snapshot in float32, the complete
   evaluation is faster than the prototype in the same session.
3. In that session, for float32 in both layouts at 7, 8 and 44 classes and for float64 at 7, the
   public operation is within 3 % of its candidate. That is the spread seen between sessions in
   5A.1. Interleaved, at least 50 rounds, nothing else on the GPU.
4. CPU results are unchanged, byte for byte.

Also time 1D and 2D against the generic chain and report it. They have no target. Run the public
operation, its candidate and R_fast on a V100 and an A100 with the adult template, at 1 mm and at
[0.5 mm](#large-grids-the-same-head-at-05-mm), under the
[Triton rules](../knowledge/build.md#cluster-checks-triton): short jobs, one GPU each, everything
deleted afterwards. **The snapshot and anything derived from its
image stay on this machine.**

### Finish

- Extend the [C++ example](../../examples/cpp/main.cpp), the fused section of the README (its title says
  CPU) and the benchmark, which now times the public operation against the prototype.
- After the comparison of item 3, remove the candidates, their ablations and drivers. Name `49424b8`
  in the notes as the commit that preserves them. Keep the solver check and the prototype
  comparison.
- Update the knowledge files, `architecture.md`, the ROADMAP and ADR 0018 (status "implemented").
- Stop there. The launching session reviews, reports to the owner and commits. The owner approves
  any merge into `main`.

Not in this phase: a raster route for many classes (17), the fast solver in `rasterize` and `locate`
(11), a CUDA `accumulate<Cost>`, curvature and Torch autograd.

### Starting this phase

From a new session, launch the `implementer` agent on "Phase 5B of
`docs/briefs/I5-cuda-samseg-cost.md`" on this branch. The owner chose Opus 5.6 at max effort for this
phase (2026-12-23).
Keep the laptop GPU free while it measures. Compile in parallel, but never run anything beside a
timing.
