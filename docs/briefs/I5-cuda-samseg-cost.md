# Brief I5 — Fast CUDA SAMSEG data term

Prepared 2026-12-21 for the `implementer` agent. Branch **`cuda-samseg-cost`**, created from
`main` after Phases 2–3 were merged. Three phases, each ending at a review gate:

- **5A** builds the candidate kernels side by side in the benchmark, profiles them and
  recommends one. No library code changes. Done in `57af7c7`.
- **5A.1** settles what the review of 5A left open about the strategy. No library code changes.
- **5B** ships the chosen one as CUDA `accumulate_samseg`. Start it only when the owner has
  settled the [open questions of ADR 0018](../decisions/0018-cuda-samseg-cost.md#open-until-the-phase-5a1-gate).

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

- [ADR 0018](../decisions/0018-cuda-samseg-cost.md), the contract. Its six decisions are settled.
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
  [open table of ADR 0018](../decisions/0018-cuda-samseg-cost.md#open-until-the-phase-5a1-gate), with
  numbers. Do not edit its decisions.
- The updated ROADMAP status and open question. `scripts/check.sh` passes.

Then stop. The launching session reviews, reports to the owner and commits.

## Phase 5B — ship the chosen kernel

Findings of the 5A review to carry over, besides ADR 0018 decisions 7–12:

- An empty grid still returns `+inf` when a simplex is skipped. Test it.
- 5A and 5A.1 cover 3D only. In 1D each segment has one box row, and pass 2 of F3 walks from the
  start of a row to each lane's share. Without a mask that offset can be added directly.
- The float64 kernel has almost no free registers. Check the compiler report for spills in every
  instantiation.

1. Declare `cuda::accumulate_samseg` in [cuda.hpp](../../csrc/include/tetvox/cuda.hpp) with its preconditions
   and implement it for float and double, D = 1–3 and both channel layouts, with an optional
   mask. Share the host checks and the per-voxel formula with the CPU where the CPU output
   bytes stay the same.
2. Bind it per backend in [module.cpp](../../csrc/bindings/module.cpp) with shape checks before the device
   scope, regenerate the stub, and let [interpolation.py](../../src/tetvox/interpolation.py) accept
   CUDA tensors like ops 7–11.
3. Tests on the pattern of [the CPU tests](../../tests/test_accumulate_cpu.py) and the CUDA
   geometry tests: parity with the CPU over dtypes, dimensions, layouts and masks,
   20 launches, zero floor, each rejection reason with poisoned outputs, empty meshes and
   grids, overlap with every input, streams, mixed devices, detached tensors, coarse meshes
   with high fan-in, and the adult atlas when present.
4. Extend the installed [C++ example](../../examples/cpp/main.cpp) and the README's fused section.
5. Run the [Phase 3D checks](../knowledge/build.md#phase-3d-checks) adapted to the new op, including the
   sanitizers and the CPU-only build.
6. Repeat the complete benchmark through the public Python API. **Accept only if** the
   7-class median beats the prototype in the same session and does not regress from the
   5A candidate beyond the measured spread.
7. Remove the losing candidates, naming the commit that preserves them, and update the
   knowledge files, architecture, roadmap and ADR 0018.
