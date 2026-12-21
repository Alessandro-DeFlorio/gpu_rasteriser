# Brief I5 — Fast CUDA SAMSEG data term

Prepared 2026-12-21 for the `implementer` agent. Branch **`cuda-samseg-cost`**, created from
`main` after Phases 2–3 were merged. Two phases, each ending at a review gate:

- **5A** builds the candidate kernels side by side in the benchmark, profiles them and
  recommends one. No library code changes.
- **5B** ships the chosen one as CUDA `accumulate_samseg`. Start it only when the owner has
  settled the [open questions of ADR 0018](../decisions/0018-cuda-samseg-cost.md#open-until-the-phase-5a-gate).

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

## Phase 5B — ship the chosen kernel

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
