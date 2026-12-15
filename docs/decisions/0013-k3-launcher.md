# 0013 — K3 launcher, its constants and the row solver

Status: **accepted** (2026-12-14). Drafted by the implementer agent at the end of phase 2 of brief
`I1-cuda-backend`. It answers ADR 0010 D1 (launcher), D2 (empty-row reject) and D4 (constants),
and it amends ADR 0006, 0009 and 0012 (see "What acceptance changes").

**The owner accepted every recommendation, the first option of each section below:**
- launcher (c), with 128 threads per block, batches of 64 simplices and
  `min_batches_per_block = 16`;
- `row_span` is kept and the reject-first solver is dropped;
- 128 threads per block for every one-thread-per-index kernel;
- the `std::runtime_error` for work larger than one launch is kept;
- the default memory pool is left alone and its cost documented.

The owner also accepted the benchmark's build option `TETVOX_BUILD_BENCHMARKS` (default OFF, CUDA
only) and its zlib dependency in the dev env. Option 4 of section 1, falling back to (a) on meshes
of few simplices, was not chosen: revisit it only if a use case with a few large simplices on a
large grid appears. Phase 3 applied this decision on 2026-12-15. Commit `e074ced`
preserves the candidates as measured, including (a), (b) and the reject-first solver.

## Context
ADR 0010 D1 left open how the rows of K3 reach GPU threads and asked for the candidates to be
built side by side and measured. Phase 2 built them in `csrc/src/k3_launchers.cuh` and measured
them with `benchmarks/k3_launchers.cu`. The method, every table and the limits of the evidence are
in `docs/knowledge/rasteriser-cuda.md`, section "K3 launchers". The three launchers run the same
row procedure and their outputs equal the CPU `rasterize` bit for bit (D = 1, 2, 3, both dtypes).

- **(a) scan and read back.** Row counts of all simplices, `cub` exclusive scan, the total read
  back by the host, then one thread per row; the thread finds its simplex by binary search over
  all simplices. `locate` and `rasterize` wait for the stream once. Used in phases 1 and 2.
- **(b) row chunks.** The same scan. As many blocks as the device keeps resident (occupancy
  query) each take 512 rows at a time from a device-side counter, one `atomicAdd` per chunk. No
  wait.
- **(c) simplex batches.** No global scan. The same number of blocks each take a batch of
  simplices from the counter, count the batch's rows, scan them in shared memory and deal the rows
  to their threads. No wait, and no temporary except the 8-byte counter.

## Numbers
Dev laptop GPU (20 multiprocessors, `sm_120`), float32, medians in ms of 60 repetitions, median of
five runs (three for the float64 row and the rows of 2 and 8 triangles), `locate` / `rasterize`.
Run-to-run spread 1–2 %: differences below 2 % are ties.

| Case | simplices | (a) 128 threads | (b) 128 threads, 512 rows | (c) 128 threads, 64 simplices | (c) against (a) |
|---|---|---|---|---|---|
| adult atlas, 181×217×181 | 338,993 | 4.05 / 5.23 | 4.07 / 5.02 | 3.75 / 4.56 | −7 % / −13 % |
| adult atlas, float64 | 338,993 | 3.98 / 7.79 | 3.97 / 6.99 | 3.62 / 6.99 | −9 % / −10 % |
| adult atlas stretched to 256³ | 338,993 | 6.62 / 9.35 | 6.69 / 8.84 | 5.99 / 7.98 | −10 % / −15 % |
| 2D, 4-voxel triangles, 4096² | 2,097,152 | 3.75 / 4.77 | 3.59 / 4.57 | 3.01 / 4.15 | −20 % / −13 % |
| 2D, 64-voxel triangles, 4096² | 8,192 | 1.23 / 3.23 | 1.26 / 3.30 | 1.21 / 3.24 | tie |
| 3D, 48 tetrahedra, 256³ | 48 | 1.26 / 4.38 | 1.25 / 4.42 | 1.55 / 5.32 | +23 % / +21 % |
| 3D, 6 tetrahedra, 256³ | 6 | 1.15 / 4.12 | 1.17 / 4.21 | 2.85 / 9.95 | 2.5× / 2.4× |
| 2D, 8 triangles, 4096² | 8 | 1.17 / 3.16 | 2.81 / 7.75 | 2.05 / 5.67 | 1.75× / 1.8× |
| 2D, 2 triangles, 4096² | 2 | 1.15 / 3.06 | 3.18 / 10.07 | 6.42 / 18.74 | 5.6× / 6.1× |
| mcrib loop, `setup_simplices` + `rasterize` per step | 210,872 | 2.81 | 2.75 | 2.61 | −7 % |

Host time until `rasterize` returns: (a) 0.45–0.93 ms, (b) 0.16–0.18 ms, (c) 0.14–0.16 ms.

## Decision (proposed by the implementer, accepted by the owner as recommended)

### 1. Launcher: (c), simplex batches
- It is the fastest on the main target (the atlas at both grid sizes, the deformation loop) and
  on small 2D triangles, by 7–20 % against (a) and 5–16 % against (b) in float32. In float64
  (the atlas only) it is 9–10 % ahead of (a); against (b) it leads by 9 % for `locate` and ties
  for `rasterize`.
- `locate` and `rasterize` no longer wait for the stream, so they can be queued behind other work
  and captured in a CUDA graph.
- It needs no temporary of the size of the mesh: (a) and (b) allocate `T + 1` int64 and the
  scan's storage per call.
- **Its cost: it balances by simplex, not by row.** A block cannot pass part of a simplex to
  another block, so a mesh with fewer simplices than blocks (100 to 200 here) keeps only that many
  blocks busy. Against (a): 21–23 % slower with 48 tetrahedra on 256³, 1.8 times with 8 triangles
  on 4096², 2.4–2.5 times with 6 tetrahedra, 5.6–6.1 times with 2 triangles. A mesh of one
  simplex was not measured; one block would do all of it. With 8,192 simplices (the 64-voxel
  triangles) it ties with (a). Nothing was measured between 48 and 8,192 simplices.
- It uses one atomic per batch on a work counter and blocks that stay alive for the whole launch.
  Every voxel still has exactly one writer and the output does not depend on the order in which
  blocks take batches (checked with three batch sizes).

Options for the owner:
1. **(c)** as above (recommended).
2. **(b):** balances by row and does not wait either. Against (a) it is within 1 % for `locate`
   on the atlas, 4–5 % faster for `rasterize`, 2 % slower on the 64-voxel triangles; it does not
   have (c)'s gain. With its fixed chunk it is 2.4 to 3.3 times slower than (a) on the 2 and 8
   triangles (too few rows for its blocks). A scratch variant whose blocks shrink the chunk came
   within 3–13 % of (a) there but was 5–6 % slower on the atlas; not committed.
3. **(a):** the simplest (no atomic, no barrier) and the fastest on every coarse mesh, because its
   launch is sized by the row total; but each call waits for the stream, and on the large meshes
   it is never faster than (b) or (c).
4. **(c), with (a) below some number of simplices.** It would remove (c)'s loss on coarse meshes;
   small meshes would then wait for the stream as in phase 1. The price is two launchers to keep and
   a threshold constant, to be measured between 48 and 8,192 simplices. Not built. Worth it only
   if meshes of fewer than a few thousand simplices on large grids matter to the owner.

### 2. Constants of (c) (ADR 0010 D4: compile-time, no result depends on them)
| Constant | Proposed | Measured alternatives |
|---|---|---|
| threads per block | 128 | 64 with its best batch for the atlas (16) ties there and is 15–28 % slower on the small triangles; 256 with a batch of 64 ties on the atlas and is 22–29 % slower on the small triangles, and with 256 is within 3 % on both; 512 is at least 17 % slower on the atlas |
| `BatchSimplices` | 64 | 16 ties on the atlas and is 30–36 % slower on the small triangles; 256 and 1024 are 4–5 % slower on the atlas and 1–5 % faster on the small triangles |
| `min_batches_per_block` | 16 | on 8,192 triangles: 1 → 1.31 / 3.40, 8 → 1.25 / 3.30, 16 → 1.22 / 3.26, 32 → 1.20 / 3.20; no effect on the 6 and 48 tetrahedra |

The batch a block takes is `min(BatchSimplices, T / (blocks · min_batches_per_block))`, at least
1. This rule is not in ADR 0010: without it 48 tetrahedra went to one block and took 13.5 /
40.2 ms. A value of 32 measured 2 % better than 16 on the one case where the rule acts, but it
would also shorten the batches of meshes of 120,000 to 250,000 tetrahedra (the mcrib run), which
was not measured.

### 3. Row solver (D2): keep `row_span`; do not adopt the reject-first variant
ADR 0010 D2 adopts the division-free reject "if a measurement shows no CPU slowdown". The variant
(`detail::row_span_reject_first`) owns the same voxels, but:
- CPU `locate`: 6–8 % slower on small 2D triangles, 3–5 % faster on the atlas, inconclusive on
  large triangles. CPU `rasterize`: no change (within 2 %).
- GPU `rasterize` on the atlas: 4–8 % slower with every launcher in float32; in float64 7 %
  slower with (a) and unchanged with (b) and (c). GPU `locate`: 5 % faster to 2 % slower.

So the condition is not met and the GPU gains nothing where it matters. Phase 3 removed
`row_span_reject_first` and `detail::solve_row`; the phase-2 commit (`e074ced`) keeps them for
reference.

### 4. Threads per block of the one-thread-per-index kernels
Measured per op on the adult atlas (two builds per value; table in the knowledge file):
`setup_simplices` 0.53 ms at 64–128 against 0.63–0.66 at 256; `count_claims` 7.7 against 8.3–8.6;
`barycentrics` 2.01 at 128, 1.90 at 256, 1.83 at 512; `count_skipped` flat.

Options:
1. **128 for all of them** (recommended): one constant; `barycentrics` loses 6 % against 256 threads.
2. Per kernel: 128, and 512 for `barycentrics` (4 % faster than 256 threads); two constants.
3. Keep 256.

### 5. Work larger than one launch
With (b) or (c) the row kernel has no launch-size limit. The remaining one-thread-per-index
launches cover simplices, simplex indices and voxels; at 128 threads per block one launch holds
2.7 × 10¹¹ of them, which no output buffer reaches (the `simplex_id` of that many voxels takes
1.1 TB). Proposed: keep the `std::runtime_error` there.

If the owner picks (a): its row count can in principle exceed one launch. Then launch the row
kernel in a loop, each launch with a row offset, and make the cap a template parameter of the
launcher so that the benchmark's check runs it with a small cap.

## Follow-up found while measuring: the default memory pool
The default pool of `cudaMallocAsync` (ADR 0012) releases its memory when the stream is
synchronised, so the first allocation of an op after a synchronisation takes about 0.115 ms of
host time, whatever its size. That is most of the 0.14–0.16 ms `rasterize` takes to return with
(c). With the pool's release threshold raised to 64 MiB, `rasterize` returns in 0.02–0.03 ms;
device times change by less than 2 % except `locate` on the 4096² grids (5–6 % faster), and the
loop does not change. Options:
1. **Leave the pool alone and document the fact** (recommended now): the threshold is a setting of
   the process, shared with every other user of the default pool.
2. tetvox raises the threshold of the default pool.
3. tetvox creates its own pool per device (new library state).
4. The caller passes the counter or a workspace (API change; ADR 0009's alternative).

## What acceptance changes (implemented in phase 3)
- `cuda.cu`: `Launcher` becomes `SimplexBatchLauncher<128, 64>`; launchers (a) and (b), the
  reject-first solver and their benchmark candidates are removed; the benchmark keeps its check
  with two batch sizes and its time mode.
- ADR 0006, "No atomics, no sorting, no persistent state": the ownership path uses one atomic per
  batch on a work counter and persistent blocks; still no atomics on the outputs, no sorting.
- ADR 0009, "Only `count_skipped` synchronises … K3's temporary row offsets use
  `cudaMallocAsync`", and ADR 0012, "Whether `locate` and `rasterize` synchronise depends on the
  K3 launcher": `locate` and `rasterize` are asynchronous; their only temporary is the counter.
- `docs/knowledge/rasteriser-cuda.md` ("Which calls wait"), `docs/architecture.md`, the header
  comment of `tetvox/cuda.hpp`.

## Limits of the evidence
- One GPU model (a laptop GPU), one afternoon, mains power. float64 was timed on the atlas only,
  and the constants were tuned in float32.
- No mesh between 48 and 8,192 simplices and no single-simplex mesh was timed.
- The tuning grid ran with `row_span` only, on three meshes.
- Inferred, not tested: that the reject-first `rasterize` is slower because its kernels need more
  registers.
- The two tests that need two GPUs are still skipped (phase 1).
