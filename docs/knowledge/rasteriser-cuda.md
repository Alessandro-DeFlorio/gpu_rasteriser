# The CUDA backend (facts, 2026-12-14)

Code: `csrc/include/tetvox/cuda.hpp`, `csrc/src/cuda.cu`, the private headers
`csrc/src/common.hpp` (helpers shared with the CPU backend), `csrc/src/cuda_common.cuh` (launch
helpers) and `csrc/src/k3_launchers.cuh` (the K3 row procedure and the three candidate launchers),
the `Cuda` overloads in `csrc/bindings/module.cpp` with their device guard
`csrc/bindings/cuda_device_scope.hpp`, `src/tetvox/raster.py`.
Tests: `tests/test_raster_cuda.py` (torch CUDA tensors against the CPU backend) and the check mode
of `benchmarks/k3_launchers` (every launcher candidate against the CPU). Contract: ADR 0012.
State: phases 1 and 2 of brief `I1-cuda-backend`. The public ops run launcher (a); launchers (b)
and (c) and the reject-first row solver are built beside it and measured (section "K3 launchers"
below). The owner chose launcher (c) and accepted every recommendation of ADR 0013 (2026-12-14);
phase 3 applies them, and until then the public ops still run (a) at 256 threads per block.

## How it is built
- **One kernel template.** `for_each_kernel<Body>` runs `body(i)` in thread `i`; every op is a
  functor (`SetupSimplex`, `CountRows`, `RowOfScan`, `BarycentricsOfVoxel`, `CountClaims`,
  `CountSkipped`, `FlagInvalid<Valid>`) queued by the host function
  `detail::for_each<Threads>(n, body, stream)`, which checks the launch with `cudaGetLastError`
  (`cuda_common.cuh`; `cuda.cu` calls it with `threads_per_block`). The kernels of launchers (b)
  and (c) are templates of their own; only the benchmark instantiates them. Nothing is launched
  for `n ≤ 0`: a negative
  simplex count is an empty mesh, as in the CPU loops (`count_skipped` then returns {0, 0}, and
  `locate`/`rasterize` only clear their outputs). Checked with a scratch C++ program against the
  CPU ops; Python cannot pass a negative count, so no committed test covers it.
- **Shared with the CPU** (`csrc/src/common.hpp`, private, not installed): the host argument
  checks and their messages, `voxel_index`, `row_indices`, `Box`/`clipped_box`, `for_each_in_box`,
  `valid_simplex_id`, `valid_vertex` and `setup_simplex_of` (the per-simplex body of
  `setup_simplices`). The grid helpers take the shape as a template parameter: the CPU passes its
  `GridShape` (`std::array`), kernels pass `detail::Extents<D>`, a plain struct, because indexing a
  `std::array` in device code needs `--expt-relaxed-constexpr`. Moving these helpers out of
  `cpu.cpp` left `locate`, `barycentrics`, `rasterize` and `count_claims` with identical machine
  code (instruction streams compared with `objdump`); the `setup_simplices` loops differ by a few
  register moves (308 against 310 instructions for float 3D, same calls and multiplications).
- **`locate` / `rasterize` (launcher (a)).** `cudaMemsetAsync` clears the outputs (bytes `0xFF`
  give −1 in `simplex_id`, zero bytes give 0 in π) → `CountRows` writes the number of rows of each
  simplex's clipped box (0 for a skipped simplex or an empty box) into a `cudaMallocAsync` buffer
  of `T + 1` int64 → `cub::DeviceScan::ExclusiveSum` in place → the last element, the total, is
  read back (`cudaMemcpyAsync` + `cudaStreamSynchronize`) → `RowOfScan`, one thread per row: binary
  search for the simplex, then the row procedure `raster_row`, which all launchers share:
  `load_record`, `row_span`, then one store of the id and, for `rasterize`, `plane_values` +
  `barycentric` and D stores per owned voxel. `detail::raster<Launch, Bary, RejectFirst>` does the
  clears and hands the rows to `Launch`; `cuda.cu` names the launcher and the row solver in one
  place (`Launcher`, `reject_first`).
  The stores are plain: a valid mesh gives each voxel one writer, and a voxel claimed by several
  simplices is unspecified (ADR 0008, 0012), so its id and its π may come from different claimants.
  Rows are numbered in int64. A box that is empty on any axis counts 0 rows.
- **`barycentrics`**: one thread per voxel, after the validation pre-pass.
- **`count_claims`**: `cudaMemsetAsync`, then one thread per simplex walks its clipped box with
  `for_each_in_box` and `owns`, with `atomicAdd`. No scan and no read-back, so it never waits.
- **Validation pre-pass** (`any_invalid`): a kernel stores 1 into a one-int temporary where an
  item is invalid (every writer stores the same value), and the flag is read back. Used for the
  simplex indices (`setup_simplices`) and for `simplex_id` (`barycentrics`).
- **`count_skipped`**: one `atomicAdd` per skipped simplex into two counters, read back.
- **Device guard of the bindings** (`DeviceScope`, ADR 0012 as amended). The binding reads the
  thread's current device (`cudaGetDevice`) and calls `cudaSetDevice` only if the arrays are on
  another one. After the op, `restore()` makes the previous device current again only if the
  scope switched and that device has an active primary context; otherwise the thread stays on the
  arrays' device. Both `cudaSetDevice` calls are checked: a failed restore after a successful op
  raises `RuntimeError`. If the op itself threw, the restore is attempted in the destructor and
  its own failure is dropped, so the op's exception is the one reported.
- **Python wrappers.** Every tensor argument is checked for `requires_grad` (`TypeError`). With
  an explicit `stream`, the torch CUDA outputs a wrapper allocates are passed to
  `Tensor.record_stream` (below).

## Which calls wait for the stream
| Op | Waits | For |
|---|---|---|
| `setup_simplices` | yes, then queues the setup kernel | index validation |
| `count_skipped` | yes | the two counts |
| `locate`, `rasterize` | yes, then queue the row kernel | the row total (launcher (a) only) |
| `barycentrics` | yes, then queues its kernel | `simplex_id` validation |
| `count_claims` | no | — |

An op with nothing to do (no simplices, or an empty grid) neither launches nor waits. Outputs are
complete only once the stream has run: read them on the same stream or synchronise it first. The
same holds between ops: a `SimplexSetup` written on one stream must be complete before it is used
on another.

## Verified results (2026-12-14, dev laptop, `sm_120`)
- **Bit-identical to the CPU backend** (dtype, shape and every byte of every record field of ok
  simplices, every status, the counts, `claims`, `simplex_id`, π from `rasterize` and from
  `barycentrics ∘ locate`), float32 and float64, D = 1, 2, 3: the small meshes of `test_raster.py`,
  Kuhn grids on voxel centres (scales 1–3), the jittered Kuhn grids, one simplex of each status
  (NaN, inf, out of snap range, too wide, degenerate, inverted), the bit-budget boundary and one
  lattice unit beyond it, the 1D snap-range boundary and the next float beyond it, `snap_bits` 0
  and 24, empty meshes and empty grids.
- **Exhaustive exactly-once ownership on the GPU** for the adult mesh and the four distinct infant
  meshes, each on its template grid, and all their outputs equal the CPU's bit for bit.
- The same `ValueError`s as the CPU, raised before anything is written (checked by passing `out=`
  and comparing it afterwards). CPU and CUDA arrays in one call: nanobind's `TypeError`.
- 105 tests in `tests/test_raster_cuda.py`: 103 pass and 2 are skipped because they need two
  GPUs and the laptop has one. So the `ValueError` for arrays on different devices and the
  binding's switch to another device and back are untested: those two tests have never run.
- **Streams.** The ops give the CPU's results inside `with torch.cuda.stream(s):` and with
  `stream=s.cuda_stream`. `count_claims` called on a stream that `torch.cuda._sleep` keeps busy
  for about 0.1 s returns while the stream is still busy, and `out`, read on the default stream,
  still holds its old values then; after the stream has run it holds the claims. So the work is
  queued on the given stream, and a stream created by torch's CUDA runtime is usable from
  tetvox's statically linked one (ADR 0001).
- **No fused multiply-add reaches a result.** The SASS of the per-voxel kernels has only separate
  `FADD`/`FMUL` (`DADD`/`DMUL`): π = (T(t) + f) · scale is an add followed by a multiply, which
  cannot be contracted. The only `DFMA`s are inside the IEEE double division of the setup kernel.
  nvcc contracts a multiply followed by an add by default (`--fmad=true`) and g++ without `-march`
  does not, so a float multiply-add in a shared procedure (ops 7–12) would break bit-identity
  unless one side is told otherwise.

## Kernels: registers and local memory
nvcc 13.5 `-O3`, `sm_120`, from `python scripts/kernel_stats.py` (cuobjdump). **Every kernel has
frame size 0: no local memory.** SASS counts include alignment padding.

| Kernel body | float: registers 1D / 2D / 3D | double | SASS, float 3D |
|---|---|---|---|
| `SetupSimplex` | 40 / 61 / 92 | 43 / 64 / 96 | 1,072 |
| `RowOfScan`, ids only (`locate`) | 34 / 48 / 64 | 34 / 48 / 64 | 872 |
| `RowOfScan`, ids and π (`rasterize`) | 40 / 48 / 72 | 40 / 56 / 80 | 976 |
| `BarycentricsOfVoxel` | 20 / 38 / 40 | 20 / 40 / 40 | 360 |
| `CountClaims` | 40 / 128 / 96 | 40 / 128 / 96 | 184 |
| `CountRows` | 14 / 20 / 24 | same | 72 |
| `FlagInvalid<ValidSimplexId>` | 14 / 18 / 24 | same | 312 |
| `FlagInvalid<ValidVertexIndex>`, `CountSkipped` | 8 | | 32, 56 |
| cub scan (`DeviceScanKernel`, init, empty) | 93, 8, 4 | | 1,448 |

R3's throwaway generic kernels (float, 3D) had 92 registers (setup) and 72 (rows, ids and π), with
1,104 and 928 instructions: the same.

## First timings (adult atlas, 181×217×181, k = 14, dev laptop GPU)
Method: `scratch/i1/first_timings.py` (throwaway, not committed), through the Python API with
torch CUDA tensors and `out=`. A CUDA event is recorded on the stream before and after each call;
10 warm-up calls, then 100; the device is synchronised before each call, so every call starts on an
idle GPU. Milliseconds. "Returns after" is the median wall time until the Python call returns (its
queued work may still run). The CPU column is the same op on numpy arrays in the same process
(14 threads, wall, median of 20). `threads_per_block = 256`. One run per dtype.

| Op | float32 min / median / p95 | float64 median | returns after | CPU float32 median |
|---|---|---|---|---|
| `setup_simplices` | 0.64 / 0.65 / 0.66 | 0.58 | 0.17 | 5.1 |
| `count_skipped` | 0.10 / 0.11 / 0.12 | (no dtype) | 0.13 | — |
| `locate` | 3.63 / 3.83 / 4.00 | 3.79 | 0.22 | 19.4 |
| `rasterize` | 5.30 / 5.98 / 7.47 | 8.03 | 0.48 | 24.6 |
| `barycentrics` | 1.99 / 2.36 / 2.39 | 2.86 | 0.98 | 21.6 |
| `count_claims` | 7.84 / 8.24 / 8.66 | 8.24 | 0.06 | 17.0 |
| `setup_simplices` + `rasterize` | 5.89 / 6.22 / 7.10 | 9.12 | 1.14 | — |

- **Run-to-run spread.** A second run of the same script gave medians within 4 % of these
  (`locate` 3.99, `rasterize` 6.08, `setup_simplices` 0.66), and `count_skipped`, which does not
  depend on the dtype, gave 0.11 ms in one process and 0.21 ms in the next. Treat differences of
  5 % as noise. The pair is the sum of its parts within that spread (float32 6.22 against 6.63,
  float64 9.12 against 8.61).
- **The CPU column is lower than earlier records.** `examples/python/samseg_atlas.py` printed
  10.2 ms (setup) and 22.3 ms (`rasterize`, `out=`) today against 12.3 and 42.6 ms on 2026-12-12
  (`rasteriser-cpu.md`). The machine code of the CPU `rasterize` did not change; the cause was not
  investigated (the laptop's power state is the likely one). Compare CPU and GPU only within one
  run.
- Clears alone (an empty mesh on the same grid): `simplex_id` 0.10 ms, `simplex_id` and π 0.42 ms
  (torch's `fill_(-1)` and `zero_()` on the same two tensors: 0.32 ms).
- `rasterize` returns to Python after 0.48 ms: the clears are queued, and the row count, the scan
  and the read-back are done. That wait is the cost of launcher (a)'s synchronisation.
- `count_skipped` with every simplex skipped (the atlas with flipped orientation, 338,993 atomics
  on one address): 0.10 ms. The per-simplex atomic costs nothing measurable.
- **Call overhead.** On a Kuhn cube with a 3³ grid, a call on torch CUDA tensors takes 20–45 µs of
  wall time per op (`count_claims` 20, `count_skipped` 21, `setup_simplices` 32, `rasterize` 38,
  45 when it also allocates), against 19–69 µs on numpy arrays (46, 19, 50, 48 and 69 for the same
  ops; `scratch/i1/more_timings.py`).
- **Threads per block** (one run each, medians, float32): 64 → `rasterize` 5.60, `locate` 3.68,
  `count_claims` 7.55; 128 → 5.72, 3.92, 7.54; 256 → 5.99, 3.83, 8.16; 512 → 7.29, 3.96, 10.41.
  64–256 are within noise of each other; 512 is slower. Phase 2 measured it per kernel (section
  "K3 launchers" below).
- **Row index arithmetic.** Decomposing the row number with 32-bit divisions when the operands fit
  gave `locate` 3.80 ms against 3.99 in the run before it and left `rasterize` unchanged. That
  difference is no larger than the run-to-run spread of the unchanged code (3.83 to 3.99), so it
  shows no gain; not kept.

## K3 launchers: candidates, benchmark and timings (phase 2, 2026-12-14)
Everything here is measured on the dev laptop (RTX PRO 1000 Blackwell laptop GPU, `sm_120`, 20
multiprocessors, on mains power), in float32 unless float64 is named, in one afternoon. The decision drawn from it
is ADR 0013 (accepted by the owner, 2026-12-14).

### The candidates (`csrc/src/k3_launchers.cuh`)
All three run the same row procedure (`raster_row`) and write the same output. Each is a type
with a static `launch`; `detail::raster<Launch, Bary, RejectFirst>` selects one at compile time.

| | (a) `ScanLauncher<Threads>` | (b) `RowChunkLauncher<Threads, ChunkRows>` | (c) `SimplexBatchLauncher<Threads, BatchSimplices>` |
|---|---|---|---|
| Rows found by | row counts of all simplices, `cub` exclusive scan | the same scan | per batch: row counts of the batch's simplices, scanned in shared memory by thread 0 |
| Rows handed out | one thread per row, launch sized by the total read back | persistent blocks take `ChunkRows` rows per `atomicAdd`; the total is read on the device | persistent blocks take a batch of simplices per `atomicAdd`; thread i takes rows i, i + Threads, … of the batch |
| Simplex of a row | binary search over all simplices | binary search over all simplices | binary search over the batch, in shared memory |
| Temporaries | `T + 1` int64, scan storage | `T + 1` int64, scan storage, one counter | one counter (8 bytes) |
| Waits for the stream | once (the total) | no | no |
| Blocks | `ceil(rows / Threads)`, at most 2³¹ − 1 | occupancy query × multiprocessors | the same, at most one per batch |
| Barriers | none | 2 per chunk | 4 per batch |

- **Small meshes in (c).** The batch is `min(BatchSimplices, T / (blocks · min_batches_per_block))`,
  at least 1, so that a mesh with few simplices is still spread over the blocks. Without this
  rule, 48 tetrahedra covering 256³ voxels all went to one block: `locate` 13.5 ms and `rasterize`
  40.2 ms against 1.15 and 4.20 ms with (a) in the same run. With it: 1.55 and 5.32 ms.
- **(c) balances by simplex, (a) and (b) by row.** A block of (c) cannot give part of a simplex
  to another block, so a mesh with fewer simplices than blocks keeps only that many blocks busy.
  The coarse cases below show it.
- **(b) with a fixed chunk needs many more rows than blocks × chunk.** Two triangles on 4096² have
  8,192 rows, 16 chunks of 512: 16 of the 180 blocks do all the work (2.8 and 3.3 times (a)'s
  time, below). The host cannot size the launch, since only the device knows the row total.
- **Resident blocks** (occupancy query × 20 multiprocessors, 128 threads, scratch program): (c)
  200 in 1D, 180 (`locate`) and 160 (`rasterize`) in 2D, 120 in 3D float, 120 and 100 in 3D
  double; (b) 240 and 200, 180, 140 and 120, 140 and 100.
- The persistent blocks and their work counter follow Laine & Karras 2011 and Laine et al. 2020
  (cited in the header; no code of theirs is used, ADR 0010 D5).
- **No kernel uses local memory**: all 281 kernels of the benchmark object have frame size 0
  (`scripts/kernel_stats.py`). Registers per thread, float 1D / 2D / 3D (double 3D in brackets),
  at the compared constants:

  | Kernel | ids only (`locate`) | ids and π (`rasterize`) | same with reject first |
  |---|---|---|---|
  | (a) `RowOfScan` | 34 / 48 / 64 (64) | 40 / 48 / 72 (80) | 34 / 44 / 56 (56) and 40 / 58 / 80 (84) |
  | (b) `row_chunks_kernel` | 40 / 54 / 72 (72) | 46 / 56 / 80 (88) | 40 / 56 / 64 (64) and 44 / 64 / 92 (94) |
  | (c) `simplex_batches_kernel` | 46 / 56 / 80 (80) | 48 / 60 / 80 (90) | 44 / 56 / 64 (64) and 46 / 68 / 92 (96) |

### The benchmark (`benchmarks/k3_launchers.cu`)
Built with `-DTETVOX_BUILD_BENCHMARKS=ON` (needs CUDA and zlib). Two modes.

**`k3_launchers check`** (run by `scripts/check.sh`, 3 s): `locate` and `rasterize` of 14
candidates against the CPU `rasterize`, every byte of `simplex_id` and π, on outputs filled with
`0x5A` first. Candidates: (a); (b) with 512, 100 and 1000 rows per chunk; (c) with batches of 64
and 3 simplices at 128 threads and of 200 simplices at 64 threads; each with `row_span` and with
the reject-first row solver. The CPU loops with the reject-first solver are compared too. Meshes,
for D = 1, 2, 3 and both dtypes: a Kuhn grid on voxel centres, a jittered Kuhn grid, the same grid
shifted by −2.5 voxels on a smaller grid (clipped on every side), and a coarse jittered grid of
2^D cubes (fewer simplices than blocks). Negative control: with the last row of each chunk and of
each batch skipped and the reject test moved by one voxel, the check failed for every (b), (c)
and reject-first candidate and for none of the plain (a) runs.

**`k3_launchers time [launchers] [tune] [cpu] [loop]`** (by hand, 3 minutes for all):
- Each call is timed with two CUDA events recorded on the stream around it, so waiting inside
  the call ((a)'s read-back) is inside the interval.
- 60 timed repetitions per candidate, after at least 5 untimed ones lasting at least 1 s. The
  untimed ones load each kernel's module (see "Facts found while building") and bring the GPU
  from its idle state (P8, 180 MHz, 5–7 W) to its working state (P1, about 40 W, 54–62 °C and
  2.0–2.7 GHz when read right after a run).
- Within a repetition every candidate runs once, in a new random order each time (fixed seed).
- Each candidate's output is compared with the CPU `rasterize` before it is timed.
- "clear only" is `locate`/`rasterize` with a launcher that launches nothing: the cost of the
  `cudaMemsetAsync` calls.
- Cases: the adult atlas on its template grid, in float32 and in float64; the adult atlas with
  every axis stretched to a
  256³ grid; jittered 2D Kuhn grids on 4096² with legs of 4 and of 64 voxels (jitter ±15 % of the
  leg); coarse Kuhn grids of 1 and 2^D cubes covering the whole grid, that is 6 and 48 tetrahedra
  on 256³ and 2 and 8 triangles on 4096² (not in the brief; added to show how the launchers
  balance; the triangles are the long-row case of R3's open question 3); a 100-step deformation
  loop on the mcrib run (`setup_simplices` + `rasterize` per step into the same buffers,
  positions `(1 − s)·start + s·final` prepared on the device).
- The CPU comparison of the two row solvers uses the library's loops (`csrc/src/cpu_raster.hpp`)
  instantiated twice in one translation unit built by g++, shared output buffers, 60 rounds in
  random order; the public `tetvox::cpu` ops run as a third variant, as a control.
- **Spread.** The whole `time` mode was run five times within 20 minutes. For the GPU tables the
  medians of the five runs lie within 1 % of each other for most rows and within 2.3 % for all.
  Differences below 2 % are ties. The same candidate measures 2–3 % lower in the tuning table
  than in the comparison table of the same run (other candidates around it), so compare within
  a table. p95 is 8–12 % above the median. CPU medians moved by up to 11 % between runs on the
  atlas, and in one run the large triangles took 27 % longer on the CPU than in the other four;
  the CPU comparison therefore uses the ratio within a run.
- **Not covered:** another GPU, float64 on any mesh but the atlas, battery power, a cold
  machine, another day
  (CPU timings on this laptop moved 40 % between days in phase 1).

### Results: the three launchers (medians of five runs, ms, `locate` / `rasterize`)
Compared constants: (a) 128 threads; (b) 128 threads, 512 rows; (c) 128 threads, 64 simplices, at
least 16 batches per block.

| Case | simplices | clear only | (a) | (b) | (c) | (c) against (a) |
|---|---|---|---|---|---|---|
| adult atlas, 181×217×181 | 338,993 | 0.14 / 0.32 | 4.05 / 5.23 | 4.07 / 5.02 | 3.75 / 4.56 | −7 % / −13 % |
| adult atlas, float64 | 338,993 | 0.14 / 0.55 | 3.98 / 7.79 | 3.97 / 6.99 | 3.62 / 6.99 | −9 % / −10 % |
| adult atlas stretched to 256³ | 338,993 | 0.25 / 0.75 | 6.62 / 9.35 | 6.69 / 8.84 | 5.99 / 7.98 | −10 % / −15 % |
| 2D, 4-voxel triangles, 4096² | 2,097,152 | 0.25 / 0.56 | 3.75 / 4.77 | 3.59 / 4.57 | 3.01 / 4.15 | −20 % / −13 % |
| 2D, 64-voxel triangles, 4096² | 8,192 | 0.25 / 0.56 | 1.23 / 3.23 | 1.26 / 3.30 | 1.21 / 3.24 | tie |
| 3D, 48 tetrahedra, 256³ | 48 | 0.25 / 0.75 | 1.26 / 4.38 | 1.25 / 4.42 | 1.55 / 5.32 | +23 % / +21 % |
| 3D, 6 tetrahedra, 256³ | 6 | 0.26 / 0.75 | 1.15 / 4.12 | 1.17 / 4.21 | 2.85 / 9.95 | 2.5× / 2.4× |
| 2D, 8 triangles, 4096² | 8 | 0.25 / 0.56 | 1.17 / 3.16 | 2.81 / 7.75 | 2.05 / 5.67 | 1.75× / 1.8× |
| 2D, 2 triangles, 4096² | 2 | 0.25 / 0.56 | 1.15 / 3.06 | 3.18 / 10.07 | 6.42 / 18.74 | 5.6× / 6.1× |
| mcrib loop, one step (141×169×144) | 210,872 | | 2.81 | 2.75 | 2.61 | −7 % |

- **float64** (the atlas only; three later runs, 17:53–17:56): `rasterize` of (b) and (c) tie,
  10 % below (a); `locate` of (c) is 9 % below both. So (c) keeps its lead over (a), but not over
  (b) for `rasterize`. The float64 `rasterize` kernels of (b) and (c) need 88 and 90 registers
  against 80 and keep 100 blocks resident instead of 120.
- The two rows of 2 and 8 triangles come from three later runs of the `launchers` section
  (17:36–17:39); the other rows of those runs are within 1.5 % of the table. In five further runs
  (c) took 2.16 / 6.02 on the 8 triangles (6 % more), and (b)'s times on these two cases vary
  within a run (minimum 1.87 / 4.26 against the median 3.18 / 10.07 on the 2 triangles).
- (b) against (a): `locate` within 1 % on the atlas, `rasterize` 4–5 % faster; 4 % faster on the
  small triangles; 2 % slower on the large ones; 2.4 to 3.3 times slower on the 2 and 8 triangles.
- **(a) is the fastest on every coarse case**: its launch is sized by the row total it read back,
  one thread per row.
- A mesh of one simplex was not measured. By construction one block of (c) would do all of it.
- **Scratch variants of (b) with a run-time chunk** (not committed; the block computes the chunk
  from the row total and the block count). With `clamp(rows / blocks, Threads, ChunkRows)`:
  1.90 / 5.53 on the 2 triangles and 1.47 / 4.02 on the 8 (three runs). With
  `clamp(rows / blocks, 1, ChunkRows)`: 1.19 / 3.47 and 1.28 / 3.55 (two runs), that is 3–7 %
  (`locate`) and 11–13 % (`rasterize`) above (a). Both variants made (b) 5–6 % slower on the atlas
  (4.28–4.30 / 5.33–5.34, and 7.04–7.06 / 9.37–9.41 at 256³), where the chunk stays 512; the
  cause was not investigated.
- **Host time until `rasterize` returns** (two runs): (a) 0.45 ms on the atlas and 0.65–0.93 ms
  in the other cases; (b) 0.16–0.18 ms; (c) 0.14–0.16 ms. (a) waits for the clears, the row
  counts and the scan. Of the 0.15 ms of (b) and (c), about 0.12 ms is one `cudaMallocAsync`
  (below).
- **What (a)'s read-back costs in the loop.** One step takes 2.81 ms with (a) and 2.75 ms with
  (b), which differs from (a) only in how the row kernel is launched: 0.06 ms, 2 %. The host time
  of a whole loop, per step, is 2.90, 2.83 and 2.62 ms for (a), (b), (c). `setup_simplices` waits
  once per step in all three (index validation), so the host never runs ahead of the device by
  more than a step with any launcher.

### Tuning (medians of five runs, ms, `locate` / `rasterize`, row solver `row_span`)
| | adult atlas | 2D, 4-voxel triangles | 2D, 64-voxel triangles |
|---|---|---|---|
| (a) 64 / 128 / 256 / 512 threads | 3.95 / 5.13, 3.97 / 5.16, 4.09 / 5.75, 4.43 / 8.12 | 3.57 / 4.57, 3.59 / 4.59, 3.63 / 4.63, 4.36 / 5.42 | 1.26 / 3.30 for all four |
| (b) 64 threads; 64, 256, 1024 rows | 4.23 / 5.30, 3.96 / 4.90, 4.04 / 4.88 | 3.72 / 4.64, 3.45 / 4.46, 3.44 / 4.51 | 1.26 / 3.29, 1.30 / 3.35, 1.33 / 3.41 |
| (b) 128 threads; 128, 512, 2048 rows | 4.39 / 5.52, 4.00 / 4.95, 4.04 / 4.86 | 3.78 / 4.76, 3.48 / 4.50, 3.41 / 4.48 | 1.25 / 3.29, 1.30 / 3.37, 1.33 / 3.44 |
| (b) 256 threads; 256, 1024, 4096 rows | 5.07 / 5.84, 4.31 / 5.06, 4.10 / 4.90 | 4.05 / 5.21, 3.69 / 4.73, 3.60 / 4.62 | 1.25 / 3.29, 1.29 / 3.37, 1.33 / 3.44 |
| (b) 512 threads; 512, 2048, 8192 rows | 7.27 / 8.01, 5.70 / 6.42, 5.14 / 5.90 | 4.36 / 5.67, 3.86 / 5.01, 3.73 / 4.81 | 1.27 / 3.29, 1.31 / 3.40, 1.42 / 3.75 |
| (c) 64 threads; 16, 64, 256, 1024 simplices | 3.65 / 4.46, 3.82 / 4.79, 3.79 / 4.76, 4.12 / 5.07 | 3.64 / 4.61, 2.93 / 3.88, 2.79 / 3.81, 3.27 / 4.28 | 1.23–1.25 / 3.27–3.29 |
| (c) 128 threads; 16, 64, 256, 1024 simplices | 3.66 / 4.43, 3.62 / 4.46, 3.76 / 4.69, 3.77 / 4.70 | 3.88 / 5.21, 2.85 / 4.00, 2.73 / 3.80, 2.81 / 3.87 | 1.24–1.25 / 3.29–3.30 |
| (c) 256 threads; 16, 64, 256, 1024 simplices | 4.16 / 4.89, 3.68 / 4.47, 3.70 / 4.59, 3.82 / 4.75 | 7.32 / 8.54, 3.68 / 4.88, 2.90 / 3.98, 2.89 / 3.88 | 1.25 / 3.29–3.31 |
| (c) 512 threads; 16, 64, 256, 1024 simplices | 7.07 / 7.71, 4.96 / 5.71, 4.47 / 5.22, 4.75 / 5.70 | 13.87 / 14.65, 4.72 / 6.01, 3.47 / 4.74, 3.08 / 4.11 | 1.25–1.26 / 3.31–3.32 |

- 64 and 128 threads per block are the best for every launcher; 512 is the worst.
- (b) wants a chunk of at least 4 blocks' worth of rows.
- (c)'s best batch depends on the rows per simplex: 16–64 simplices on the atlas (31 rows per
  tetrahedron: 10.6 M rows, R4), 256 on the small triangles (about 5 rows each). 128 threads with 64 simplices is
  the best on the atlas and 4–5 % behind the best on the small triangles; 256 simplices is the
  reverse. On the large triangles the small-mesh rule sets the batch, so the row is flat.
- **`min_batches_per_block`** (launcher (c), 128 threads, 64 simplices; (a) in the same table:
  1.24 / 3.25 on the large triangles):

  | at least … batches per block | 1 | 2 | 4 | 8 | 16 | 32 |
  |---|---|---|---|---|---|---|
  | 2D, 64-voxel triangles (8,192) | 1.31 / 3.40 | 1.28 / 3.40 | 1.27 / 3.35 | 1.25 / 3.30 | 1.22 / 3.26 | 1.20 / 3.20 |
  | 3D, 48 tetrahedra | 1.50 / 5.21 | 1.51 / 5.22 | 1.51 / 5.21 | 1.51 / 5.22 | 1.50 / 5.21 | 1.50 / 5.20 |
  | 3D, 6 tetrahedra | 2.73 / 9.46 | the same for every value | | | | |

  With the 120 resident blocks of the 3D float kernels, 16 shortens the batch of meshes below
  122,880 simplices and 32 of meshes below 245,760, which includes the mcrib mesh (210,872).

### Row solver with the reject first (ADR 0010 D2)
`detail::row_span_reject_first` (`tetvox/raster.hpp`) tests, before any division, whether the
largest t_j over the row's clipped range is negative for some face. It owns the same voxels as
`row_span` (checked bit for bit on the CPU and on every launcher, above). Reject first against
`row_span`, medians:

| | `locate` | `rasterize` |
|---|---|---|
| CPU, adult atlas (five runs) | −2.5 to −4.6 % | +0.3 to +1.0 % |
| CPU, 2D, 4-voxel triangles | +5.9 to +7.6 % | −0.1 to +1.7 % |
| CPU, 2D, 64-voxel triangles | −2.5 to +3.6 % | −0.5 to +1.0 % |
| CPU control: the same code built twice | −2.1 to +0.9 % | −1.6 to +3.8 % (one outlier; else within 0.6 %) |
| GPU (a), adult atlas / 256³ / small triangles | +1 % / +2 % / −1 % | +8 % / +8 % / +5 % |
| GPU (b) | −3 % / −2 % / +1 % | +7 % / +8 % / +1 % |
| GPU (c) | −5 % / −2 % / −1 % | +4 % / +6 % / +2 % |
| GPU, large triangles and coarse meshes, all launchers | within 2 % | within 1 % |
| GPU, adult atlas in float64, (a) / (b) / (c) | −2 % / −3 % / −4 % | +7 % / −1 % / −1 % |
| GPU, mcrib loop step (`setup_simplices` + `rasterize`), (a) / (b) / (c) | | +3 % / +2 % / +2 % |

- CPU medians of the first run: adult atlas `locate` 21.0 → 20.1 ms, `rasterize` 25.5 → 25.6 ms;
  small triangles `locate` 16.3 → 17.4 ms, `rasterize` 22.9 → 22.9 ms.
- So the CPU `locate` gets slower where few rows are empty (small triangles) and faster on the
  atlas, where 69.9 % of the rows are empty (R4); `rasterize` does not change on the CPU.
- On the GPU the sign follows the register count (table above): with the reject, the `locate`
  kernels need fewer registers and the `rasterize` kernels more. **Inferred, not tested:** that
  the register count acts through the number of resident blocks, and that the saved divisions
  bring little because a warp runs the division code as long as one of its 32 rows needs it.

### Threads per block of the one-thread-per-index kernels
Adult atlas, float32, Python API with CUDA events, 60 calls, medians in ms, two builds of each
value (`scratch/i1/tpb_timings.py`, not committed):

| `threads_per_block` | `setup_simplices` | `count_skipped` | `barycentrics` | `count_claims` |
|---|---|---|---|---|
| 64 | 0.53, 0.53 | 0.12, 0.12 | 2.00, 2.00 | 7.69, 7.73 |
| 128 | 0.53, 0.54 | 0.11, 0.11 | 2.01, 2.02 | 7.72, 7.78 |
| 256 (current) | 0.66, 0.63 | 0.12, 0.11 | 1.92, 1.89 | 8.64, 8.34 |
| 512 | 0.72, 0.70 | 0.11, 0.11 | 1.83, 1.83 | 10.50, 10.53 |

`setup_simplices` and `count_claims` are fastest at 64–128 (17 % and 8–10 % below 256);
`barycentrics` is fastest at 512 (4 % below 256, 9 % below 128). `threads_per_block` is still 256
for all of them.

### Facts found while measuring
- **`cudaMallocAsync` is slow after a synchronisation.** The device's default memory pool has a
  release threshold of 0 bytes, so it gives freed memory back when the stream is synchronised.
  The next `cudaMallocAsync` then takes 115 µs of host time (8 bytes or 2.7 MB alike), against
  0.2 µs when nothing was synchronised in between, and 0.4 µs after
  `cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, 64 MiB)` (scratch programs).
  Every tetvox op that allocates a temporary pays this once per call when the caller
  synchronised since the last call; the benchmark does so after every timed call. With the
  threshold raised in the benchmark (one run), `rasterize` of (b) and (c) returns after 0.02–0.03
  ms instead of 0.14–0.16 ms and (a) after 0.38 instead of 0.45 ms; device times change by less
  than 2 %, except `locate` on the 4096² grids (5–6 % faster for every launcher, where the clear
  is shorter than the allocation). The ranking of the launchers does not change. The owner decided that tetvox leaves the
  pool alone and documents this cost (ADR 0013, 2026-12-14); a caller who minds can raise the
  default pool's release threshold.
- `cudaOccupancyMaxActiveBlocksPerMultiprocessor` costs 0.07 µs per call and
  `cudaDeviceGetAttribute` 0.01 µs, so the block count is queried on every call and not cached.
  A 128-thread block of the scratch kernel fits 12 times per multiprocessor.
- nvcc 13.5 compiles the 281 kernels of the benchmark in 40 s. A `__global__` function template
  with a static `__shared__` array sized by a template parameter works, and so does a kernel
  template instantiated in two translation units (the library and the benchmark).
- `atlases/adult_template/atlas_adult.npz` holds deflated entries (the mcrib meshes are stored),
  so the benchmark's reader needs zlib; CMake finds the conda env's zlib without hints.

## Facts found while building
- **The DLPack export does not stop `requires_grad=True` tensors** (nanobind 3.1.0, torch
  2.12.1). `Tensor.__dlpack__()` raises `BufferError: Can't export tensors that require gradient,
  use tensor.detach()`, but nanobind's ndarray caster swallows that error and falls back to the
  legacy `torch.utils.dlpack.to_dlpack(tensor)`, which exports without checking (`nb_ndarray.cpp`,
  "Try the function to_dlpack()"). `_core` alone therefore runs on the data and returns tensors
  without a graph. **Settled by the owner, 2026-12-14 (ADR 0012, amendment):** the Python wrappers
  raise `TypeError("<argument> requires grad; pass tensor.detach()")` for every torch tensor
  argument that requires grad (inputs, fields of a setup, `out=`), on both backends, before
  `_core` is called. Tested on CPU and CUDA tensors.
- **An explicit `stream` and torch's allocator** (review finding, 2026-12-14). torch allocates a
  wrapper's outputs on its current stream and hands the memory of a dropped tensor to the next
  allocation on that stream at once, while a kernel queued on the explicit stream may still be
  writing it. The wrappers therefore call `Tensor.record_stream` on the CUDA outputs they
  allocate when `stream` is given: torch then holds a dropped block back until the work that
  stream had at that moment is done. Recording was chosen over allocating on the explicit stream
  because the tensors stay at home on torch's current stream, where the caller goes on using
  them; allocated on the explicit stream they would have the mirror problem (dropped, then
  reused by the next call on that stream while the caller's stream still reads them). Tensors
  the caller passes (inputs, `out=`) are not recorded: that stays the caller's job. Details:
  - `torch.cuda.ExternalStream(0)` is a new stream, not the default one (its `cuda_stream` is not
    0), so handle 0 is recorded as `torch.cuda.default_stream(device)`.
  - Observable without timing: `torch.cuda.memory_stats()["active_bytes.all.current"]` keeps
    counting a dropped block that waits for a stream, until the stream has run and torch next
    allocates (it looks for finished blocks only then). The tests use it.
  - Cost on that path: 3.3 µs for the `ExternalStream` object, once per call, and 0.5 µs per
    output. Recording the stream a block was allocated on does nothing.
- **The first launch of a kernel can make another stream wait** (CUDA's lazy module loading). In
  a fresh process, with a stream kept busy for 0.1 s, the first `count_claims` of the process
  queued on that stream returned at once (0.12 ms), but the next read-back on the default stream
  then took 89–100 ms: it waited for the busy stream. After one earlier `count_claims` call, or
  with `CUDA_MODULE_LOADING=EAGER`, the read-back took 0.1 ms. Tests and benchmarks that reason
  about streams must first call each op once.
- **Reading the primary-context state without the driver library** (scratch program with the
  static runtime; no CUDA library in `ldd`). `cudaGetDriverEntryPointByVersion` returns
  `cuDeviceGet` and `cuDevicePrimaryCtxGetState`, also before any other runtime call. The version
  argument must not exceed the installed driver's: `CUDART_VERSION` (13050) gives
  `cudaErrorInvalidValue` on driver 580 (CUDA 13.0), so the guard passes the versions that
  introduced the functions (2000 and 7000, as in `<cudaTypedefs.h>`). In a fresh process the
  context of device 0 is inactive after `cudaGetDevice` and after a `DeviceScope` on device 0,
  and active after `cudaSetDevice(0)`: the runtime of CUDA 13.5 creates the context in
  `cudaSetDevice`. A process that has only done that holds 84 MiB of GPU memory (`nvidia-smi`).
  A lookup plus a query takes 0.12 µs. **Not exercised:** the switch to another device and the
  restore, which need two GPUs.
- **C++ sources need the toolkit's include directory.** nvcc finds `<cuda_runtime_api.h>` itself;
  g++ compiling `module.cpp`, or a consumer's `.cpp` that includes `tetvox/cuda.hpp`, does not,
  even in a project that enables CUDA. `tetvox_core` therefore links `CUDA::toolkit` PUBLIC
  (include and link directories only, no library) and `tetvoxConfig.cmake` calls
  `find_dependency(CUDAToolkit)` (`build.md`). Verified with a scratch C++ consumer of the
  installed package calling `tetvox::cuda::count_skipped`.
- nvcc 13.5 accepts functor types from an unnamed namespace as arguments of a `__global__`
  function template, and a generic lambda inside a `__device__` function passed to a
  `__host__ __device__` template (`for_each_in_box`), without `--extended-lambda` and without
  warnings.
- `cub::DeviceScan::ExclusiveSum` (CCCL 3.5, shipped with CUDA 13.5) still has the two-call form
  with a stream; it scans in place and does not wait for the stream.

## Owner decisions on phase 1 (2026-12-14)
- `threads_per_block = 256` for every kernel (numbers above): kept by the owner until phase 2
  tunes it with the launcher.
- One launch holds at most 2³¹ − 1 blocks, about 5.5·10¹¹ work items at 256 threads. `for_each`
  throws `std::runtime_error` beyond that. Only the row count of launcher (a) on a heavily
  overlapping mesh could reach it; candidates (b) and (c) have no such limit. Left as it is by
  the owner until the launcher is chosen; decided in phase 2 or 3 if (a) wins.
- Tensors that require grad: rejected with `TypeError` (above; ADR 0012, amendment).

## Owner decisions on phase 2 (2026-12-14; ADR 0013, accepted as recommended)
Phase 3 applies all of these.
- Launcher (c) (simplex batches) for `locate` and `rasterize`, at 128 threads per block, batches
  of 64 simplices and `min_batches_per_block = 16`. Launchers (a) and (b) are removed; they stay
  in commit `e074ced`. Its known cost, a 2–6× slowdown against (a) on meshes of fewer than about
  50 simplices on large grids, is accepted. The fallback to (a) below a simplex count was not
  chosen.
- D2: `row_span` stays; the reject-first solver is removed.
- 128 threads per block for every one-thread-per-index kernel (`setup_simplices`,
  `count_skipped`, the validation pre-passes, `barycentrics`, `count_claims`).
- Work larger than one launch keeps the `std::runtime_error`, which no real output reaches.
- `TETVOX_BUILD_BENCHMARKS` (default OFF) and zlib in the dev env stay.
- The default memory pool is left alone; its cost of about 0.115 ms of host time per op after a
  synchronisation is documented.

## Error checking of CUDA API calls (internal)
- CUDA API calls other than launches are checked like launches and raise the same
  `std::runtime_error("CUDA error: …")`: `cudaMallocAsync`, `cudaMemsetAsync`, `cudaMemcpyAsync`
  and `cudaStreamSynchronize` in the ops, `cudaGetDevice`, `cudaSetDevice` and the driver lookup
  in the binding's device guard. Two calls are not checked: `cudaFreeAsync` in the destructor of
  a temporary buffer, and the restore of the device after an op that threw.
