# The CUDA backend (2026-12-23)

The six raster ops, [forward interpolation](#forward-interpolation), its
[value and barycentric gradients](#interpolation-gradients) and the
[geometry gradients](#geometry-gradients) in `tetvox/cuda.hpp`
run on the current device and caller-supplied stream.
`cuda.cu` and `cpu.cpp` use the same per-element procedures in `tetvox/raster.hpp`.
The Python wrappers in `src/tetvox/raster.py` and `src/tetvox/interpolation.py` call the CUDA overloads in
`csrc/bindings/module.cpp`. ADR 0012 covers device selection, validation and allocations.
ADR 0013 selects the K3 launcher and records the performance trade-offs.

See the [Phase 3D integration report](cuda-interpolation-integration.md) for whole-step
wall and event times, full-chain error, the three-GPU pool and layout comparisons,
fixture-specific float64 guards and R6 controls. The measurements below describe
the individual operations at their respective implementation phases. The fused SAMSEG cost
(`accumulate_samseg`, op 12) shares the launch helpers described here. Its measurements are in the
[SAMSEG notes](samseg-data-term-benchmark.md#the-shipped-operation-phase-5b-measured-2026-12-23).

## How it is built
- **One thread per index.** `detail::for_each` in `csrc/src/cuda_common.cuh` launches
  `for_each_kernel<Body>` with 128 threads per block for setup, both validation passes, skipped
  counts, barycentrics, claims and interpolation. It checks `cudaGetLastError` after launch. A non-positive
  count launches nothing. More than 2³¹ − 1 blocks (about 2.7·10¹¹ items) raises
  `std::runtime_error`. The K3 row count has no such limit. `check_launch_size` holds this
  test. An op that queues a memset before its launches calls it first for every launch
  size, so that a failure leaves the output untouched (ops 8, 10 and 11, ADR 0017).
- **Whole warps.** `detail::for_each_thread` launches `for_each_thread_kernel<Body>` with the
  same block size and limit, and calls the body on every thread of the blocks that cover
  the count, also past it. The body tests its own range. A body that uses warp collectives
  (`__ballot_sync`, `__shfl_down_sync` with the full mask) needs this, so that all 32 lanes
  of a tail warp reach them. Blocks hold whole warps (`static_assert`), so thread t of a
  launch is lane t mod 32. Op 9 uses it for its [lane kernel](#kernel-tuning-of-ops-79).
- **Shared with the CPU** (`csrc/src/common.hpp`, private, not installed): the host argument
  checks and their messages, `voxel_index`, `row_indices`, `Box`/`clipped_box`, `for_each_in_box`,
  `valid_simplex_id`, `valid_vertex` and `setup_simplex_of` (the per-simplex body of
  `setup_simplices`). The grid helpers take the shape as a template parameter: the CPU passes its
  `GridShape` (`std::array`), kernels pass `detail::Extents<D>`, a plain struct, because indexing a
  `std::array` in device code needs `--expt-relaxed-constexpr`. Moving these helpers out of
  `cpu.cpp` left `locate`, `barycentrics`, `rasterize` and `count_claims` with identical machine
  code (instruction streams compared with `objdump`); the `setup_simplices` loops differ by a few
  register moves (308 against 310 instructions for float 3D, same calls and multiplications).
- **`locate` and `rasterize`.** `cudaMemsetAsync` clears the outputs (−1 for ids, 0 for π).
  Both ops use `detail::Launcher` from `csrc/src/k3_launchers.cuh`, the same alias as the
  benchmark. It selects `SimplexBatchLauncher<128, 64>`, launcher (c). The occupancy query
  times the multiprocessor count gives the number of resident blocks. Zero capacity raises
  `std::runtime_error` before division. With T simplices and R resident blocks, the batch size
  is `max(1, min(64, T / (16 * R)))` using integer division. At most one block per batch
  launches. This targets 16 batches per block on smaller meshes.
- Each persistent block claims consecutive simplices with one `atomicAdd` per batch on the only
  global temporary, an 8-byte work counter. The block counts clipped box rows (zero for a
  skipped simplex or an empty box), then thread 0 scans the counts in shared memory. Each
  thread takes every 128th row and finds its simplex by binary search within the batch.
  `raster_row` uses `load_record` and `row_span`, writes the id and, for `rasterize`,
  computes π with `plane_values` and `barycentric`. The output stores rely on the ownership
  precondition below. There is no global scan, host readback or sorting.
- **`barycentrics`**: one thread per voxel, after the validation pre-pass.
- **`count_claims`**: `cudaMemsetAsync`, then one thread per simplex walks its clipped box with
  `for_each_in_box` and `owns`, with `atomicAdd`. No scan and no read-back, so it never waits.
- **Validation pre-pass** (`any_invalid`). Only invalid entries execute `atomicExch(flag, 1)`.
  Concurrent plain stores race even if they all write 1. Both the vertex index check in
  `setup_simplices` and the `simplex_id` check in `barycentrics` read back a single zero-initialised
  flag before queuing any output writes.
- **`count_skipped`**: one `atomicAdd` per skipped simplex into two counters, read back.
- **Device guard of the bindings** (`DeviceScope`, ADR 0012 as amended). The binding reads the
  thread's current device (`cudaGetDevice`) and calls `cudaSetDevice` only if the arrays are on
  another one. After the op, `restore()` makes the previous device current again only if the
  scope switched and that device has an active primary context; otherwise the thread stays on the
  arrays' device. Both `cudaSetDevice` calls are checked: a failed restore after a successful op
  raises `RuntimeError`. If the op itself threw, the restore is attempted in the destructor and
  its own failure is dropped, so the op's exception is the one reported.
- **Python wrappers.** Every tensor argument is checked for `requires_grad` (`TypeError`). For
  newly allocated torch CUDA outputs, `_prepare_outputs` handles both earlier and later uses of
  recycled storage on explicit streams (see the allocator notes below).

## Ownership precondition

CUDA `locate` and `rasterize` require **at most one claim per voxel centre** among the
simplices remaining after snapping and skipping. Unowned voxels and holes are allowed. The
tie-break handles shared faces of a valid tiling. Multiple claims race on K3's ordinary stores
and are unsupported. No winner, agreement between IDs and weights, or CPU/GPU parity is
guaranteed. The original unspecified-result wording in ADR 0008 and ADR 0012 covers the CPU's
relaxed atomic stores. [ADR 0014](../decisions/0014-cuda-ownership.md) clarifies the
CUDA restriction.

`setup_simplices` flags nonpositive snapped determinants and `count_skipped` reports them.
Two identical positively oriented simplices can have zero skips and claim the same centres.
If needed, run the atomic diagnostic `count_claims(setup, shape)` directly and check for
counts above 1 **before** calling either ownership op. Neither op checks for overlap.

The geometry ops return no energy. A future optimiser should reject a folded or collapsed
trial with `+inf` before launching ownership rasterisation (ADR 0005, R2 §A2). A later penalty
cannot prevent the race. The prior and its choice of snapped or original geometry remain open.

## Which calls wait for the stream
| Op | Host waits | For |
|---|---|---|
| `setup_simplices` | yes, then queues the setup kernel | index validation |
| `count_skipped` | yes | the two counts |
| `locate`, `rasterize` | no | — |
| `barycentrics` | yes, then queues its kernel | `simplex_id` validation |
| `count_claims` | no | — |
| `interpolate` | no | host metadata and overlap checks only |
| `interpolate_vjp_values`, `interpolate_vjp_bary` | no | host metadata and overlap checks only |
| `simplex_moments`, `vertex_grad` | no | host metadata and overlap checks only |
| `accumulate_samseg` | yes, after queuing its kernel | the cost |

An empty grid needs no work. With an empty mesh, `locate`, `rasterize` and `count_claims`
still clear the grid. Read outputs on the same stream or synchronise before using them on
another stream. This also applies to the setup record between ops.

## Verified results (2026-12-15, dev laptop, `sm_120`)
- **Bit-identical to the CPU backend** (dtype, shape and every byte of every record field of ok
  simplices, every status, the counts, `claims`, `simplex_id`, π from `rasterize` and from
  `barycentrics ∘ locate`), float32 and float64, D = 1, 2, 3: the small meshes of `test_raster.py`,
  Kuhn grids on voxel centres (scales 1–3), the jittered Kuhn grids, one simplex of each status
  (NaN, inf, out of snap range, too wide, degenerate, inverted), the bit-budget boundary and one
  lattice unit beyond it, the 1D snap-range boundary and the next float beyond it, `snap_bits` 0
  and 24, empty meshes and empty grids.
- **Exhaustive exactly-once ownership on the GPU** for the adult mesh and the four distinct infant
  meshes, each on its template grid, and all their outputs equal the CPU's bit for bit.
- The same `ValueError`s as the CPU, raised before anything is written. With 1,024 invalid vertex
  indices, all seven setup fields kept their `out=` sentinels. With 512 invalid voxel IDs, the
  entire barycentric array kept its sentinel. Both checks span multiple blocks. CPU and CUDA
  arrays in one call raise nanobind's `TypeError`.
- **Real deformation.** The start and final meshes in `data/samseg_runs/mcrib_sub-001_ses-1mo/`
  share 210,872 tetrahedra on 33,882 vertices. The same vertices lie on each of the six faces
  before and after deformation. The low faces contain 38, 26 and 42 vertices by axis, the high
  faces 43, 29 and 31. At k = 14 both meshes skip zero simplices. On 141×169×144, all 3,363,360
  voxel centres in the half-open box have one claim each and the three far layers have none.
  The owners and claims agree everywhere. Both backends pass the barycentric bounds and the
  comparison with exact rational values at 2,000 sampled owned voxels per mesh (seed 0, ADR 0008
  tolerances). All six ops agree byte for byte between CPU and GPU in both dtypes.
- **Streams.** After warm-up, `locate`, `rasterize` and `count_claims` return while
  `torch.cuda._sleep` still occupies the selected stream. On the default stream the test sees
  the old values, then the expected output after synchronisation. This holds both inside
  `with torch.cuda.stream(s):` and with `stream=s.cuda_stream`.
- **Gate.** `scripts/check.sh` passed both C++ package builds, the benchmark and 248 Python
  tests. Two tests require a second GPU and were skipped (mixed CUDA devices and device
  switch/restore). The C++ consumer compares the six CUDA ops with CPU results in 1D, 2D and 3D.
  A separate CPU-only Python build passed 134 tests and skipped the 116 CUDA tests.
- **CPU code.** After removing the alternate solver, Release builds of `f39035e` and phase 3
  produced identical `objdump -dr` output for `cpu.cpp.o` after excluding the object path
  (13,987 lines).
- **No fused multiply-add reaches a result.** The SASS of the per-voxel kernels has only separate
  `FADD`/`FMUL` (`DADD`/`DMUL`): π = (T(t) + f) · scale is an add followed by a multiply, which
  cannot be contracted. The only `DFMA`s are inside the IEEE double division of the setup kernel.
  nvcc contracts a multiply followed by an add by default (`--fmad=true`) and g++ without `-march`
  does not, so a float multiply-add in a shared procedure (ops 7–12) would break bit-identity
  unless one side is told otherwise.

## Reproducing the checks

From the repository root in `tetvox-dev` with the editable install (see [build notes](build.md)),
run the following on a CUDA machine. The first command builds both C++ configurations, runs the
examples and benchmark check, and runs pytest against the CUDA-enabled Python package.

```bash
scripts/check.sh -rs
python scripts/kernel_stats.py
python scripts/kernel_stats.py build/cpp/core/benchmarks/CMakeFiles/k3_launchers.dir/k3_launchers.cu.o
build/cpp/core/benchmarks/k3_launchers time
```

Check the skip reasons. The five template meshes under `atlases/` and the start and final meshes
under `data/samseg_runs/mcrib_sub-001_ses-1mo/` are local only. Missing data skips the affected
tests and timings. The mixed-device and device-restore tests require two GPUs. To rerun just the real
deformation and asynchronous stream tests, use `pytest -q -rs -k 'mcrib or queued_on_the_stream'`.
The benchmark's time mode measures C++ calls. The Python timing protocol below includes wrapper
overhead.

## Registers and local memory

`python scripts/kernel_stats.py` on the Release objects (nvcc 13.5, `sm_120`) reports
**zero bytes of local memory for all 38 library kernels and all 24 benchmark kernels**.
The table gives registers per thread by dimension and SASS instructions including alignment
padding. The two K3 rows are instantiations of `simplex_batches_kernel`.

| Kernel body | float 1D / 2D / 3D | double 1D / 2D / 3D | SASS, float 3D |
|---|---|---|---|
| `SetupSimplex` | 40 / 61 / 92 | 43 / 64 / 96 | 1,072 |
| K3 ids (`locate`) | 46 / 56 / 80 | 46 / 56 / 80 | 1,080 |
| K3 ids and π (`rasterize`) | 48 / 60 / 80 | 50 / 64 / 90 | 1,088 |
| `BarycentricsOfVoxel` | 20 / 38 / 40 | 20 / 40 / 40 | 360 |
| `CountClaims` | 40 / 128 / 96 | 40 / 128 / 96 | 184 |
| `FlagInvalid<ValidSimplexId>` | 14 / 18 / 24 | 14 / 18 / 24 | 312 |
| `FlagInvalid<ValidVertexIndex>` | 8 | same | 32 |
| `CountSkipped` | 8 | same | 56 |

## Public Python timings (2026-12-15)

Adult atlas, 181×217×181, k = 14, RTX PRO 1000 Blackwell laptop GPU. As in phase 1,
`scratch/i1/first_timings.py` (local only) reused torch CUDA tensors with `out=`, synchronised
the device before each call and recorded CUDA events around the call. One run per dtype, 10
warm-up and 100 measured calls per op. All times are milliseconds. Event columns give minimum,
median and p95. Host columns give median wall time through return to Python including recording
the two events, before waiting for the end event.

To repeat this without the scratch script, load `atlases/adult_template/atlas_adult.npz` with
`tetvox.load_atlas_npz(path, dtype=dtype)`, copy the mesh positions and simplices to CUDA with
`torch.from_numpy(array).cuda()`, and run setup, rasterisation and claims once to allocate the
outputs. Use the same stream for the events and ops. For each sample, synchronise the device,
create two timing events and start the host timer. Record the first event, run the op with the
allocated outputs, record the second event and stop the host timer. Synchronise the second event
before reading `start.elapsed_time(end)`. For the combined measurement, queue both ops between
the same two events with no extra wait.

| Op | float32 events | host | float64 events | host |
|---|---|---|---|---|
| `setup_simplices` | 0.520 / 0.541 / 0.558 | 0.154 | 0.491 / 0.537 / 0.560 | 0.154 |
| `count_skipped` | 0.097 / 0.100 / 0.102 | 0.105 | 0.117 / 0.122 / 0.125 | 0.127 |
| `locate` | 3.256 / 3.466 / 3.505 | 0.116 | 3.001 / 3.227 / 3.266 | 0.128 |
| `rasterize` | 4.111 / 5.279 / 6.804 | 0.143 | 6.245 / 7.082 / 9.499 | 0.144 |
| `barycentrics` | 1.976 / 2.377 / 2.471 | 0.970 | 2.406 / 2.797 / 2.830 | 0.973 |
| `count_claims` | 7.180 / 7.594 / 7.940 | 0.056 | 7.160 / 7.634 / 8.006 | 0.062 |
| `setup_simplices` + `rasterize` | 4.520 / 5.484 / 5.673 | 0.218 | 6.875 / 8.287 / 8.634 | 0.226 |

`count_skipped` only reads status bytes. Its two columns show run-to-run variation.
Phase 1 measured 5.98 ms for float32 `rasterize` and 0.48 ms until return. The runs are from
different days. The controlled comparison used to choose the launcher is below.

## K3 benchmark after consolidation (2026-12-15)

`k3_launchers check` compares `locate` and `rasterize` with the CPU `rasterize` byte for
byte after poisoning outputs. Both the shipped batch cap of 64 and a cap of 200 passed 30 cases
each (five grids × three dimensions × two dtypes). The centred Kuhn grid is sized from the
occupancy of both kernels at both caps so the full batches run, including more than one simplex
per thread for 200. Jittered and clipped grids exercise reduced batches, and the coarse grids
cover one and two cells per axis. One cube has at most six simplices, so the batch is always one.

`k3_launchers time [launchers] [loop]` measures the public ops. One run with the phase 2
cases, 60 repetitions after at least five warm-ups lasting at least one second in total. The
clears alone (empty mesh) and full ops run in random order each round. The table gives CUDA
event medians in ms, float32 unless marked. The last row gives `setup_simplices` plus
`rasterize` per step (500 steps in five 100-step loops). Timing whole loops on the host with
a final wait instead gave 2.686 ms per step.

| Case | `locate` | `rasterize` |
|---|---|---|
| adult atlas | 3.470 | 4.205 |
| adult atlas, float64 | 3.350 | 6.589 |
| adult atlas scaled to 256³ | 5.772 | 7.719 |
| 4096², 4-voxel triangles | 2.800 | 3.924 |
| 4096², 64-voxel triangles | 1.158 | 3.204 |
| 256³, 48 tetrahedra | 1.376 | 5.056 |
| 256³, 6 tetrahedra | 2.726 | 9.466 |
| 4096², 8 triangles | 2.063 | 5.913 |
| 4096², 2 triangles | 6.365 | 18.771 |
| mcrib loop, setup + rasterize | — | 2.427 |

A second run after the archive reader checks gave 3.480 / 4.181 ms on the float32 adult atlas,
3.357 / 6.557 ms in float64 and 2.600 ms per mcrib step (2.667 ms per step for whole loops).
The event median for a loop step varied by 7% between these runs.

## K3 launchers: candidates, benchmark and timings (phase 2, 2026-12-14)
The following comparisons describe commit `e074ced`. That commit retains all three launchers,
the tuning grid and the reject-first solver. Only (c) and `row_span` remain in the library.
Everything here was measured on the dev laptop (RTX PRO 1000 Blackwell laptop GPU, `sm_120`, 20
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

### Phase 2 measurement method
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

### Cost of the exact row solve (Phase 5A, 2026-12-21)

Measured while profiling the SAMSEG candidates
([details](samseg-data-term-benchmark.md#where-r-spends-its-time)). On the real SAMSEG
snapshot (8.2 M rows) the K3 traversal up to the weights takes 3.31 ms on the laptop, of which
`row_span` alone takes 2.0 ms: its four `int64` divisions per row cost 7–24 ps per lane each
depending on the operand size. A solver that estimates each quotient in
float32 and corrects it exactly
([`fast_row_span.hpp`](../../csrc/src/fast_row_span.hpp)) returned the same
span for every row of every mesh tried and brought the solve stage from 2.81 to 1.59 ms. It
entered the library in Phase 5B as a private header for `accumulate_samseg` only. Moving
`rasterize` and `locate` to it is a separate item in the ROADMAP. Two general facts from the same
profiling: on this GPU a kernel pays per warp
instruction whatever the number of active lanes, and lanes that diverged do not meet again at
a later block unless a warp barrier makes them.

### Threads per block of the one-thread-per-index kernels
Adult atlas, float32, Python API with CUDA events, 60 calls, medians in ms, two builds of each
value (`scratch/i1/tpb_timings.py`, not committed):

| `threads_per_block` | `setup_simplices` | `count_skipped` | `barycentrics` | `count_claims` |
|---|---|---|---|---|
| 64 | 0.53, 0.53 | 0.12, 0.12 | 2.00, 2.00 | 7.69, 7.73 |
| 128 | 0.53, 0.54 | 0.11, 0.11 | 2.01, 2.02 | 7.72, 7.78 |
| 256 | 0.66, 0.63 | 0.12, 0.11 | 1.92, 1.89 | 8.64, 8.34 |
| 512 | 0.72, 0.70 | 0.11, 0.11 | 1.83, 1.83 | 10.50, 10.53 |

`setup_simplices` and `count_claims` are fastest at 64–128 (17 % and 8–10 % below 256);
`barycentrics` is fastest at 512 (4 % below 256, 9 % below 128). ADR 0013 selected 128 for all of them.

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
  is shorter than the allocation). The ranking of the launchers does not change. The library
  leaves the default pool unchanged (ADR 0013). The caller can raise the release threshold.
- `cudaOccupancyMaxActiveBlocksPerMultiprocessor` costs 0.07 µs per call and
  `cudaDeviceGetAttribute` 0.01 µs, so the block count is queried on every call and not cached.
  A 128-thread block of the scratch kernel fits 12 times per multiprocessor.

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
- **An explicit `stream` and torch's allocator** (review, 2026-12-15). The wrappers allocate
  on the output device's current stream A. For explicit writer B there are two dependencies
  (see [PyTorch's write-only example](https://docs.pytorch.org/docs/2.12/notes/cuda.html#cuda-streams)).
  - **Earlier uses.** A cached block can still have pending writes on A. After allocating all
    outputs and before dispatch, enqueue `B.wait_stream(A)` once if the handles differ. This
    orders B after those writes on the device, with no host or device-wide synchronisation.
  - **Later reuse.** Call `output.record_stream(B)` on every allocated output, including all
    seven setup fields and both raster outputs. If the caller drops one early, torch holds
    its storage until B finishes the work queued at disposal. Recording alone cannot order
    earlier writes. The caller handles ordering and lifetime for inputs and supplied `out=`.
  - **Reproduction.** On torch 2.12.1's native allocator, `locate` on B reused the pointer of a
    dropped int32 tensor on A. A delayed `fill_(77)` overwrote all 262,144 IDs on `a8829f8`.
    With the wait, the same reuse gave a byte-for-byte match with the CPU. The regression
    warms both kernels and reports a skip if an allocator does not return the same pointer.
  - `torch.cuda.ExternalStream(0)` is a new stream, not the default one (its `cuda_stream` is not
    0), so handle 0 is recorded as `torch.cuda.default_stream(device)`.
  - Observable without timing: `torch.cuda.memory_stats()["active_bytes.all.current"]` keeps
    counting a dropped block that waits for a stream, until the stream has run and torch next
    allocates (it looks for finished blocks only then). The tests use it.
  - Before adding the wait, the `ExternalStream` object cost 3.3 µs once per call and recording
    cost 0.5 µs per output. Recording the stream a block was allocated on does nothing.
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

## Forward interpolation

Phase 3A (2026-12-17) adds `tetvox::cuda::interpolate` and CUDA dispatch in
`tetvox.interpolate`. The [contract](../decisions/0017-cuda-interpolation.md) keeps
connectivity and owner ranges as caller preconditions. Pass the original connectivity,
value rows for every vertex, and matching IDs and weights, including on gathers.
The host checks sizes and disjoint storage. Op 7 allocates no scratch, reads no
device data on the host and performs no stream synchronisation.

The CPU and CUDA backends share the host checks (`check_interpolate` in
[interpolation_common.hpp](../../csrc/src/interpolation_common.hpp)) and the per-channel
sum `interpolate_channel`. Since the [kernel tuning](#kernel-tuning-of-ops-79) the CUDA
kernel `InterpolateLanes` is its own body in
[interpolation_cuda.cu](../../csrc/src/interpolation_cuda.cu), with the layout and the
number of lanes per sample as compile-time parameters. Each owned sample reconstructs π₀
in the input dtype and gathers D + 1 vertex row pointers once. Indexing the connectivity
array inside the channel loop caused repeated loads in the generated PTX. Hoisting those
pointers reduced the 3D float32 kernel to four connectivity loads outside the loop.
Unowned samples write positive zero before any weight or vertex gather. Channels first,
and channels last below a channel threshold, each of the 128 threads in a block processes
one sample. Above the threshold several adjacent threads share a sample.

### Measurements

These are the Phase 3A measurements of the one-thread-per-sample kernel that shared the
CPU loop body. The [current timings](#public-timings-after-tuning) are lower channels
last. The widened row is still that kernel, so the benchmark's control no longer differs
from the public op in the accumulator alone.

The [benchmark](../../benchmarks/interpolation.cu) reuses the K3 timing protocol.
For each mesh, width and storage dtype it interleaves layouts and arithmetic choices
in shuffled order. It runs at least five warm-up rounds over at least one second,
then 60 timed rounds using CUDA events on the calling stream. The native variants
call the public C++ op. The widened control uses the same launcher and loop body
with double accumulation on float32 inputs. Setup, rasterisation, allocation,
transfers and comparison against CPU are outside the timings.

Both benchmarks use a blocking stream created by `cudaStreamCreate`. The output
poisoning in [measure.cuh](../../benchmarks/measure.cuh) runs on the legacy default
stream, which orders it before the checked launch. If switching to nonblocking
streams or per-thread default streams, queue the fill on the launch stream too.

**Adult template, 44 channels.** Measured on the RTX PRO 1000 Blackwell laptop
GPU with nvcc 13.5, `sm_120`. Grid 181 × 217 × 181, 7,109,137 samples. Both layouts
use the same (54,598, 44) vertex table. Errors cover all 312,802,028 field entries.

| Storage and arithmetic | Channels last median / p95 (ms) | Channels first median / p95 (ms) | Max absolute error | Relative L2 |
|---|---:|---:|---:|---:|
| float32 native | 18.655 / 20.408 | 6.866 / 7.468 | 1.192e−7 | 3.395e−8 |
| float32 widened | 35.722 / 41.983 | 36.787 / 43.088 | 0 | 0 |
| float64 native | 24.886 / 30.887 | 18.515 / 22.710 | 3.331e−16 | 5.320e−17 |

**Synthetic jittered 64³ Kuhn grid.** Native float32 median / p95 in ms.

| Channels | Last | First |
|---|---:|---:|
| 1 | 0.013 / 0.015 | 0.013 / 0.015 |
| 7 | 0.071 / 0.074 | 0.024 / 0.027 |
| 44 | 0.610 / 0.632 | 0.179 / 0.188 |

With channels first, adjacent threads write adjacent elements at each channel.
On the adult atlas, native float32 gave a 1.91× speedup over widening with channels
last and a 5.36× speedup with channels first. Measure the complete cost and backward
path before choosing a field layout for an application. The comparison excludes
layout conversions. Cooperative channel processing was a Phase 3D experiment then. The
[kernel tuning](#kernel-tuning-of-ops-79) brought it forward.

The compiler reported 38, 40, 40 registers in 1D, 2D and 3D for float32 and
40, 48, 48 for float64 for that kernel. The widened 3D control used 56 registers. All had
zero stack frame and spill bytes. See the [build procedure](build.md#cuda-interpolation-checks)
and the [current counts](#registers-after-tuning).

### Accuracy checks

The [CUDA tests](../../tests/test_interpolation_cuda.py) keep weights in their
original dtype when reconstructing π₀. They compare with both CPU op 7 and
the independent NumPy formula using widened values. For n = D + 1 terms use
the elementwise bound `2 γ_n Σ |π_j F_j| + 2 n η`, where `γ_n = n u / (1 − n u)`,
u is half the dtype epsilon and η its smallest positive subnormal. This allows for
rounding on both sides, including gradual underflow. Unowned zeros, unclamped
weight reconstruction and repeated-launch stability have separate exact checks.

With four equal weights, four copies of the smallest float32 subnormal give zero
in native arithmetic and one subnormal after widening. The sequence of weighted
terms `2²⁴, 1, −2²⁴, 0` similarly gives zero versus one. These examples explain
why a fixed ulp limit can fail near zero. See also the
[seven-class measurement](samseg-data-term-benchmark.md#cuda-forward-precision).

## Interpolation gradients

Phase 3B (2026-12-17) adds `tetvox::cuda::interpolate_vjp_values` (op 8) and
`tetvox::cuda::interpolate_vjp_bary` (op 9), with CUDA dispatch in the Python wrappers.
Both follow the [contract](../decisions/0017-cuda-interpolation.md) of op 7. The host
checks counts, layout, byte sizes and disjoint storage. The work is then queued with no
device read-back and no stream synchronisation. Owner and vertex index ranges are caller
preconditions. An invalid index makes op 8 add outside its sums.

**Op 8** runs one thread per term k = i C + c, 128 per block: sample k / C and channel
k mod C in both layouts. Channels last this is the memory order of `grad_field`. Channels
first the thread reads element c M + i. Phase 3B used memory order there too, (k mod M,
k / M), which was twice as slow ([kernel tuning](#kernel-tuning-of-ops-79)). A thread
returns for an unowned sample before reading a weight. Otherwise it reconstructs π₀ in the
input dtype and issues D + 1 `atomicAdd(double)` of `double(π_j) · double(u)` into the rows
of the owner's vertices.

- A float64 call zeroes `grad_values` with `cudaMemsetAsync` and adds into it. A float32
  call takes a zeroed `Temporary<double>` of N × C elements from the default pool and
  narrows it with a second launch (`NarrowSums`), so each element is rounded once.
  With M = 0 a nonempty output is zeroed directly and nothing is allocated. Since Phase 5B
  this is `reduce_in_double` in [cuda_common.cuh](../../csrc/src/cuda_common.cuh), shared with ops 10–12.
- **Zero components.** A thread whose component is zero returns if π₀ is finite. π₀ is
  finite only if every stored weight is, so all D + 1 products would be zeros and adding
  them changes no sum. With a nonfinite π₀ the thread scans its sample's whole upstream
  vector and returns only if that is zero. An entirely zero vector masks nonfinite
  weights. A zero component of a nonzero vector does not (ADR 0015). Finite stored
  weights whose sum overflows also give an infinite π₀ and take this path.
- **Launch limit.** The host applies `check_launch_size` to M C and N C before the memset.
  A float64 call has no narrowing launch but is tested alike, as the ADR words it.
  N C doubles beyond one launch would need over 2 TB.

**Op 9** uses the input dtype for differences, products and sums, with FMA allowed. It
tests the whole upstream vector once, hoists the D + 1 vertex row pointers as op 7 does
and writes D sums. There is no memset and no temporary. With C = 0 the kernel still
writes M × D zeros. Phase 3B ran one thread per sample on `VjpBarySample`, the body in
[interpolation_common.hpp](../../csrc/src/interpolation_common.hpp) shared with the CPU.
Since the [kernel tuning](#kernel-tuning-of-ops-79) the CUDA kernel is `VjpBaryLanes` in
[interpolation_cuda.cu](../../csrc/src/interpolation_cuda.cu) and the shared header keeps
the host checks (`check_vjp_bary`) and the CPU body. One thread per sample remains the
mapping channels first, in float64, and channels last below 16 channels in float32.

Moving the op 9 body and the op 8 host checks into the shared header left the CPU
results unchanged, and so did splitting the host checks of ops 7 and 9 from the CPU
bodies for the tuning. SHA-256 digests of the outputs of CPU ops 7–9 on 240 cases (1D–3D,
both dtypes and layouts, C in 0, 1, 7 and 44, with `OMP_NUM_THREADS=1`) were identical
before and after, both times.

### Gradient measurements

These are the Phase 3B measurements, before the [kernel tuning](#kernel-tuning-of-ops-79).
See the [current timings](#public-timings-after-tuning).

The [benchmark](../../benchmarks/interpolation.cu) times the two public ops with the
protocol of the [forward measurements](#measurements): ops and layouts interleaved in
shuffled order, 60 timed rounds, CUDA events on the calling stream. The float32 op 8
timing includes its stream-ordered allocation, memset, narrowing launch and free.
The upstream gradient is uniform in (−1, 1) at every sample. One buffer of M C elements
is read in both layouts, so the two layouts see different dense fields. Errors are
against the CPU ops on the same inputs.

**Adult template, 44 channels**, 7,109,137 samples of which 6,998,400 are owned, same
GPU and build as the forward table. Op 8 issues 1,231,718,400 atomic updates
(owned samples with a nonzero upstream vector × C × (D + 1)) into 2,402,312 sums.

| Op and storage | Channels last median / p95 (ms) | Channels first median / p95 (ms) | Max absolute error | Relative L2 |
|---|---:|---:|---:|---:|
| 8 float32 | 44.586 / 50.030 | 90.521 / 101.895 | 0 | 0 |
| 8 float64 | 45.851 / 50.482 | 96.474 / 105.318 | 4.349e−12 | 4.632e−15 |
| 9 float32 | 21.738 / 26.060 | 8.302 / 9.933 | 2.384e−7 | 4.287e−8 |
| 9 float64 | 28.031 / 31.571 | 27.682 / 31.265 | 4.441e−16 | 2.709e−17 |

Errors are the larger of the two layouts. Float32 op 8 matched the CPU in every one of
the 2,402,312 elements in both layouts. Channels last, op 8 issued 27.6 updates per
nanosecond in float32 and 26.9 in float64. Channels first it issued 13.6 and 12.8.
A second run from the release build agreed within 2 % on every adult median. The forward
rows of both runs repeated the Phase 3A table within 2 %.

**Synthetic jittered 64³ Kuhn grid**, 262,144 samples, all owned. Median in ms,
channels last / first.

| Channels | Updates | Op 8 float32 | Op 8 float64 | Op 9 float32 | Op 9 float64 |
|---|---:|---:|---:|---:|---:|
| 1 | 1,048,576 | 0.117 / 0.119 | 0.055 / 0.056 | 0.021 / 0.027 | 0.028 / 0.028 |
| 7 | 7,340,032 | 0.276 / 0.435 | 0.220 / 0.372 | 0.064 / 0.075 | 0.139 / 0.139 |
| 44 | 46,137,344 | 1.533 / 2.631 | 1.532 / 2.606 | 0.688 / 0.292 | 1.021 / 1.005 |

- **Slower than the R6 figures.** R6 reported 34.6 ms for op 8 and 13.9 ms for native
  float32 op 9, both channels last on this atlas. Here they took 44.6 and 21.7 ms.
  The R6 harnesses were discarded and recorded neither their upstream field nor the
  issued update count, so the figures are not comparable. This run is dense: every
  owned sample issues all C (D + 1) updates. The forward rows repeat Phase 3A, whose
  18.7 ms matched R6's own 18.6 ms for the same kernel, so a different GPU state is
  unlikely. Profile both ops in Phase 3D before tuning.
- Float32 op 8 pays about 0.06 ms per call for its temporary and narrowing launch.
  It shows at one channel and vanishes in the noise at 44.
- Op 8 was slower channels first from two channels up, by a factor of two on the
  atlas. Adjacent threads then held the same channel of neighbouring samples, which
  often share vertices, so they added to the same sums. Channels last, a warp covers one
  sample's channels and its addresses differ. The [kernel tuning](#kernel-tuning-of-ops-79)
  confirmed this by giving both layouts the same thread order, which removed the gap.
- Op 9 in float32 was faster channels first at 44 channels, like op 7, and slightly
  slower at seven. Float64 showed no layout effect.

The compiler reported 20, 22, 22 registers for the float32 scatter in 1D, 2D and 3D,
22, 24, 26 for float64 and 10 for the narrowing kernel. Op 9 used 48, 48, 48 in float32
and 48, 48, 52 in float64. All had zero stack frame and spill bytes
([procedure](build.md#cuda-interpolation-checks)). See the
[current counts](#registers-after-tuning).

### Gradient accuracy checks

The [CUDA gradient tests](../../tests/test_interpolation_vjp_cuda.py) launch both ops 20
times per fixture. The first launch allocates. Later ones overwrite outputs poisoned
with NaN. The references are the NumPy oracle with weights kept in their dtype and the
CPU ops.

**Op 9** must repeat bit for bit. Its error against the widened reference is bounded by
`2 γ_n A + 2 n η` in the input dtype with n = C + 1 and `A = Σ_c |ΔF_c| |u_c|`
(a difference, a product and at most C − 1 additions per path, rounding on both sides
and gradual underflow). The CPU example `(2²⁴ − (−1)) − 2²⁴` gives 1 after widening
and 0 in native float32, as do `(1 + ε)² − (1 + 2ε)` and four quarter subnormals.
Float64 inputs recover all three on CUDA.

**Op 8** uses the elementwise interval of the CPU tests, `reduction_interval`: radius
`2 γ_{k+1} A` in double around the unrounded reference for fan-in k and absolute sum A,
with both endpoints cast to the output dtype. Every launch must lie inside it, so the
20-launch spread does too. Rows of unused vertices must be +0.0. Let `e[v, c]` be the
larger distance from the reference to an endpoint. The aggregate guards follow from
`|result − reference| ≤ e` and need no constant of their own
([ADR 0017](../decisions/0017-cuda-interpolation.md#phase-3b-decisions-2026-12-17)).

- **L1 noise floor.** The L1 norms of a result row and its reference row differ by at
  most `E_v = Σ_c e[v, c]`. The ratio of the smaller to the larger is then at least
  `1 − E_v / ‖ref_v‖₁`. This reaches `1 − 10⁻⁵` for every permitted result exactly when
  `‖ref_v‖₁ ≥ E_v / 10⁻⁵`, the floor of row v. Rows above the floor must meet the ratio.
  Below it the permitted rounding alone could break the ratio, so those rows are left
  to the elementwise interval. A fixture must have at least one row above its floor.
- **Relative L2** is `‖d‖₂ / ‖ref‖₂` with `d = result − reference`, at most
  `‖e‖₂ / ‖ref‖₂`.
- **Cosine.** A ball of radius `‖e‖₂` around the reference subtends
  `sin θ ≤ ‖e‖₂ / ‖ref‖₂` from the origin (the fixture must have `‖e‖₂ < ‖ref‖₂`).
  The test forms `sin² θ = (‖ref‖² ‖d‖² − (ref · d)²) / (‖ref‖² ‖result‖²)` from d
  by Lagrange's identity. A cosine formed from the two vectors would cancel to rounding
  noise at these sizes.
- **Signed bias** is `Σ d / Σ |ref|`, within `± Σ e / Σ |ref|`.

The cancellation and high fan-in fixtures (8,192 samples on one segment, terms scaled
by 2¹² that cancel exactly) sum to rounding noise far below any floor. They get the
elementwise interval and the spread only. Nonfinite masking and the infinite π₀ case
have exact tests apart from the NumPy formula.

**Measured.** Last of 20 launches, value (limit). The two layouts agreed to the digits
shown in float32. For float64 the table gives the larger of the two.

| Fixture | Storage | Rows above floor | 1 − smallest L1 ratio | Relative L2 | 1 − cosine | Signed bias | Spread | Op 8 max error | Op 9 max error |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2³ Kuhn grid, C = 44 | float32 | 27 | 9.6e−9 | 2.352e−8 (2.352e−8) | 2.764e−16 (2.767e−16) | −1.6e−9 (2.1e−8) | 0 | 1.3e−7 | 2.2e−6 |
| Slice, C = 4 | float32 | 13 | 2.0e−8 | 1.732e−8 (1.732e−8) | 1.320e−16 (1.499e−16) | 3.5e−9 (1.5e−8) | 0 | 9.2e−8 | 1.0e−6 |
| Gather of 4, C = 4 | float32 | 3 | 2.1e−8 | 1.492e−8 (1.492e−8) | 9.2e−17 (1.1e−16) | 9.9e−9 (1.1e−8) | 0 | 2.4e−8 | 2.1e−7 |
| Adult, 8,192 samples, C = 44 | float32 | 15,877 | 2.2e−8 | 2.535e−8 (2.535e−8) | 3.214e−16 (3.214e−16) | −4.2e−11 (2.2e−8) | 0 | 4.0e−7 | 1.3e−7 |
| 2³ Kuhn grid, C = 44 | float64 | 27 | 3.3e−16 | 2.0e−16 (5.3e−14) | 1.9e−32 (1.4e−27) | −1.3e−17 (3.8e−14) | 2.0e−15 | 2.2e−15 | 4.4e−15 |
| Slice, C = 4 | float64 | 13 | 2.2e−16 | 2.8e−16 (9.1e−15) | 3.6e−32 (4.2e−29) | −8.2e−17 (8.4e−15) | 8.9e−16 | 1.8e−15 | 3.6e−15 |
| Gather of 4, C = 4 | float64 | 3 | 0 | 0 (4.9e−16) | 0 (1.2e−31) | 0 (5.2e−16) | 0 | 0 | 8.9e−16 |
| Adult, 8,192 samples, C = 44 | float64 | 15,877 | 4.4e−16 | 1.8e−16 (5.5e−14) | 1.5e−32 (1.5e−27) | 4.0e−19 (6.2e−15) | 8.9e−15 | 9.8e−15 | 2.2e−16 |

- **Float32 limits are tight.** The double interval is 10⁻⁸ to 10⁻⁶ of a float32 ulp
  wide here, so both endpoints usually cast to the same float: the correctly rounded
  reference. Then e is that value's own rounding error and the relative L2 limit equals
  the measured value. Every float32 result here was the correctly rounded reference and
  identical across launches. The adult cosine sits at its limit for the same reason.
  The L2 comparison is monotone in floating point (`dd ≤ ee` sums termwise larger
  squares in the same order), so equality passes. The cosine comparison is not. In
  exact arithmetic `sin² θ` lies below `‖e‖² / ‖ref‖²` by
  `(ref · d + ‖d‖²)² / (‖ref‖² ‖result‖²)` when `‖d‖ = ‖e‖`. Over all 480 float32
  evaluations of the test module the smallest such margin was 5.3e−5 of the limit
  (median 3.8e−2), against rounding near 10⁻¹⁵, so the test cannot fail on these
  fixtures. A fixture whose error is orthogonal to its reference would lose the margin.
  Any wrong element moves a float32 result by at least an ulp and fails the elementwise
  interval first.
- **Float64 limits have a margin of about 30 to 650** in relative L2 on these
  fixtures. Phase 3D can tighten them from this table.
- On the adult fixture every touched row with a nonzero reference is above its floor
  (15,877 of 15,902 touched rows; the others sum exact zeros). The floor is at most
  0.31 % of the row norm in float32 and 3.8e−8 of it in float64.
- The fixture cancelling across samples gave op 8 results within 1.3e−9 of the exact
  zero for terms up to 4,096 in magnitude, with a spread of 1.6e−9 between launches.
  The one cancelling across 8,192 channels gave a native float32 op 9 error of 0.155
  (2.5e−10 in float64), inside its bound, which scales with the cancelled magnitude.
  Neither can carry a relative guard.
- **Overflow of partial sums depends on the addition order** (review, 2026-12-17). With
  float64 weights near `DBL_MAX`, the terms of one op 8 output element can sum to a
  finite value while a partial sum overflows. The CPU adds in sample order and the
  CUDA atomics in any order, so one backend can return a finite value where the other
  returns an infinity or NaN. A randomised comparison of 600 cases met this. Elements
  whose finite terms have an absolute sum below `DBL_MAX / 4` cannot overflow in any
  order. On those 561,470 elements both backends agreed on every infinity and NaN, and
  the finite ones stayed inside the interval. The other 6,562 elements were not
  compared. Float32 inputs cannot reach this, because their products are summed in
  double. [ADR 0017](../decisions/0017-cuda-interpolation.md#phase-3c-decisions-2026-12-21)
  settled this case on 2026-12-21.

`check_vjps` in the test module returns these metrics. Call it from a scratch script
on the fixtures to refresh the table.

## Kernel tuning of ops 7–9

Tuned 2026-12-17 after Phase 3B, on the GPU and compiler of the tables above. The pass
changed thread mappings only. The public C++ and Python API, the contracts of ADRs 0015
and 0017 and every byte of the CPU outputs are unchanged.

### Mappings and dispatch

| Op | Layout | Storage | Channels | Mapping | Launcher |
|---|---|---|---|---|---|
| 7 | last | float32 | C ≥ 8 | 4 lanes per sample | `for_each`, 4 M threads |
| 7 | last | float64 | C ≥ 12 | 2 lanes per sample | `for_each`, 2 M threads |
| 7 | last | both | fewer | one thread per sample | `for_each` |
| 7 | first | both | all | one thread per sample | `for_each` |
| 8 | both | both | all | one thread per term k = i C + c | `for_each` |
| 9 | last | float32 | C ≥ 16 | 4 lanes per sample, ballot and shuffle tree | `for_each_thread`, 4 M threads |
| 9 | last | float32 | fewer | one thread per sample | `for_each` |
| 9 | last | float64 | all | one thread per sample | `for_each` |
| 9 | first | both | all | one thread per sample | `for_each` |

- **Lanes.** With channels last, one thread per sample reads and writes elements C apart
  from its neighbours', so each access of a warp is spread over up to 32 cache lines.
  With K lanes,
  thread t is lane t mod K of sample t / K and takes channels lane, lane + K, … A warp then
  holds 32 / K samples and its accesses fall on adjacent elements. `InterpolateLanes` and
  `VjpBaryLanes` take the layout and K as template parameters. K = 1 is the
  one-thread-per-sample kernel, so each op has one body.
- **Thresholds.** `interpolate_dispatch<T>` and `vjp_bary_dispatch<T>` in
  [interpolation_cuda.cu](../../csrc/src/interpolation_cuda.cu) hold K and the smallest
  channel count that uses the lanes. They are internal compile-time constants, measured
  on this one GPU on the adult atlas. Measure again before relying on them on other
  hardware.
- **Launch limit.** A lane launch needs K M threads. `use_lanes` falls back to one thread
  per sample when K M exceeds one launch, 128 (2³¹ − 1) threads, so the largest accepted M
  is unchanged. The comparison is 64-bit.
- **Even passes.** `for_each_lane_channel` gives every lane ⌊C / K⌋ passes and then one
  more to the lanes below C mod K. See the [findings](#findings-of-the-tuning).
- **Op 7** needs no cooperation between lanes. Threads past the last sample return in
  `for_each_kernel`. An unowned sample's lanes write its zeros before any gather.
- **Op 9 with lanes.** Each lane scans its own channels of the upstream vector and stops
  at the first nonzero. `__ballot_sync` with the full mask collects the votes. The K bits
  of a sample start at bit `t mod 32 − lane`. A sample is active if any of its bits is
  set, so one nonzero or NaN component enables every channel of every lane and an
  entirely zero vector masks nonfinite values (ADR 0015). Active lanes add their terms
  into D partial sums. `__shfl_down_sync` with the full mask and offsets K / 2, …, 1 then
  adds them in a fixed tree, and lane 0 writes the D results. The launch covers whole
  blocks (`for_each_thread`). A thread past the last sample has owner −1, reads nothing,
  votes zero and takes part in the ballot and every shuffle. The kernel never calls
  `__activemask` and never returns before the collectives. With K = 1 the ballot, the
  tree and the range test compile away.
- **Op 8** maps thread k to sample k / C and channel k mod C in both layouts and reads
  `grad_field` through the layout's strides. The host checks, the zeroed double sums, the
  masking rule and the narrowing launch are those of Phase 3B.

### What changes in the results

- **Op 7** evaluates the same expression for each channel in every mapping. All
  312,802,028 adult field entries were bit-identical to Phase 3B in both dtypes, for
  every candidate.
- **Op 8** issues the same atomic updates. Float32 still matches the CPU in every
  element. Float64 sums in an arbitrary order as before.
- **Op 9, float32, channels last, C ≥ 16** adds its terms in another order: four
  interleaved partial sums combined as (s₀ + s₂) + (s₁ + s₃). A launch still repeats bit
  for bit. On the adult atlas with 44 channels, 5,698,747 of 21,327,411 results differ
  from Phase 3B in their last bits. The maximum absolute error against the CPU stayed
  2.384e−7 and the relative L2 error rose from 4.29e−8 to 4.93e−8. The tests' bound of
  `2 γ_n A + 2 n η` covers any order.
  - The bits now depend on the layout and on which side of the threshold C lies. They
    do not depend on M below the launch limit.
  - A zero result can change sign. Every partial sum starts at +0.0. One thread returns
    −0.0 when its first product underflows to −0.0 and no later term changes that. A
    lane whose own products are exact zeros keeps +0.0, and the tree then returns +0.0.
    The candidate with lanes at one channel showed this on 43,662 adult elements, where
    the lanes without a channel contribute +0.0. Both zeros are inside the bound.
  - Four shorter partial sums round less. On 1,024 adult samples with 8,192 channels the
    maximum error against the CPU fell from 5.1e−4 to 2.1e−4.

### Candidate method

Commit `a6cde9e` holds the harness that compared the candidates,
`benchmarks/interpolation_candidates.cu` and `.cuh`, built against the Phase 3B kernels.
The tuning commit removes it again. Restore it with
`git show a6cde9e:benchmarks/interpolation_candidates.cu`. For one op, mesh, dtype and
channel count it runs the public op and every candidate in shuffled interleaved rounds
(`bench::for_each_round`, at least one second of warm-up, 30 or 60 timed rounds, CUDA
events), poisons the output before each checked launch and counts the elements that
differ from the public result and between two launches. All candidates had a zero-byte
stack frame and no spills. The loop variants of the
[unroll finding](#findings-of-the-tuning) were added to a scratch copy afterwards and
are not in that commit.

Medians vary by up to about 8 % between harness runs on this laptop, so compare
candidates within a row.

### Candidate timings

Adult atlas, 7,109,137 samples, median in ms. "Phase 3B" is the public op before the
tuning and "one thread" the new kernel with K = 1.

**Op 7, float32, channels last.**

| C | Phase 3B | One thread | 2 lanes | 4 lanes | 8 lanes | 16 lanes | 32 lanes |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.485 | 0.493 | 1.000 | 1.649 | 2.955 | 4.472 | 8.759 |
| 4 | 1.229 | 1.063 | 1.180 | 1.803 | 3.137 | 4.816 | 8.834 |
| 7 | 2.931 | 2.052 | 2.008 | 2.036 | 3.151 | 5.113 | 9.315 |
| 8 | 3.379 | 2.407 | 1.514 | 1.951 | 3.109 | 5.166 | 9.339 |
| 16 | 7.071 | 6.397 | 3.060 | 2.454 | 3.615 | 5.705 | 10.385 |
| 32 | 15.266 | 15.138 | 7.957 | 4.491 | 4.001 | 6.412 | 10.416 |
| 44 | 22.863 | 20.573 | 9.248 | 4.873 | 5.092 | 7.587 | 12.471 |

The 16- and 32-lane columns come from an earlier run of the same harness, whose 4-lane
column agreed within 3 % at 44 channels.

**Op 7, float64, channels last.**

| C | Phase 3B | One thread | 2 lanes | 4 lanes | 8 lanes |
|---|---:|---:|---:|---:|---:|
| 1 | 0.960 | 0.990 | 1.611 | 3.021 | 5.847 |
| 4 | 2.011 | 2.018 | 2.424 | 3.226 | 6.231 |
| 8 | 4.184 | 3.989 | 4.260 | 5.172 | 6.944 |
| 12 | 6.246 | 6.078 | 5.643 | 6.518 | 9.955 |
| 16 | 9.087 | 9.157 | 7.133 | 8.034 | 9.713 |
| 32 | 17.433 | 17.472 | 13.310 | 13.971 | 15.791 |
| 44 | 24.664 | 25.449 | 18.554 | 19.263 | 22.883 |

**Op 9, float32, channels last.**

| C | Phase 3B | One thread | 2 lanes | 4 lanes | 8 lanes | 16 lanes |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.599 | 0.601 | 1.023 | 1.693 | 3.073 | 5.923 |
| 4 | 1.054 | 1.068 | 1.217 | 1.887 | 3.412 | 6.610 |
| 8 | 1.758 | 1.778 | 1.547 | 2.149 | 3.620 | 7.000 |
| 12 | 3.273 | 2.417 | 1.974 | 2.632 | 4.245 | 7.464 |
| 16 | 5.003 | 4.850 | 3.021 | 2.751 | 4.375 | 7.215 |
| 32 | 14.795 | 15.746 | 8.275 | 5.240 | 5.427 | 8.298 |
| 44 | 26.124 | 19.080 | 9.702 | 5.829 | 7.427 | 10.889 |

**Op 9, float64, channels last.**

| C | Phase 3B | One thread | 2 lanes | 4 lanes | 8 lanes | 16 lanes |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.991 | 0.991 | 1.754 | 4.089 | 9.965 | 23.745 |
| 8 | 4.075 | 4.000 | 4.708 | 6.317 | 10.732 | 26.480 |
| 16 | 8.406 | 8.251 | 8.912 | 10.873 | 15.790 | 29.771 |
| 32 | 17.721 | 16.544 | 17.822 | 19.807 | 25.466 | 38.687 |
| 44 | 26.509 | 24.261 | 25.793 | 29.249 | 36.378 | 48.283 |

**Op 9, 1,024 samples of the adult atlas, channels last.**

| Storage | C | Phase 3B | One thread | 2 lanes | 4 lanes | 8 lanes | 16 lanes | 32 lanes |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| float32 | 512 | 0.073 | 0.072 | 0.024 | 0.016 | 0.012 | 0.009 | 0.010 |
| float32 | 8,192 | 1.399 | 1.364 | 0.520 | 0.377 | 0.285 | 0.155 | 0.161 |
| float64 | 512 | 0.086 | 0.084 | 0.045 | 0.045 | 0.045 | 0.041 | 0.043 |
| float64 | 8,192 | 1.783 | 1.736 | 1.181 | 0.993 | 0.865 | 0.616 | 0.573 |

**Op 8, channels first.** "Memory order" is the Phase 3B mapping. An a × b tile is a 2D
block of a samples by b channels, channel-major within the block.

| Storage | C | Memory order | Sample-major | 32 × 4 | 16 × 8 | 8 × 16 | 4 × 32 |
|---|---|---:|---:|---:|---:|---:|---:|
| float32 | 1 | 1.868 | 1.868 | 21.254 | 10.844 | 5.517 | 3.211 |
| float32 | 2 | 3.560 | 2.263 | 21.599 | 10.999 | 5.623 | 3.172 |
| float32 | 7 | 12.945 | 6.847 | 25.694 | 12.247 | 7.196 | 8.040 |
| float32 | 16 | 30.615 | 16.071 | 26.834 | 15.667 | 14.779 | 16.467 |
| float32 | 32 | 66.658 | 33.052 | 33.292 | 32.139 | 30.221 | 33.581 |
| float32 | 44 | 90.943 | 42.893 | 60.212 | 45.084 | 44.928 | 45.431 |
| float64 | 7 | 13.434 | 7.526 | 28.123 | 13.730 | 7.449 | — |
| float64 | 44 | 98.614 | 46.616 | 66.194 | 50.454 | 51.035 | — |

### Findings of the tuning

- **Four lanes are the float32 optimum on the dense atlas**, not 8 or 16. More lanes
  put fewer samples in a warp and leave lanes idle when C is small. Eight lanes win only
  near 32 channels (4.0 against 4.5 ms for op 7).
- **Float64 gains less.** A float64 row of 44 channels spans 5.5 cache lines, so one
  thread per sample wastes less. Two lanes gain 7 % in op 7 at 12 channels and 27 % at
  44. In op 9 no lane count won on the dense atlas at any width, so float64 keeps one
  thread.
- **Small M was not given its own dispatch.** On 1,024 samples with 8,192 channels 16
  lanes took 0.155 ms in float32 and 0.616 in float64, against 0.377 for the shipped
  four lanes and 1.736 for the shipped float64 thread. Choosing K from M would make the
  bits of op 9 depend on the sample count. This is the rest of R6 D6 and stays open.
- **Two lanes from 8 to 15 channels in float32** were up to 20 % faster than four
  (1.5 against 1.9 ms for op 7 at eight channels). One K per op and dtype was kept.
- **A masked upstream field keeps the gain.** With every second sample's vector zero,
  four lanes took 5.4 ms against 16.9 for one thread at 44 channels in float32.
- **Unrolling splits lanes.** nvcc unrolls the channel loop by four. With the loop
  `for (c = lane; c < C; c += K)` the lanes of a sample have different trip counts when
  C is not a multiple of K, and whenever those counts straddle a multiple of four
  (C mod 4K above 3K) some lanes run an unrolled pass while the others run the
  remainder. The warp diverges and the kernel loses its gain: float32 op 7 with four
  lanes took 9.5 ms at 45 channels against 5.2 at 44, and float64 with two lanes lost
  to one thread at 15 channels (9.6 against 8.3 ms). Three fixes were compared, all
  bit-identical. Median in ms on the adult atlas, channels last.

  | Op, storage, lanes | C | Per-lane bound | `#pragma unroll 1` | Predicated passes | Even passes and a tail |
  |---|---|---:|---:|---:|---:|
  | 7, float32, 4 | 13 | 3.154 | 2.804 | 2.475 | 2.539 |
  | 7, float32, 4 | 16 | 2.511 | 2.530 | 2.617 | 2.542 |
  | 7, float32, 4 | 44 | 5.155 | 5.860 | 5.458 | 5.350 |
  | 7, float32, 4 | 45 | 9.478 | 7.834 | 6.679 | 6.754 |
  | 7, float32, 4 | 47 | 9.624 | 8.008 | 6.938 | 7.029 |
  | 7, float64, 2 | 15 | 9.611 | 7.173 | 7.399 | 7.304 |
  | 7, float64, 2 | 44 | 18.680 | 18.776 | 18.775 | 18.697 |
  | 7, float64, 2 | 47 | 25.400 | 21.385 | 21.005 | 20.683 |
  | 9, float32, 4 | 16 | 2.833 | 2.803 | 3.162 | 3.077 |
  | 9, float32, 4 | 29 | 5.669 | 5.168 | 5.260 | 4.883 |
  | 9, float32, 4 | 44 | 6.012 | 6.917 | 7.035 | 6.529 |
  | 9, float32, 4 | 45 | 7.767 | 7.065 | 6.870 | 6.663 |
  | 9, float32, 4 | 47 | 8.243 | 7.529 | 7.226 | 7.380 |

  The kernels use the last column (`for_each_lane_channel`). In float32 it costs about
  4 % for op 7 and 5 to 9 % for op 9 where the per-lane bound did not diverge, which
  includes the 44 channels of the adult atlas, and it removes the cliff elsewhere. In
  float64 it costs nothing. A variant that kept the original loop up to C − C mod K and
  added the same tail was slower in op 9 and below 16 channels in op 7.
- **`__restrict__` on the upstream pointer of op 9.** Without it the shipped kernel with
  one thread per sample was 9 to 14 % slower than the candidate at 11, 13 and 15
  channels last (3.11 against 2.74 ms at 13). With it they agree (2.75 against 2.79),
  and the shipped four lanes at 44 channels went from 5 % slower than the per-lane
  candidate to 7 % faster (6.28 against 6.73 ms), which recovers the cost of the even
  passes there. The inputs are only read, so the qualifier holds even if they overlap.
- **Unrolling pragmas did not help one thread per sample** (19.0 and 18.9 ms with
  `#pragma unroll 4` and `8` against 20.6 at 44 channels).
- **The range test of a whole-block launch is not free.** With K = 1 and channels first
  it cost op 9 1.5 ms of 9.4 at 44 channels. The ballot and the lane arithmetic cost
  nothing measurable. K = 1 therefore launches with `for_each` and compiles the test
  away.
- **Run-time strides cost the lane kernels 4 to 9 %.** A kernel taking the layout's
  strides as fields served both layouts but was slower than the compile-time layout
  (5.57 against 5.12 ms for op 7).
- **Op 8 needs no 2D blocks.** Sample-major order in a 1D launch was as fast as the best
  tile or faster at every width, has no threshold and cannot exceed `gridDim.y`. Tiles
  with few channels per block were up to eleven times slower at one channel. Channels
  first is now as fast as channels last. Channels last did not change: its remaining
  cost is the atomics themselves.
- **The specialised one-thread kernels are faster than the shared body** at some widths:
  2.05 against 2.93 ms for float32 op 7 at seven channels last, 2.42 against 3.27 for
  op 9 at twelve.

### Public timings after tuning

The committed [benchmark](../../benchmarks/interpolation.cu) with the protocol of the
[Phase 3B measurements](#gradient-measurements), 60 timed rounds. A Phase 3B build
(`6524858`) and the tuned build ran alternately, twice each. The table gives the first
run of each. The second agreed within 2 % on every adult median. Errors are against the
CPU ops.

**Adult template, 44 channels**, 7,109,137 samples. Median in ms before, then median /
p95 after. Errors are those of the tuned build, the larger of the two layouts.

| Op and storage | Last before | Last after | First before | First after | Max absolute error | Relative L2 |
|---|---:|---:|---:|---:|---:|---:|
| 7 float32 | 18.567 | 4.855 / 4.870 | 6.860 | 5.788 / 5.958 | 1.192e−7 | 3.395e−8 |
| 7 float64 | 24.944 | 18.369 / 23.443 | 18.643 | 17.333 / 22.024 | 3.331e−16 | 5.320e−17 |
| 8 float32 | 44.642 | 43.121 / 53.076 | 90.472 | 42.574 / 50.776 | 0 | 0 |
| 8 float64 | 46.432 | 45.260 / 52.210 | 96.834 | 44.858 / 53.421 | 4.690e−12 | 4.689e−15 |
| 9 float32 | 21.456 | 5.062 / 5.387 | 8.319 | 6.299 / 6.992 | 2.384e−7 | 4.926e−8 |
| 9 float64 | 28.107 | 27.872 / 31.745 | 27.687 | 27.682 / 31.004 | 4.441e−16 | 2.709e−17 |

- Channels last, float32 op 7 is 3.8 times as fast and op 9 4.2 times. Both are now
  faster channels last than channels first. Float64 op 7 takes 26 % less time.
- Op 8 channels first is 2.1 times as fast in both dtypes and equals channels last.
  Float32 op 8 still matches the CPU in every element.
- Channels first, float32 op 7 takes 16 % less time and op 9 24 % less, from the kernels
  with a compile-time layout and restrict pointers.
- Op 8 channels last and float64 op 9 are unchanged. They are the remaining costs of a
  44-channel chain.
- The errors of op 7 and op 8 are those of Phase 3B. Op 9 in float32 channels last kept
  its maximum and its relative L2 error went from 4.287e−8 to 4.926e−8.

**Synthetic jittered 64³ Kuhn grid**, 262,144 samples. Median in ms, before → after.

| Channels | Op and storage | Last | First |
|---|---|---:|---:|
| 1 | 7 float32 | 0.012 → 0.012 | 0.012 → 0.012 |
| 1 | 7 float64 | 0.029 → 0.028 | 0.029 → 0.028 |
| 1 | 8 float32 | 0.123 → 0.122 | 0.123 → 0.122 |
| 1 | 8 float64 | 0.055 → 0.052 | 0.054 → 0.052 |
| 1 | 9 float32 | 0.017 → 0.017 | 0.017 → 0.017 |
| 1 | 9 float64 | 0.027 → 0.026 | 0.027 → 0.026 |
| 7 | 7 float32 | 0.069 → 0.041 | 0.022 → 0.023 |
| 7 | 7 float64 | 0.111 → 0.110 | 0.108 → 0.107 |
| 7 | 8 float32 | 0.252 → 0.252 | 0.410 → 0.257 |
| 7 | 8 float64 | 0.215 → 0.212 | 0.366 → 0.213 |
| 7 | 9 float32 | 0.037 → 0.038 | 0.039 → 0.030 |
| 7 | 9 float64 | 0.135 → 0.134 | 0.135 → 0.133 |
| 44 | 7 float32 | 0.613 → 0.171 | 0.182 → 0.187 |
| 44 | 7 float64 | 1.031 → 0.846 | 0.840 → 0.836 |
| 44 | 8 float32 | 1.533 → 1.578 | 2.646 → 1.595 |
| 44 | 8 float64 | 1.526 → 1.558 | 2.601 → 1.563 |
| 44 | 9 float32 | 0.697 → 0.272 | 0.297 → 0.285 |
| 44 | 9 float64 | 1.022 → 1.035 | 0.998 → 1.013 |

- One channel is unchanged: no call there uses lanes, and op 8 has one term per sample
  in either order.
- Four rows are 1 to 3 % slower in both runs at 44 channels: float32 op 7 channels first
  (0.182, 0.179 → 0.187, 0.185), op 8 channels last in both dtypes (1.533, 1.558 →
  1.578, 1.590 in float32) and float64 op 9 (1.022, 1.028 → 1.035, 1.046). On the adult
  atlas the same rows were unchanged or faster.
- Float32 op 9 at seven channels last is bimodal on this grid: 0.037 and 0.030 before,
  0.038 and 0.041 after, with a p95 between 0.053 and 0.057 in all four runs. It runs
  one thread per sample before and after.
- On this grid the float32 error of op 9 channels last at 44 channels fell from 3.815e−6
  to 1.907e−6 (relative L2 1.258e−7 to 8.217e−8).

### Registers after tuning

`scripts/kernel_stats.py` on the tuned release object, in 1D, 2D and 3D. All 40 kernels
have a zero-byte stack frame, and ptxas reported no spill stores or loads.

| Kernel | float32 | float64 |
|---|---|---|
| `InterpolateLanes`, channels last, one thread | 40, 40, 40 | 40, 40, 48 |
| `InterpolateLanes`, channels last, lanes (4 or 2) | 40, 40, 40 | 40, 46, 54 |
| `InterpolateLanes`, channels first | 40, 40, 40 | 40, 40, 48 |
| `ScatterToVertices` | 22, 22, 24 | 24, 26, 28 |
| `NarrowSums` | 10 | not used |
| `VjpBaryLanes`, channels last, one thread | 40, 40, 48 | 44, 48, 56 |
| `VjpBaryLanes`, channels last, 4 lanes (`for_each_thread_kernel`) | 36, 40, 48 | not built |
| `VjpBaryLanes`, channels first | 40, 40, 48 | 40, 48, 48 |

## Geometry gradients

Phase 3C (2026-12-21) adds `tetvox::cuda::simplex_moments` (op 10) and
`tetvox::cuda::vertex_grad` (op 11) and enables both Python wrappers on CUDA.
The [contract](../decisions/0017-cuda-interpolation.md#phase-3c-decisions-2026-12-21)
requires matching setup, connectivity and samples. CUDA trusts every owner to be −1 or
an in-range index of an ok simplex and every vertex index to be in [0, N), even in
skipped rows. The CPU retains its validation passes. Both backends share count, byte
size and output overlap checks, including all seven setup arrays. Neither CUDA operation
reads device data on the host. Both support graph capture with supplied outputs.

- **Op 10** runs one thread per sample. `ScatterMoments` returns before reading weights
  for owner −1 or an entirely zero `grad_bary`. It reconstructs π₀ in the input dtype
  and issues (D + 1) D direct double atomic additions per remaining sample, including
  individually zero components. The setup supplies the simplex count to the host.
- **Op 11** runs one thread per simplex. `ScatterPositions` skips non-ok records before
  accessing their geometry or moments. It constructs the double inverse from the D
  non-base normals and the barycentric scale once per ok record. Each nonzero corner
  contributes D atomic additions of `−moment @ inverse` to its vertex. An all-zero
  corner masks nonfinite geometry. The inverse is computed before testing any corner.
- **Storage and launches.** `scatter_geometry` checks both launch counts before empty
  shortcuts, allocation or writes, for either dtype. Its first count is M or S, and
  its second is the number of output elements, S (D + 1) D or N D. With zero inputs it
  clears a nonempty output directly. Otherwise it clears double sums and runs the scatter.
  Float64 sums directly into the output. Float32 uses a stream-ordered double temporary
  and the existing `NarrowSums` kernel. At S = 338,993 and N = 54,598 the two adult
  temporaries are 32,543,328 and 1,310,352 bytes (31.04 and 1.25 MiB).
- Parallel addition order can affect any scatter. For float64 ops 8, 10 and 11,
  elements whose finite terms have an absolute sum at least `DBL_MAX` are unspecified
  across reduction orders. This is separate from masking explicit NaNs and infinities.

### Geometry measurements

[Benchmark](../../benchmarks/interpolation.cu) on the RTX PRO 1000 Blackwell laptop,
nvcc 13.5, `sm_120`, Release, 14 CPU threads. The field layout labels identify the
upstream gradient used by CUDA op 9. The same dense buffer has different interpretations
in the two layouts. Op 10 uses the checked CUDA op 9 result. A frozen copy of the
checked op 10 result feeds op 11, so each comparison uses identical inputs on CPU and
CUDA and each timing has a fixed update count. The two public geometry calls run in
shuffled order per layout, with at least five warm-ups over at least one second and
60 measured CUDA event rounds. Internal allocation, zeroing, narrowing and free are
included. Setup, caller storage, copies, comparisons and counting are outside the events.

**Adult template, 44 channels, 7,109,137 samples.** Updates count active owned
samples × 12 or nonzero corner rows of ok tetrahedra × 3. The maximum possible op 10
count from ownership alone is 83,980,800. Zero `grad_bary` vectors explain the lower
issued counts.

| Op | Storage | Op 9 layout | Median / p95 (ms) | Max absolute error | Relative L2 | Updates |
|---|---|---|---:|---:|---:|---:|
| 10 | float32 | last | 5.115 / 6.515 | 0.000e+00 | 0.000e+00 | 74,215,860 |
| 11 | float32 | last | 0.481 / 0.646 | 0.000e+00 | 0.000e+00 | 3,963,651 |
| 10 | float32 | first | 5.141 / 6.333 | 0.000e+00 | 0.000e+00 | 74,217,960 |
| 11 | float32 | first | 0.480 / 0.620 | 0.000e+00 | 0.000e+00 | 3,963,735 |
| 10 | float64 | last | 5.301 / 6.383 | 3.553e-15 | 1.360e-16 | 75,315,828 |
| 11 | float64 | last | 0.412 / 0.498 | 3.553e-15 | 2.423e-16 | 3,971,070 |
| 10 | float64 | first | 5.241 / 6.579 | 6.217e-15 | 1.365e-16 | 75,315,828 |
| 11 | float64 | first | 0.406 / 0.523 | 4.441e-15 | 2.453e-16 | 3,971,070 |

**Synthetic jittered 64³ Kuhn grid.** Op 10 issued 3,145,728 updates and op 11
issued 294,912 in every case. Times are median / p95 in ms. Errors are the larger
of the two layouts. Each operation's errors compare against CPU on the same input,
so they exclude the upstream op's error.

| C | Op | Storage | Last | First | Max absolute error | Relative L2 |
|---:|---|---|---:|---:|---:|---:|
| 1 | 10 | float32 | 0.242 / 0.245 | 0.243 / 0.245 | 0.000e+0 | 0.000e+0 |
| 1 | 11 | float32 | 0.123 / 0.127 | 0.123 / 0.125 | 0.000e+0 | 0.000e+0 |
| 1 | 10 | float64 | 0.159 / 0.160 | 0.160 / 0.162 | 1.776e-15 | 1.462e-16 |
| 1 | 11 | float64 | 0.029 / 0.030 | 0.029 / 0.030 | 1.332e-15 | 2.349e-16 |
| 7 | 10 | float32 | 0.245 / 0.247 | 0.244 / 0.247 | 0.000e+0 | 0.000e+0 |
| 7 | 11 | float32 | 0.123 / 0.126 | 0.123 / 0.126 | 0.000e+0 | 0.000e+0 |
| 7 | 10 | float64 | 0.159 / 0.162 | 0.160 / 0.163 | 3.553e-15 | 1.481e-16 |
| 7 | 11 | float64 | 0.029 / 0.030 | 0.029 / 0.030 | 2.665e-15 | 2.372e-16 |
| 44 | 10 | float32 | 0.253 / 0.257 | 0.254 / 0.257 | 0.000e+0 | 0.000e+0 |
| 44 | 11 | float32 | 0.125 / 0.129 | 0.125 / 0.128 | 0.000e+0 | 0.000e+0 |
| 44 | 10 | float64 | 0.171 / 0.175 | 0.177 / 0.182 | 8.882e-15 | 1.504e-16 |
| 44 | 11 | float64 | 0.031 / 0.032 | 0.033 / 0.033 | 8.882e-15 | 2.350e-16 |

**Registers per thread** in 1D / 2D / 3D. All 52 interpolation kernels had zero
stack frame and spill bytes. `cuobjdump -sass` showed 2 / 12 / 36 DFMA instructions
in the three `ScatterPositions` kernels for each dtype. All fixtures passed the
unchanged elementwise intervals. See the [build checks](build.md#phase-3c-checks).

| Body | float32 | float64 |
|---|---|---|
| `ScatterMoments` | 17 / 20 / 22 | 16 / 20 / 24 |
| `ScatterPositions` | 16 / 30 / 40 | 16 / 32 / 40 |
| `NarrowSums` | 10 | unused |

### Geometry accuracy checks

The [geometry tests](../../tests/test_interpolation_geometry_cuda.py) reuse the
[CPU oracles](../../tests/test_interpolation_geometry_cpu.py). The input to each op
is held fixed across 20 launches. Each launch must be finite on finite fixtures,
overwrite the output and lie within the original double Higham interval cast once
to the output dtype. Op 10 uses γ_(k + 1) for k owned samples. Op 11 uses
γ_(D k + 2) for k incident ok corners, with absolute products summed before
dot-product cancellation. Unused rows and other exact zeros get a separate byte check.

[Phase 3B aggregate guards](#gradient-accuracy-checks) apply to D-component corner
rows for op 10 and vertex rows for op 11. The table gives the last launch's guards,
with limits in parentheses, and the maximum elementwise spread and absolute error
over all launches against the unrounded NumPy reference. L1 loss is one minus the
minimum ratio above the noise floor, limited to 1e−5. Cosine gap is one minus cosine.
Bits denote the public storage dtype. All measurements used one CPU thread.

Grid is the 2³ Kuhn grid with 44 channels. Slab, slice and gather select `[1:4]`,
`[2]` and four flattened samples with a repeated index on the jittered grid.
Adult uses 8,192 sampled IDs. Fan-in uses 8,192 segments incident on vertex zero.

| Fixture | Bits | Op | Rows above floor | L1 loss | Relative L2 | Cosine gap | Signed bias | Spread | Max error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Grid | 32 | 10 | 140 | 3.768e-8 | 2.574e-8 (2.574e-8) | 3.175e-16 (3.312e-16) | 1.843e-9 (2.246e-8) | 0 | 1.442e-6 |
| Grid | 32 | 11 | 27 | 3.869e-8 | 2.750e-8 (2.750e-8) | 3.642e-16 (3.782e-16) | -4.512e-10 (2.267e-8) | 0 | 4.676e-7 |
| Slab | 32 | 10 | 103 | 4.003e-8 | 2.234e-8 (2.234e-8) | 2.482e-16 (2.494e-16) | -1.434e-9 (1.912e-8) | 0 | 7.092e-8 |
| Slab | 32 | 11 | 19 | 3.689e-8 | 2.462e-8 (2.462e-8) | 2.750e-16 (3.031e-16) | -6.957e-9 (2.171e-8) | 0 | 7.476e-8 |
| Slice | 32 | 10 | 50 | 3.163e-8 | 2.051e-8 (2.051e-8) | 1.891e-16 (2.104e-16) | -7.475e-11 (1.857e-8) | 0 | 3.049e-8 |
| Slice | 32 | 11 | 13 | 4.149e-8 | 3.253e-8 (3.253e-8) | 3.353e-16 (5.291e-16) | 3.827e-9 (2.791e-8) | 0 | 4.319e-8 |
| Gather | 32 | 10 | 3 | 1.075e-8 | 4.051e-9 (4.051e-9) | 8.158e-18 (8.205e-18) | -2.495e-9 (3.701e-9) | 0 | 8.675e-9 |
| Gather | 32 | 11 | 3 | 3.188e-8 | 3.409e-8 (3.409e-8) | 5.024e-16 (5.812e-16) | 1.225e-8 (3.389e-8) | 0 | 4.436e-8 |
| Adult | 32 | 10 | 23460 | 4.043e-6 | 2.546e-8 (2.546e-8) | 3.231e-16 (3.240e-16) | -7.591e-11 (2.165e-8) | 0 | 5.861e-8 |
| Adult | 32 | 11 | 15406 | 5.500e-8 | 2.500e-8 (2.500e-8) | 3.125e-16 (3.126e-16) | -7.415e-11 (2.146e-8) | 0 | 2.799e-8 |
| Fan-in | 32 | 10 | 16384 | 5.898e-8 | 2.527e-8 (2.527e-8) | 3.193e-16 (3.193e-16) | 0 (2.140e-8) | 0 | 4.516e-4 |
| Fan-in | 32 | 11 | 8192 | 4.966e-8 | 2.445e-8 (2.445e-8) | 2.989e-16 (2.990e-16) | 1.097e-17 (2.055e-8) | 6.908e-10 | 1.035e-4 |
| Grid | 64 | 10 | 140 | 3.331e-16 | 6.895e-17 (2.427e-15) | 2.078e-33 (2.945e-30) | -2.113e-19 (2.120e-15) | 7.105e-15 | 7.105e-15 |
| Grid | 64 | 11 | 27 | 3.331e-16 | 1.418e-16 (4.246e-14) | 1.002e-32 (9.014e-28) | 2.322e-17 (3.030e-14) | 0 | 3.553e-15 |
| Slab | 64 | 10 | 103 | 0 | 0 (2.356e-15) | 0 (2.775e-30) | 0 (1.859e-15) | 2.220e-16 | 2.220e-16 |
| Slab | 64 | 11 | 19 | 4.441e-16 | 1.806e-16 (3.073e-14) | 1.623e-32 (4.722e-28) | 9.495e-17 (2.686e-14) | 4.441e-16 | 4.441e-16 |
| Slice | 64 | 10 | 50 | 0 | 0 (1.689e-15) | 0 (1.427e-30) | 0 (1.416e-15) | 0 | 0 |
| Slice | 64 | 11 | 13 | 1.110e-16 | 5.694e-17 (2.513e-14) | 1.560e-33 (3.159e-28) | -2.146e-17 (1.902e-14) | 0 | 1.110e-16 |
| Gather | 64 | 10 | 3 | 0 | 0 (4.646e-16) | 0 (1.079e-31) | 0 (5.082e-16) | 0 | 0 |
| Gather | 64 | 11 | 3 | 0 | 0 (4.631e-15) | 0 (1.072e-29) | 0 (4.536e-15) | 0 | 0 |
| Adult | 64 | 10 | 24069 | 1.077e-14 | 4.901e-19 (4.490e-16) | 1.201e-37 (1.008e-31) | 2.073e-21 (4.449e-16) | 6.939e-18 | 6.939e-18 |
| Adult | 64 | 11 | 15553 | 4.441e-16 | 2.461e-17 (3.101e-14) | 3.028e-34 (4.807e-28) | 1.446e-19 (3.219e-14) | 1.110e-16 | 1.110e-16 |
| Fan-in | 64 | 10 | 16384 | 0 | 0 (4.440e-16) | 0 (9.857e-32) | 0 (4.407e-16) | 0 | 0 |
| Fan-in | 64 | 11 | 8192 | 0 | 4.631e-15 (1.151e-10) | 1.072e-29 (6.628e-21) | 7.303e-17 (1.816e-12) | 4.954e-10 | 5.813e-10 |

Float32 bounds often coincide with the measured relative L2 because both endpoints
round to the same float. In the single-segment cancellation case the reference has
too little signal for the relative guards. The interval still applies. Op 10's
maximum errors were 1.44e−9 and 7.37e−10 in float32 and float64, with spreads
1.81e−9 and 8.44e−10. For op 11 on the shared vertex the float64 relative L2 limit
is much looser than on the grid. Retain the cancellation fixtures when evaluating
tighter limits in Phase 3D.

### Phase 3C cluster measurements

The [independent review](build.md#phase-3c-review) measured the adult atlas
(7,109,137 samples, 44 channels last) on Tesla V100-PCIE-32GB and A100-SXM4-80GB.
Timings are median / p95 in ms. The two `rel_l2` columns compare each op with CPU
on identical inputs. Both builds used 16–24 registers for `ScatterMoments`, 16–40
for `ScatterPositions` and 12 for `NarrowSums`, with zero stack and spill bytes.

| Op | Storage | V100 ms | A100 ms | V100 `rel_l2` | A100 `rel_l2` |
|---|---|---:|---:|---:|---:|
| `forward` | float32 | 4.526 / 4.528 | 1.822 / 1.825 | 3.395e-8 | 3.395e-8 |
| `vjp_values` | float32 | 24.602 / 24.668 | 18.564 / 19.333 | 0 | 0 |
| `vjp_bary` | float32 | 2.764 / 2.778 | 1.364 / 1.366 | 4.926e-8 | 4.926e-8 |
| `simplex_moments` | float32 | 3.118 / 3.199 | 3.176 / 3.703 | 0 | 0 |
| `vertex_grad` | float32 | 0.279 / 0.284 | 0.222 / 0.895 | 0 | 0 |
| `simplex_moments` | float64 | 2.973 / 2.983 | 3.110 / 3.123 | 1.393e-16 | 1.535e-16 |
| `vertex_grad` | float64 | 0.219 / 0.224 | 0.111 / 0.113 | 2.456e-16 | 2.483e-16 |

On the 64³ synthetic grid, float32 scatters took 0.13–0.25 ms at the median and
0.90–3.85 ms at p95. Float64 p95 stayed close to the median (0.017–0.095 ms).
Only float32 needs a temporary double buffer. The effect of memory pool releases
at synchronisation remains unmeasured.

Float64 `vjp_bary` medians for channels last versus first were 4.91 versus
2.36 ms on A100 and 32.45 versus 4.96 ms on V100. Float64 `forward` on V100
took 30.94 versus 8.24 ms. Account for layout and GPU when interpreting the
laptop tuning results.

## Error checking of CUDA API calls (internal)
- CUDA API calls other than launches are checked like launches and raise the same
  `std::runtime_error("CUDA error: …")`: `cudaMallocAsync`, `cudaMemsetAsync`, `cudaMemcpyAsync`
  and `cudaStreamSynchronize` in the ops, `cudaGetDevice`, `cudaSetDevice` and the driver lookup
  in the binding's device guard. Two calls are not checked: `cudaFreeAsync` in the destructor of
  a temporary buffer, and the restore of the device after an op that threw.
