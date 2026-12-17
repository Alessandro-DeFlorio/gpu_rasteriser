# The CUDA backend (2026-12-17)

The six raster ops and [forward interpolation](#forward-interpolation) in `tetvox/cuda.hpp`
run on the current device and caller-supplied stream.
`cuda.cu` and `cpu.cpp` use the same per-element procedures in `tetvox/raster.hpp`.
The Python wrappers in `src/tetvox/raster.py` and `src/tetvox/interpolation.py` call the CUDA overloads in
`csrc/bindings/module.cpp`. ADR 0012 covers device selection, validation and allocations.
ADR 0013 selects the K3 launcher and records the performance trade-offs.

## How it is built
- **One thread per index.** `detail::for_each` in `csrc/src/cuda_common.cuh` launches
  `for_each_kernel<Body>` with 128 threads per block for setup, both validation passes, skipped
  counts, barycentrics, claims and interpolation. It checks `cudaGetLastError` after launch. A non-positive
  count launches nothing. More than 2³¹ − 1 blocks (about 2.7·10¹¹ items) raises
  `std::runtime_error`. The K3 row count has no such limit.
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

The CPU and CUDA implementations share the loop body. Each owned sample reconstructs
π₀ in the input dtype and gathers D + 1 vertex row pointers once. Indexing the
connectivity array inside the channel loop caused repeated loads in the generated
PTX. Hoisting those pointers reduced the 3D float32 kernel to four connectivity
loads outside the loop. Each of the 128 threads in a block processes one sample.
Unowned samples write positive zero before any weight or vertex gather.

### Measurements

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
layout conversions. Cooperative channel processing remains a Phase 3D experiment.

The compiler reported 38, 40, 40 registers in 1D, 2D and 3D for float32 and
40, 48, 48 for float64. The widened 3D control used 56 registers. All had zero
stack frame and spill bytes. See the [build procedure](build.md#cuda-interpolation-checks).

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

## Error checking of CUDA API calls (internal)
- CUDA API calls other than launches are checked like launches and raise the same
  `std::runtime_error("CUDA error: …")`: `cudaMallocAsync`, `cudaMemsetAsync`, `cudaMemcpyAsync`
  and `cudaStreamSynchronize` in the ops, `cudaGetDevice`, `cudaSetDevice` and the driver lookup
  in the binding's device guard. Two calls are not checked: `cudaFreeAsync` in the destructor of
  a temporary buffer, and the restore of the device after an op that threw.
