# The CUDA backend (facts, 2026-12-14)

Code: `csrc/include/tetvox/cuda.hpp`, `csrc/src/cuda.cu`, `csrc/src/common.hpp` (helpers shared
with the CPU backend), the `Cuda` overloads in `csrc/bindings/module.cpp` with their device guard
`csrc/bindings/cuda_device_scope.hpp`, `src/tetvox/raster.py`.
Tests: `tests/test_raster_cuda.py` (torch CUDA tensors against the CPU backend). Contract: ADR 0012.
State: phase 1 of brief `I1-cuda-backend` (ops 1–6 with K3 launcher (a)), reviewed, with the fix
round of the same day; the launcher is still open (ADR 0010 D1).

## How it is built
- **One kernel template.** `for_each_kernel<Body>` runs `body(i)` in thread `i`; every op is a
  functor (`SetupSimplex`, `CountRows`, `RasterRow`, `BarycentricsOfVoxel`, `CountClaims`,
  `CountSkipped`, `FlagInvalid<Valid>`) queued by the host function `for_each(n, body, stream)`,
  which checks the launch with `cudaGetLastError`. Nothing is launched for `n ≤ 0`: a negative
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
  read back (`cudaMemcpyAsync` + `cudaStreamSynchronize`) → `RasterRow`, one thread per row: binary
  search for the simplex, `load_record`, `row_span`, then one store of the id and, for `rasterize`,
  `plane_values` + `barycentric` and D stores per owned voxel.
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
| `RasterRow`, ids only (`locate`) | 34 / 48 / 64 | 34 / 48 / 64 | 872 |
| `RasterRow`, ids and π (`rasterize`) | 40 / 48 / 72 | 40 / 56 / 80 | 976 |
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
  64–256 are within noise of each other; 512 is slower. Phase 2 tunes it.
- **Row index arithmetic.** Decomposing the row number with 32-bit divisions when the operands fit
  gave `locate` 3.80 ms against 3.99 in the run before it and left `rasterize` unchanged. That
  difference is no larger than the run-to-run spread of the unchanged code (3.83 to 3.99), so it
  shows no gain; not kept.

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

## Error checking of CUDA API calls (internal)
- CUDA API calls other than launches are checked like launches and raise the same
  `std::runtime_error("CUDA error: …")`: `cudaMallocAsync`, `cudaMemsetAsync`, `cudaMemcpyAsync`
  and `cudaStreamSynchronize` in the ops, `cudaGetDevice`, `cudaSetDevice` and the driver lookup
  in the binding's device guard. Two calls are not checked: `cudaFreeAsync` in the destructor of
  a temporary buffer, and the restore of the device after an op that threw.
