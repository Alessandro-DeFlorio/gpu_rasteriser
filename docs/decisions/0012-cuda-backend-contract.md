# 0012 — CUDA backend contract: streams, devices, validation, temporary memory

Status: accepted (2026-12-14). Owner answers given while planning the first CUDA backend (ROADMAP
"Next"). Amends ADR 0009 (which ops synchronise; temporary memory) and settles its "CUDA stream
handling in Python is settled with the CUDA item". The K3 launcher stays open until the CUDA
item's benchmark (ADR 0010 D1); its winner gets its own ADR. Amended 2026-12-14 after the review
of phase 1 (see "Amendments").

**Amendment (2026-12-15, ADR 0013).** The launcher decision settles the stream contract. `locate` and
`rasterize` queue work without waiting for the stream. Their only temporary allocation is an
8-byte counter from the unchanged default pool. The validation and result waits are unchanged.

## Decision

**Python stream.** Every op takes a keyword `stream: int | None = None`, a raw `cudaStream_t`
handle. `None` means the current stream of the inputs' framework:
`torch.cuda.current_stream(device).cuda_stream` for torch tensors, otherwise the legacy default
stream (0). So the ops follow `with torch.cuda.stream(s):` without extra arguments. The argument is
ignored for CPU arrays. In C++ the stream stays a required trailing parameter (ADR 0009).

**Device.** The C++ CUDA ops run on the current device; selecting it is the caller's job, as in
cub and thrust. The Python binding requires every array of a call to be on the same CUDA device
(`ValueError` otherwise) and makes that device current for the call if it is not already. After
the call it makes the previous device current again, but only if it switched and the previous
device has an active primary context (amendment 2).

**Validation keeps ADR 0008's contract on the GPU.** `setup_simplices` (simplex indices in
`[0, N)`) and `barycentrics` (the provisional `simplex_id` checks, ROADMAP) validate in a device
pre-pass whose result is read back, so they synchronise the stream and throw
`std::invalid_argument` (Python `ValueError`) before writing any output, as the CPU does.
`count_skipped` synchronises (it returns host values). `count_claims` is asynchronous. Whether
`locate` and `rasterize` synchronise depends on the K3 launcher (ADR 0010 D1: candidate (a) reads
back the row total, (b) and (c) do not) and is settled with it. This replaces ADR 0009's "only
`count_skipped` synchronises". Shape checks need no device data and stay on the host.

**Temporary memory.** Temporary device buffers (row offsets, work counters) are allocated
stream-ordered with `cudaMallocAsync`/`cudaFreeAsync` on the call's stream, from the device's
default memory pool. No workspace argument. ADR 0009's provisional plan becomes final; revisit only
if the benchmark shows a cost.

**Further defaults (proposed with the plan, not vetoed by the owner).**
- CUDA errors: each launch is checked with `cudaGetLastError` (no synchronisation); an error raises
  `std::runtime_error` (Python `RuntimeError`) with `cudaGetErrorString`. Errors of asynchronous
  work surface at the next checked call.
- `count_claims` counts with integer `atomicAdd` (diagnostic op; ADR 0006's "no atomics" concerns
  the ownership path).
- Amended by [ADR 0014](0014-cuda-ownership.md) on 2026-12-15. CUDA `locate` and `rasterize`
  require at most one claim per voxel centre after snapping and skipping. CPU semantics are unchanged.
- CCCL/cub, shipped with the CUDA toolkit, may be used for scans and reductions.
- `tetvox/cuda.hpp` declares `tetvox::cuda::*`, includes `<cuda_runtime_api.h>`, is installed in
  every build configuration, and stops with `#error` when included in a CPU-only build.
- With `out=None`, Python allocates outputs for numpy arrays and torch tensors (CPU and CUDA, on
  the input's device); other frameworks pass `out=` (ADR 0009).
- Python tests of the CUDA backend use torch CUDA tensors and skip when torch or a CUDA device is
  missing.
- Benchmark code that settles a design choice is committed under `benchmarks/`.

## Amendments (2026-12-14, review of phase 1)
1. **Tensors that require grad are rejected** (owner; settles ROADMAP's deferred question 3). The
   Python wrappers raise `TypeError` for every torch tensor argument that requires grad: inputs,
   fields of a `SimplexSetup` and `out=` arrays, on both backends. The message names the argument
   and ends "requires grad; pass tensor.detach()". The ops record no autograd graph, and the
   DLPack export does not refuse such a tensor by itself (nanobind 3.1 falls back to
   `to_dlpack`; `docs/knowledge/rasteriser-cuda.md`). The check uses the torch module the caller
   has imported; tetvox still never imports torch.
2. **What the binding restores.** Since CUDA 12, `cudaSetDevice` creates the primary context of
   the device it selects (84 MiB on the dev GPU for a context alone). Restoring unconditionally
   would therefore create a context on a GPU the process never used, for example on device 0 when
   a thread that has touched no device calls an op on `cuda:1` arrays. So the binding calls
   `cudaSetDevice` only when the arrays' device is not the thread's current one, and afterwards
   restores the previous device only if that device has an active primary context (read with
   `cuDevicePrimaryCtxGetState`, found through the runtime so that `_core` does not link the
   driver library). When the previous device has no context, the thread's current device stays
   the arrays' device after the call. A restore that fails after a successful op raises
   `RuntimeError`; after an op that threw, the op's exception is the one reported.

## Why
- Following the framework's current stream is what users of torch expect; a fixed default would
  silently race with work queued on a non-default torch stream.
- A wrong simplex index on the GPU reads out of bounds. Keeping the CPU's contract makes both
  backends fail the same way; the price is one small synchronisation in `setup_simplices` (once
  per mesh position) and in `barycentrics`, and no graph capture of those two ops.
- `cudaMallocAsync` keeps every signature identical to the CPU backend's and is graph-capturable.

## Consequences
- ADR 0009's sentence "Only `count_skipped` synchronises; every other op is asynchronous, so CUDA
  graph capture works" now reads: `count_skipped`, `setup_simplices` and `barycentrics`
  synchronise; `count_claims` is asynchronous; `locate` and `rasterize` follow the launcher ADR.
- The torch allocation path of the Python wrappers is built with the CUDA backend.
