# I1 follow-up — CUDA fixes before merge

Implement this brief in one pass on `cuda-backend`. The reviewed tip was `a8829f8` against
`main` at `9b6878d`. Check the current branch and working tree first. Preserve existing work.
Leave the changes for review without committing, pushing or merging. This brief is the full task.
The three phases in [I1](I1-cuda-backend.md) are complete.

Read `CLAUDE.md`, the [roadmap](../ROADMAP.md#in-progress), [architecture](../architecture.md),
[ADR 0012](../decisions/0012-cuda-backend-contract.md),
[ADR 0013](../decisions/0013-k3-launcher.md) and the
[CUDA notes](../knowledge/rasteriser-cuda.md), especially the section on torch's allocator.
The decisions below settle the scope. Keep the public signatures, CPU behaviour, geometry,
K3 scheduling and default pool settings unchanged.

## 1. Fix the explicit-stream output race

In [raster.py](../../src/tetvox/raster.py), `_empty` allocates on torch's current stream A.
When the caller passes an explicit stream B, the caching allocator may return storage with
writes still pending on A. B can finish writing a correct result before an old A write overwrites
it. `record_stream(B)` protects against subsequent reuse when the result is dropped. It cannot
order earlier writes. See [PyTorch's write-only example](https://docs.pytorch.org/docs/2.12/notes/cuda.html#cuda-streams).

- Keep allocation on A. In the shared output helper, resolve the writer on the output device
  as today, including handle 0 via `torch.cuda.default_stream(device)`. Get A with
  `torch.cuda.current_stream(device)`. When the handles differ, enqueue
  `writer.wait_stream(allocation_stream)` once per call after allocation and before dispatch.
  Keep recording every allocated output on the writer. Use a device-side dependency only.
- Cover `setup_simplices`, `locate`, `barycentrics`, `rasterize` and `count_claims`, including all
  seven setup fields and both raster outputs. Keep `stream=None`, CPU, non-torch and caller-owned
  `out=` paths free of new waits. Callers remain responsible for ordering and lifetime of their
  inputs and supplied outputs. Retain the existing validation and result waits.
- Explain both directions of the dependency in the helper, Python docs and CUDA notes.
  Keep torch optional. Do not introduce a host or device-wide synchronisation.

### Regression test

Add coverage to [test_raster_cuda.py](../../tests/test_raster_cuda.py). The existing tests
exercise early disposal of outputs. This test must exercise earlier use of the same storage.

1. Make a valid 1D segment from 0 to 8, connectivity `[[0, 1]]`, grid `(262144,)`. Prepare
   setup and expected results, warm up the operation and sentinel fill, and finish that work.
   Use two distinct torch streams A and B. Keep inputs alive and ready on both.
2. With A current, allocate an int32 tensor of grid shape. Save its `data_ptr()`, queue
   `keep_busy(A)` and `fill_(77)` on A, then drop the tensor. Immediately call
   `tetvox.locate(setup, shape, stream=B.cuda_stream)` without `out=` while A remains current.
   Do not insert a test-side wait between the old write and the call.
3. Check storage reuse by pointer, finish both streams and compare the entire result with CPU.
   The review reproduced 262,144 stale elements on the old branch for `locate`, `count_claims`
   and the ID output of `rasterize`. The wait above prevented corruption in the same experiment.
   Exercise at least one reproducible reuse case. Warm the allocator or retry with bounded
   attempts if needed. A different pointer alone proves nothing. Report allocator limitations
   explicitly. Avoid pass criteria based on elapsed time.
4. Demonstrate failure before the fix and success after it. Preserve the existing lifetime,
   explicit default stream, current stream and asynchronous `out=` tests.

## 2. Make validation writes atomic

In [cuda.cu](../../csrc/src/cuda.cu), replace the plain `*flag = 1` in `FlagInvalid` with
`atomicExch(flag, 1)` inside the existing failure branch. Correct the comment and CUDA notes.
Concurrent writes of the same value still race. Keep the single flag, validation order,
exceptions and untouched-output guarantee. Add cases with many invalid entries spanning
multiple blocks for both `setup_simplices` and `barycentrics`, with sentinel outputs.

The owner's cost condition is satisfied on the review machine. On 2026-12-15 a temporary
comparison of the validation kernels on the valid adult atlas gave the following medians.

| Kernel | Plain store | Atomic exchange |
|---|---:|---:|
| Vertex indices | 14.381 µs | 14.383 µs |
| Voxel simplex IDs | 591.77 µs | 592.06 µs |

RTX PRO 1000 Blackwell laptop, nvcc 13.5, Release flags, float32 setup, 181×217×181 grid.
CUDA events measured 60 paired samples after 10 warm-ups, alternating order, 100 index or
5 ID launches per sample. These isolate the kernels and exclude flag allocation and readback.
Both changes were below 0.1% and within observed variation. Only invalid inputs execute the
atomic. No new benchmark infrastructure or timing threshold is needed.

## 3. Document the CUDA ownership precondition

Documentation only. Leave ordinary K3 stores, CPU atomics and the diagnostic kernel in place.
Do not add per-voxel atomics, overlap detection, automatic validation passes or a new cost op.

- CUDA `locate` and `rasterize` require **at most one claim per voxel centre** among the
  remaining simplices after snapping and skipping. Holes and unowned voxels are allowed.
  Multiple claims cause concurrent writes and are unsupported. No winner, ID/weight agreement
  or CPU/GPU parity is guaranteed. Shared faces in a valid tiling follow the existing tie-break.
- `setup_simplices` flags nonpositive snapped determinants, and `count_skipped` reports them.
  Zero skips does not prove unique ownership. Two identical positively oriented simplices
  are a counterexample. Use `count_claims` directly on setup to diagnose overlap before
  ownership rasterisation if needed. Keep the existing overlapping-mesh diagnostic test.
- For future optimisation, reject a folded or collapsed trial with `+inf` **before** launching
  ownership rasterisation. A penalty evaluated afterwards cannot prevent a write race.
  This is the intended evaluation policy in [ADR 0005](../decisions/0005-scope-and-contracts.md)
  and [R2 §A2](../research/R2-decoupling-cost-from-rasteriser.md). Today's geometry ops
  return no energy. Leave the prior and the choice of snapped versus original geometry open.
- Put the precondition in the README, Python and C++ CUDA API docs, and reconcile architecture
  and CUDA notes. Flag the distinction from the weaker unspecified-result wording in
  [ADR 0008](../decisions/0008-rasteriser-sub-decisions.md) and ADR 0012. Propose a short
  clarification for owner review without marking a new ADR accepted or revising CPU semantics.

## 4. Require CUDA Toolkit 12.5 for CUDA-enabled Python builds

[DeviceScope](../../csrc/bindings/cuda_device_scope.hpp) uses
`cudaGetDriverEntryPointByVersion`, absent in [12.4.1](https://docs.nvidia.com/cuda/archive/12.4.1/cuda-runtime-api/group__CUDART__DRIVER__ENTRY__POINT.html)
and available in [12.5](https://docs.nvidia.com/cuda/archive/12.5.0/cuda-runtime-api/group__CUDART__DRIVER__ENTRY__POINT.html).

Update README installation instructions and [build notes](../knowledge/build.md). In the
root CMake configuration require `CUDAToolkit` 12.5 or newer when both CUDA and Python are
enabled. Fail clearly at configure time on older toolkits. Keep CPU-only builds independent
of CUDA and avoid imposing the binding's minimum on standalone C++ builds or consumers.
Keep the existing driver lookup and torch environment pins. Verify supported configurations
and report whether an older toolkit was available to test rejection.

## 5. Flag the shared 1D overflow only

Record a follow-up in [ROADMAP](../ROADMAP.md). At `snap_bits=14`, the 1D segment from
`-2**48` to `+2**48` with indices `[[0, 1]]` is within the allowed range. Both backends
reported it inverted and returned `[-1, -1, -1]` on a three-sample grid. The snapped endpoint
difference is 2⁶³. In [raster.hpp](../../csrc/include/tetvox/raster.hpp) the determinant
subtraction runs in int64 before widening. Also review the plane-at-origin subtraction in a
future fix. No arithmetic, status, range or test changes for this issue in this pass.

## Verification and handoff

From the repository root with the existing editable install, run the focused tests during
development and the full checks after the changes.

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate tetvox-dev
python -m pytest -q -rs tests/test_raster_cuda.py
scripts/check.sh -rs
git diff --check
git status --short
```

The reviewed baseline passed 245 Python tests with two multi-GPU skips, both C++ package
builds and 30 K3 cases at both batch sizes. Retain those checks and the real atlas tests.
Update roadmap status without marking the branch merged. Report changed files, the allocator
reproduction before and after, validation coverage, build results, skip reasons, any proposed
contract clarification and remaining uncertainties. Leave merge approval to the owner.
