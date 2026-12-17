# Phase 3B handoff — CUDA interpolation gradients

Prepared 2026-12-17 on `differentiable-interpolation`. Phase 3A landed in
`12c7f72` and passed [independent review](../knowledge/build.md#phase-3a-review).
**Next implement only CUDA ops 8 and 9** as independent vector-Jacobian products
(VJPs). The CPU implementations are available. Geometry gradients follow in 3C,
full-chain verification and profiling in 3D, CUDA SAMSEG and performance work
in 5/6, then optional Torch autograd in 4. See the [roadmap](../ROADMAP.md#next).

## What carries forward

Read [ADR 0017](../decisions/0017-cuda-interpolation.md) first. It settles the
owner's R6 decisions D1–D5. Use [ADR 0015](../decisions/0015-cpu-interpolation.md)
for the signatures, masking and CPU reference, [ADR 0012](../decisions/0012-cuda-backend-contract.md)
for stream and device handling, and the [derivation](../knowledge/samseg-math.md#differentiable-interpolation)
for the mathematics. The [R6 draft](../research/R6-external-differentiable-mesh-libs.md)
predates these choices. Its proposals for widened CUDA op 9, a default C++ stream
and device index validation were superseded.

- [Forward interpolation](../knowledge/rasteriser-cuda.md#forward-interpolation)
  uses one thread per sample, 128 threads per block, 64-bit offsets, both layouts
  and all six dtype/dimension instantiations. Hoisting vertex row pointers stopped
  repeated connectivity loads in the inner loop. The selectable accumulator in
  [interpolation.hpp](../../csrc/include/tetvox/interpolation.hpp) defaults to
  double for CPU callers. CUDA op 7 uses the input dtype and permits FMA.
- The [committed benchmark](../../benchmarks/interpolation.cu) isolates arithmetic
  at fixed thread mapping. Native float32 on the adult 44-channel field took
  18.655 ms channels last and 6.866 ms channels first. Layout conversions, gradients
  and cost are excluded. The [seven-class diagnostic](../knowledge/samseg-data-term-benchmark.md#cuda-forward-precision)
  changed only op 7. The position gradient changed by 1.343e−8 relative L2 with
  the benchmark floor. Without it, native interpolation produced 70 zero mixtures
  versus 67 widened. Keep the floor a caller decision.
- R6 §§2.3–2.4 give starting mappings. The temporary harnesses were discarded.
  The op 8 throughput estimate was corrected during review. Count issued updates
  and measure the actual kernel before inferring utilisation. Defer D6–D8
  (cooperative dispatch, warp reductions and layout tiling) to profiling.

## Owner decisions (2026-12-17)

Settled before implementation and recorded in
[ADR 0017](../decisions/0017-cuda-interpolation.md#phase-3b-decisions-2026-12-17).
Do not reopen them.

- **Op 8 test limits.** Derive every aggregate guard from the elementwise bound of
  `check_reduction` in the [CPU VJP tests](../../tests/test_interpolation_vjp_cpu.py).
  Add no new constants. The ADR gives the noise floor and the implied limits. Record
  the measured metrics in `docs/knowledge/`.
- **Timings.** Extend the [committed benchmark](../../benchmarks/interpolation.cu) to
  time the public CUDA ops 8–9 in both layouts and dtypes, on the synthetic grid and
  the optional adult atlas. Report errors against the CPU ops and the issued update
  count (owned samples with a nonzero upstream vector × C × (D + 1)). Compare no kernel
  candidates.
- **Launch limit.** Split the block-count test out of `for_each` in
  [cuda_common.cuh](../../csrc/src/cuda_common.cuh). Op 8 applies it to M × C and N × C
  before its memset.
- **Op 8 mapping.** Thread k reads `grad_field[k]` in both layouts. That gives
  (s, c) = (k / C, k mod C) for channels last and (k mod M, k / M) for channels first.
- **Shared op 9 body.** Put the per-sample body in
  [interpolation_common.hpp](../../csrc/src/interpolation_common.hpp) with a selectable
  accumulator, as op 7 did. CPU keeps double and CUDA uses T. CPU outputs must stay
  bit-identical. Compare bytes before and after the change.
- **C++ consumer.** Compare CUDA ops 8–9 with the CPU results using the existing `kTol`.

## Implementation path

Hold ownership fixed. Let M be the flattened sample count, G the sample shape,
N the vertex count, C the channel count and u the upstream field gradient.
Only u switches between `(*G, C)` and `(C, *G)`. Keep vertex tables `(N, C)`.

| CUDA op | Computation and initial mapping |
|---|---|
| 8 · `interpolate_vjp_values` | One thread per sample and channel. Reconstruct π₀ in T with no clamp. Widen each weight and upstream component **before** multiplying, then `atomicAdd` into each incident vertex row in double. Require `num_vertices` even with `out=`. |
| 9 · `interpolate_vjp_bary` | One thread per sample. Write `(*G, D)` using D dot products of `values[m] − values[0]` with u in local corner order. Use T for differences, products and sums. There is no barycentric input. |

1. Mirror [cpu.hpp](../../csrc/include/tetvox/cpu.hpp) in
   [cuda.hpp](../../csrc/include/tetvox/cuda.hpp) with a required trailing
   `cudaStream_t`. Share host checks from [interpolation_cpu.cpp](../../csrc/src/interpolation_cpu.cpp)
   through [interpolation_common.hpp](../../csrc/src/interpolation_common.hpp).
   Validate counts before constructing `ByteRange`. Check every input, the output,
   and op 8's double buffer size before any memset, write or empty shortcut.
   CPU keeps its index pre-passes. CUDA trusts owners in `[-1, S)` and vertex
   indices in `[0, N)`. Invalid values can cause out-of-bounds reads or writes.
2. Extend [interpolation_cuda.cu](../../csrc/src/interpolation_cuda.cu). Use
   [stream-ordered helpers](../../csrc/src/cuda_common.cuh) for zeroing and
   launches. For op 8 zero the float64 output directly or use a zeroed
   `Temporary<double>` of N × C elements for float32, casting once after reduction.
   For M = 0 overwrite any nonempty result with zeros. For C = 0 op 9 still
   writes M × D zeros. Respect `for_each`'s grid limit for both M × C and N × C.
3. Ignore unowned samples before gathers. An entirely zero u (including −0)
   masks NaN and Inf. With mixed `[0, 1]` and an infinite weight, op 8 must
   propagate NaN in channel zero. A per-channel zero shortcut alone is unsafe.
   R6 §2.3 describes checking the whole vector in the nonfinite case.
4. Split ops 8–9 out of `bind_cpu_gradients_and_cost` in
   [module.cpp](../../csrc/bindings/module.cpp). Follow the reviewed
   `bind_interpolate` order. Check layouts, dimension and shapes first, then
   construct `Backend::Scope` on all arrays immediately around the call and restore
   it on success. Keep ops 10–12 CPU-only. Regenerate the stub in a CUDA build.
5. In [interpolation.py](../../src/tetvox/interpolation.py) retain signatures,
   detached tensors and DLPack support. Pass `cuda_enabled=_core.cuda_enabled` to
   `_check_allocation`. Allocate like `grad_field` and call `_prepare_outputs` only
   for new outputs. Keep `_stream(grad_field, stream)`. Callers own ordering and
   lifetimes of inputs and supplied outputs.

## Verification

Start in `tetvox-dev` at the repository root. Check `git status --short --branch`
and run `python -m pytest -q -rs tests/test_interpolation*.py` for the baseline.

- Use the [NumPy oracle](../../tests/interpolation_reference.py) and
  [CPU VJP tests](../../tests/test_interpolation_vjp_cpu.py). Adapt `test_reject_cuda`
  so all-CUDA calls are rejected only in a CPU-only build. Preserve rejection of
  mixed devices before allocation and poisoned outputs on failed host checks.
- Keep original weight precision in the reference. Stress repeated owners, high
  fan-in, unused vertices, slices, unordered gathers, empty extents, cancellation,
  underflow and both layouts in 1D–3D. Test nonfinite masking separately from the
  NumPy formula. The CPU op 9 example `(2²⁴ − (−1)) − 2²⁴` gives 1 after widening
  and 0 in native float32. Keep CPU expectations intact.
- Apply ADR 0017 D5 over 20 launches. Check op 9 determinism and native error
  bounds. For op 8 include final rounding, magnitude bounds by fan-in, finite
  outputs on finite fixtures, row L1 ratios above the noise floor, relative L2,
  cosine, signed bias and spread. Record how any noise floor is derived.
- Reuse [op 7 stream tests](../../tests/test_interpolation_cuda.py) for capture
  and replay, explicit and current streams, recycled storage, overlap, device
  checks and detached tensors. Check the installed [C++ consumer](../../examples/cpp/main.cpp),
  [full suite and sanitizer](../knowledge/build.md#cuda-interpolation-checks)
  and [isolated serial build](../knowledge/build.md#phase-2a-baseline).
  Keep local atlases optional and record skipped coverage.
