# Phase 3C handoff — CUDA geometry gradients

Prepared 2026-12-17 on `differentiable-interpolation`, updated 2026-12-21 after
post-3B kernel tuning (`82ec7c0`) and owner sign-off on all pre-coding decisions
([ADR 0017](../decisions/0017-cuda-interpolation.md#phase-3c-decisions-2026-12-21)).
**Next implement only CUDA ops 10 and 11**:
`simplex_moments` and `vertex_grad`. CUDA op 12, full-chain verification and profiling
(3D), the CUDA SAMSEG cost (5/6) and Torch autograd (4) come later.

This brief is self-contained. Read it, then the documents it links, before any code.

## What carries forward

- **Contract.** [ADR 0017](../decisions/0017-cuda-interpolation.md) settles D1–D5 and
  the Phase 3B refinements. [ADR 0015](../decisions/0015-cpu-interpolation.md) gives
  the signatures, masking rules and the CPU reference.
  [ADR 0012](../decisions/0012-cuda-backend-contract.md) covers streams and devices.
  The [derivation](../knowledge/samseg-math.md#differentiable-interpolation) gives the
  mathematics. For ops 10–11 the ADRs already settle:
  - products and inverse geometry widened to double, direct `atomicAdd(double)` into
    a zeroed `Temporary<double>` for float32 or into `out` for float64, one cast (D1);
  - FMA contraction allowed (D2);
  - asynchronous, no device read-back. `simplex_id` in `[-1, S)`, connectivity in
    `[0, N)` and `setup.status[owner] == ok` for op 10 are unchecked caller
    preconditions (D3). The CPU keeps rejecting them;
  - host `check_disjoint` against every input, including all seven setup arrays (D4);
  - the test layers (D5).
- **Phase 3B code to reuse.** Read the
  [kernels and results](../knowledge/rasteriser-cuda.md#interpolation-gradients) first.
  - [interpolation_cuda.cu](../../csrc/src/interpolation_cuda.cu): op 8 is the scatter
    pattern. Host checks, `check_launch_size` for every launch, the empty shortcuts,
    `fill_bytes` to zero the sums, `for_each`, then `NarrowSums` for float32.
  - [cuda_common.cuh](../../csrc/src/cuda_common.cuh): `check_launch_size`, `for_each`,
    `Temporary`, `fill_bytes`.
  - [interpolation_common.hpp](../../csrc/src/interpolation_common.hpp): `ByteRange`,
    both `check_disjoint` overloads, `zero_upstream` (host and device).
  - [interpolation.hpp](../../csrc/include/tetvox/interpolation.hpp):
    `reconstruct_barycentrics`, `simplex_inverse` and `corner_position_grad` are
    already host and device procedures.
  - [interpolation_cpu.cpp](../../csrc/src/interpolation_cpu.cpp): the CPU ops 10–11
    whose host checks and loop bodies the CUDA ops should share where it keeps the CPU
    bytes identical.
  - [module.cpp](../../csrc/bindings/module.cpp): `bind_interpolate` binds ops 7–9 per
    backend. Ops 10–12 sit in `bind_cpu_gradients_and_cost`.
  - [interpolation.py](../../src/tetvox/interpolation.py): ops 7–9 call
    `_check_allocation(..., cuda_enabled=_core.cuda_enabled)` and `_prepare_outputs`
    for new outputs. Ops 10–11 still call `_require_cpu`.
  - [CUDA gradient tests](../../tests/test_interpolation_vjp_cuda.py): `check_vjps`,
    `aggregate_guards` and the stream tests on the `case` fixture.
    `reduction_interval` in the [CPU VJP tests](../../tests/test_interpolation_vjp_cpu.py)
    gives the elementwise interval. The
    [CPU geometry tests](../../tests/test_interpolation_geometry_cpu.py) already use
    `check_reduction` for both ops (op 11 with D k + 1 terms).
- **Starting mappings** (R6 [§§2.5–2.6](../research/R6-external-differentiable-mesh-libs.md),
  which predates ADR 0017: its harnesses were discarded and its timings need
  re-measuring).
  - Op 10: one thread per sample. Skip `owner == −1` and an entirely zero `grad_bary`
    vector, reconstruct π₀ in T, then (D + 1) D atomic additions of
    `double(π_j) · double(ḡ_m)` into the owner's row. The adult float32 temporary is
    S (D + 1) D doubles, 31.0 MiB.
  - Op 11: one thread per simplex. Skip records that are not `ok`, build the double
    inverse once, skip entirely zero corner rows, then D atomic additions per corner
    into N D doubles (1.25 MiB on the adult atlas).
- **Phase 3B + tuning measurements for scale.** Adult atlas, 44 channels, float32
  (`82ec7c0`): op 7 took 4.9 ms channels last, op 8 took 43.1 ms channels last (42.6 ms
  channels first) for 1.23·10⁹ updates, op 9 took 5.1 ms last and 6.3 ms first.
  R6 measured about 4.9 ms for op 10 and 0.4 ms for op 11 with harnesses that no
  longer exist.

## Owner decisions (2026-12-21)

Settled before implementation and recorded in
[ADR 0017](../decisions/0017-cuda-interpolation.md#phase-3c-decisions-2026-12-21).
Do not reopen them.

1. **Aggregate test limits for ops 10–11.** Extend Phase 3B's derived-guard rule with
   no new constants: reuse `aggregate_guards` with the elementwise intervals of
   `check_moments` and `check_positions`, and record the measured values in
   `docs/knowledge/rasteriser-cuda.md` so Phase 3D can tighten float64 limits from data.
2. **Launch limits.** Match op 8: test both launch sizes on the host before any memset
   or write (unconditionally for both dtypes), throwing `std::runtime_error` with `out`
   untouched — `M` and `S (D + 1) D` for op 10, `S` and `N D` for op 11.
3. **Op 11 zero test.** Ship per-corner zero checks only (matching CPU op 11, no
   whole-simplex pre-check before geometry inversion). Leave any candidate comparison
   to Phase 3D.
4. **Benchmark.** Extend [benchmarks/interpolation.cu](../../benchmarks/interpolation.cu)
   with the shipped public ops 10–11, feeding op 10 `grad_bary` from op 9 on the same
   upstream gradient and op 11 the resulting `moments`, timing each op individually and
   reporting errors against CPU and issued atomic-update counts.
5. **C++ consumer.** Extend [examples/cpp/main.cpp](../../examples/cpp/main.cpp) to
   compare CUDA ops 10–11 with CPU in 1D–3D within the existing `kTol`.
6. **FMA and the inverse.** Keep `--fmad=true` (D2) and do not silently widen any test
   bound. If the elementwise interval of `check_positions` does not cover the contracted
   inverse on some fixture, stop and report the measured excess.
7. **Overflow of partial sums.** Float64 scatter outputs (ops 8, 10, 11) are
   unspecified when finite terms can overflow `DBL_MAX` in some addition order. Keep
   explicit `Inf`/`NaN` input tests (masking and propagation) and avoid asserting
   CPU/CUDA parity in the near-`DBL_MAX` overflow-cancellation regime.

## Implementation path

Let M be the flattened sample count, S the simplex count, N the vertex count.

1. Declare both ops in [cuda.hpp](../../csrc/include/tetvox/cuda.hpp) as in
   [cpu.hpp](../../csrc/include/tetvox/cpu.hpp) plus a trailing `cudaStream_t`. State
   the unchecked preconditions and the float32 temporaries in the header comment.
2. Move the host checks of CPU ops 10–11 into `interpolation_common.hpp` and share
   them. Check counts, `setup.num_simplices == connectivity.num_simplices`, byte sizes
   including the double buffer, and overlap with every input and setup array before
   any memset, launch or empty shortcut. The CPU keeps its owner, status and index
   pre-passes. Compare CPU output bytes before and after, as Phase 3B did for ops 7–9.
3. Add the kernels to `interpolation_cuda.cu`. With zero samples (op 10) or zero
   simplices (op 11) still overwrite a nonempty output with zeros. Skipped and unused
   rows must be +0.0.
4. Give `Cuda` the two wrappers in `module.cpp` and bind both ops per backend. Check
   dimension and shapes first, then construct `Backend::Scope` on all arrays, the
   seven setup arrays included, around the call and restore it on success. Keep op 12
   CPU-only. Regenerate the stub in a CUDA build.
5. In `interpolation.py` replace `_require_cpu` for ops 10–11 with the device check
   used by ops 7–9, covering the setup arrays. Allocate op 10 like `grad_bary` and
   op 11 like `moments`, and call `_prepare_outputs` for new outputs only.

## Verification

Start in `tetvox-dev` at the repository root. Check `git status --short --branch` and
run `python -m pytest -q -rs tests/test_interpolation*.py` for the baseline (after
`82ec7c0`, the full suite has 822 passes and six two-GPU skips).

- Add a CUDA geometry test file on the pattern of the Phase 3B one: 20 launches,
  poisoned outputs, the elementwise interval on every launch, exact zeros for unowned
  samples, zero gradients, skipped records and unused vertices, nonfinite masking, both
  dtypes, 1D–3D, slices, gathers, empty extents, cancellation and high fan-in.
  Adapt `test_geometry_cuda_rejection` so all-CUDA calls are rejected only in a
  CPU-only build. Keep mixed devices rejected before allocation.
- Reuse the stream tests: capture and replay, explicit and current streams, recycled
  storage, overlap with every setup array, device checks and detached tensors.
- Run the [Phase 3B checks](../knowledge/build.md#phase-3b-checks): all gates, the three
  sanitizer tools (`memcheck`, `initcheck`, `synccheck`) on the installed consumer,
  Python `memcheck` and `synccheck` on the new test file (note that `initcheck`
  synchronises around `cudaMallocAsync` temporaries, causing asynchrony tests to fail
  as documented in [build.md](../knowledge/build.md#ops-79-kernel-tuning-checks)), the
  isolated serial build, a temporary installed C++ probe for the host checks and launch
  limits, register and spill figures, and the benchmark.
- One GPU is available here. Record the multi-GPU tests as unverified on hardware.
- Update the knowledge files, the roadmap, the architecture notes, the README
  gradients section and the status line of ADR 0017, and write the Phase 3D handoff.
