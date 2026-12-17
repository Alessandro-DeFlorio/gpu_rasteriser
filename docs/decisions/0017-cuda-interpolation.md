# 0017 — CUDA differentiable interpolation contract (Phase 3)

Status: accepted (2026-12-17). Records owner decisions on
[R6 D1–D5](../research/R6-external-differentiable-mesh-libs.md#decision-list) before
Phase 3A. Amends [ADR 0005](0005-scope-and-contracts.md) /
[ADR 0010](0010-dimension-generic-rasteriser.md) (D3 reduction precision),
[ADR 0012](0012-cuda-backend-contract.md) (validation and synchronisation for ops 7–11),
and [ADR 0015](0015-cpu-interpolation.md) (CUDA arithmetic, validation and output aliasing).

Phase 3A implements CUDA op 7 and host overlap checks on CPU ops 7–11.
Phase 3B implements CUDA ops 8–9 under the [decisions below](#phase-3b-decisions-2026-12-17)
([results](../knowledge/rasteriser-cuda.md#interpolation-gradients)).
CUDA ops 10–11 are scheduled for Phase 3C.

## Decisions

### D1 — Speed-first CUDA precision policy (Option C)
- Reconstruct $\pi_0 = T(1) - \sum_{j=1}^D \pi_j$ in input dtype `T` in increasing local
  index order without clamping, matching [ADR 0015](0015-cpu-interpolation.md).
- **Per-sample ops 7 (`interpolate`) and 9 (`interpolate_vjp_bary`):** compute products,
  vertex differences and channel sums in the call's native dtype `T` (`float` for
  `float32`, `double` for `float64`). Parameterise `interpolate_channel` in
  `csrc/include/tetvox/interpolation.hpp` with a selectable accumulator type defaulting
  to `double` so CPU calls stay unchanged while CUDA instantiates `Accum = T`.
  - The [controlled Phase 3A comparison](../knowledge/rasteriser-cuda.md#forward-interpolation)
    held the thread mapping and float32 storage fixed. Native arithmetic took 18.66 ms
    versus 35.72 ms widened on the 44-channel adult atlas, channels last. The earlier
    11.0 ms R6 result also changed the thread mapping. R6 measured 13.9 versus 36.0 ms
    for op 9. These results are specific to the development GPU.
  - There is no uniform ulp guarantee near cancellation or underflow. In the
    [seven-class check](../knowledge/samseg-data-term-benchmark.md#cuda-forward-precision),
    70 active mixtures were zero after native interpolation and 67 after widening.
    Pass float64 arrays when this matters. Evidence floors belong to the cost.
- **Scatter ops 8 (`interpolate_vjp_values`), 10 (`simplex_moments`), and 11
  (`vertex_grad`):** widen per-term products and inverse geometry to `double` and scatter
  via direct L2 `atomicAdd(double)` into a zeroed `Temporary<double>` buffer (or directly
  into `out` for `float64`), casting once to `float` on output.
  - R6 measured direct double atomics at 34.6 ms versus 95.6 ms for two-level
    float32-local / float64-global reductions on op 8 and 4.91 versus 5.54 ms on
    op 10. Pure float32 atomics gave a maximum absolute error of 1.759 on op 8.
    The separate atomic microbenchmark cannot establish peak utilisation for
    these kernels (see the correction in R6 §2.3).
  - This supersedes the *"float32 inside a block, float64 across blocks"* clause of
    ADR 0005 and ADR 0010 D3.
- **CPU baseline unchanged:** CPU ops 7–11 retain ADR 0015's `double`-widened `float32`
  arithmetic as the accuracy baseline.

### D2 — Allow FMA contraction (Option A)
- Keep standard `nvcc` `--fmad=true` (`FMA` / `DFMA`) contraction across CUDA ops 7–11,
  consistent with CUDA `barycentrics` ([ADR 0012](0012-cuda-backend-contract.md)).

### D3 — Asynchronous CUDA ops 7–11 without device index pre-passes (Option B)
- **Host checks remain mandatory before any launch or write:** negative/invalid counts,
  shapes, `ChannelLayout`, `PTRDIFF_MAX` byte-size bounds,
  `setup.num_simplices == connectivity.num_simplices`, device/dtype checks, Python
  `requires_grad` rejection, and `check_disjoint` (D4). Failed C++ checks throw
  `std::invalid_argument` (Python `ValueError`) without modifying `out`. Python retains
  `TypeError` for incompatible array types, mixed CPU/CUDA inputs and attached tensors.
- **Device-memory index validity is a documented caller precondition on CUDA ops 7–11:**
  no device validation pre-pass and no `cudaStreamSynchronize` are executed for
  `simplices ∈ [0, N)`, `simplex_id ∈ [-1, S)`, or `setup.status[owner] == ok` (Op 10).
  All five CUDA ops enqueue work asynchronously on `stream` and remain
  CUDA-graph-capturable.
  - *Why:* at target GPU step times, `~0.15–0.27 ms` plus a stream sync per op is
    non-trivial overhead to pay on every call for an invalid-caller guard.
  - *Scope:* amends ADR 0012 for CUDA ops 7–11 only. CPU ops 7–11 keep ADR 0015's
    full index validation; CUDA `setup_simplices` and `barycentrics` keep ADR 0012's
    existing validation unless revisited in Phase 5.

### D4 — Enforce disjoint `out=` on host (Option A)
- Add an $O(1)$ host half-open byte-range overlap check (`check_disjoint`) in C++ for
  ops 7–11 on **both CPU and CUDA**, throwing `std::invalid_argument` when a non-empty
  `out` overlaps any non-empty input array.
  - *Why:* CUDA scatter ops (`float64` Ops 8, 10, 11) call `cudaMemsetAsync(out, 0)`
    before reading inputs, so an aliased `out` would silently zero an input buffer.
    Checking byte ranges needs no GPU sync and includes all seven setup fields in
    ops 10–11. Zero-length ranges and adjacent buffers are allowed.

### D5 — Layered CUDA accuracy and test guards (Option A)
- **Exact `0 ulp` invariants:** unowned samples (`owner == -1`), empty inputs/outputs,
  unused vertices, skipped simplices (Op 11) → `+0.0`; entirely zero upstream vector
  masks `NaN`/`Inf` → `+0.0` (while mixed zero/nonzero propagates `NaN`); failed
  host-validated calls leave poisoned `out=` untouched.
- **Deterministic per-sample ops (Ops 7 & 9):** `0` run-to-run spread across repeated
  launches; `float64` checked against CPU/NumPy reference within Higham / `FORMULA_ATOL`;
  `float32` checked against widened reference within native `float32` Higham / ulp
  bounds. Include explicit cancellation and subnormal tests alongside exact ownership
  and reconstruction checks.
- **Atomic `double`-accumulated scatters (Ops 8, 10, 11):** elementwise Higham magnitude
  bound against widened `float64` reference, upfront `isfinite`, per-row $L_1$ sparsity
  ratio ($\ge 1 - 10^{-5}$ above noise floor to catch dropped atomics), `rel_l2`, cosine,
  signed bias, and 20-launch concurrency spread checks.

## Phase 3B decisions (2026-12-17)

Owner answers given before implementing CUDA ops 8–9. They refine D5 and leave D1–D4
unchanged.

- **Op 8 aggregate guards are derived, with no new constants.** Let `e[v, c]` be the
  largest deviation the elementwise rule of [ADR 0015](0015-cpu-interpolation.md) allows:
  radius $2\gamma_{k+1} A$ in double for fan-in $k$ and absolute sum $A$, followed by
  the cast to the output dtype.
  - The L1 noise floor of vertex row $v$ is $\sum_c e[v, c] / 10^{-5}$. Rows above it
    must meet the ratio $1 - 10^{-5}$. Below it, the permitted rounding alone could
    break the ratio. Each fixture used for this guard must have rows above the floor.
  - Relative L2 is at most $\|e\|_2 / \|\mathrm{ref}\|_2$. Cosine and signed bias use the
    limits implied by the same `e`. The 20-launch spread stays within each element's
    acceptance interval.
  - Record the measured values in `docs/knowledge/` so Phase 3D can set tighter limits
    from data.
- **Phase 3B times the shipped kernels only.** Extend the committed interpolation
  benchmark with the public ops 8–9 and report the issued atomic-update count.
  Candidate comparisons (D6–D8) remain in Phase 3D.
- **Launch limit.** Op 8 queues a memset before its kernels. Test both launch sizes
  ($MC$ scatter threads and $NC$ cast threads) on the host first and throw the existing
  `std::runtime_error` of `for_each`, leaving the output untouched. The limit is about
  $2.7 \times 10^{11}$ items per launch.
- **Initial op 8 mapping.** The thread index follows `grad_field` memory order in both
  layouts, as in R6 §2.3. Other mappings belong to D8.

## Deferred tuning (Phase 3D / Phase 5)
- R6 decisions **D6–D8** (small-`M`/large-`C` warp-cooperative Op 9, thresholded warp
  coalescing in Op 10, `ChannelLayout::first` tiling in Op 8, and `SubWarpCoop16`
  coalesced writes for `float32` Op 7 — note that under D1 = C, `float32` Op 7 is no
  longer FP64-compute-bound so `SubWarpCoop16` measured `11.0 ms` vs `18.6 ms` for
  `SampleThread` on `C = 44` `ChannelLayout::last`) remain internal kernel choices to
  profile and tune in Phase 3D / Phase 5 without API or ADR changes.
- **Status 2026-12-17.** D8 and the dense-raster part of D6 were tuned ahead of
  Phase 3D, with no change to this contract. See the
  [kernel tuning](../knowledge/rasteriser-cuda.md#kernel-tuning-of-ops-79). Op 8 now
  runs sample-major in both layouts. D7 and the small-`M` part of D6 remain.
