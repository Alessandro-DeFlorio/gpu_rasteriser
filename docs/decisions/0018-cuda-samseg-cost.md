# 0018 — CUDA SAMSEG cost contract (Phase 5)

Status: accepted (2026-12-21), with decisions 7–12 added at the Phase 5A gate the same day. The
execution strategy stays open [until the Phase 5A.1 gate](#open-until-the-phase-5a1-gate).

Extends the fused CPU operation of [ADR 0016](0016-cpu-accumulation.md) (accepted the same
day) to CUDA. The owner's bar is that one evaluation of the SAMSEG data term, cost and
position gradient, is at least as fast as in the [prototype
rasterisers](../knowledge/samseg-data-term-benchmark.md).

## Decisions

1. **Same interface as the CPU.** CUDA `accumulate_samseg` takes the arguments of the CPU
   operation plus the trailing `cudaStream_t`, and Python dispatches on the arrays' device.
   The caller supplies a setup and a grid and gets the cost and the moments for
   `vertex_grad`. Whether the operation rasterises into temporaries or evaluates the cost
   inside the traversal is internal, so it can change later without an API change. Callers
   who want to reuse a raster keep the generic ops 7–11.
2. **Precision.** Per-voxel arithmetic in the input dtype `T` and moment and cost reductions
   in `double`, as for ops 7 and 10 in [ADR 0017](0017-cuda-interpolation.md) (D1). On the
   real seven-class snapshot in float32 this took 8.7 ms per evaluation against 12.1 ms with
   all-double arithmetic, with the [same measured
   accuracy](../knowledge/samseg-data-term-benchmark.md#against-an-independent-float64-referee).
3. **Evidence floor.** A required argument with no default, finite and nonnegative, added
   once to each active mixture. Same meaning as on the CPU.
4. **Rejected trials.** A skipped simplex, a nonpositive or nonfinite active mixture, or a
   nonfinite total returns `+inf` and clears all moments. The cost is a host `double`, so
   the call waits for the stream and cannot be captured in a CUDA graph.
5. **Overlap.** At most one claim per voxel remains the caller's responsibility
   ([ADR 0014](0014-cuda-ownership.md)). The operation does not run `count_claims`, which
   took about 11 ms on the adult template, longer than the whole evaluation. Document the
   precondition in the header and the Python docstring.
6. **Scope.** The built-in SAMSEG cost only. A CUDA version of the custom cost template
   `accumulate<Cost>`, curvature and gradients of the vertex values are later work.

## Following from earlier ADRs

- Host checks before any write: the CPU operation's checks on counts, sizes, layout and
  floor, the launch-size checks and the overlap check between `moments` and every input,
  including the mask and the seven setup arrays (ADR 0017, D3 and D4).
- One device, the caller's stream and stream-ordered temporaries from the default pool,
  whose settings tetvox does not change ([ADR 0012](0012-cuda-backend-contract.md),
  [ADR 0013](0013-k3-launcher.md)).
- π₀ is reconstructed in `T` as in [ADR 0015](0015-cpu-interpolation.md).

## Decided at the Phase 5A gate (2026-12-21)

The owner accepted these from the
[5A measurements](../knowledge/samseg-data-term-benchmark.md#cuda-candidates-for-accumulate_samseg-phase-5a-measured-2026-12-21).

7. **Mixture, logarithm and division in `T`.** With a floor that float32 represents, the
   gradient differs from the CPU by 5.9e−8 relative L2. A double mixture gives 1.8e−8 and costs
   about 3 ms more per evaluation on the laptop.
8. **Connectivity indices are not checked on the device.** Documented precondition, as for ops
   7–11.
9. **Float32 test bounds** are derived elementwise intervals, as in ADR 0017 (D5).
10. **A positive floor that converts to zero in `T`** (1e−300 with float32) raises
    `std::invalid_argument` in the CUDA operation. The CPU operation computes in double and keeps
    accepting it, so this is a documented difference between the backends.
11. **The fast row solver** ([`fast_row_span.hpp`](../../benchmarks/samseg_data_term/fast_row_span.hpp))
    may enter the library as a private header for the new kernel, with an exhaustive comparison
    against `row_span` in the tests. Moving `rasterize` and `locate` to it is a separate item.
12. **The returned cost may vary between launches** in its last digits (1.7e−8 of 3.8e6 in
    float32), because lanes add their sums in varying order. Moments are atomic sums and follow
    ADR 0017: do not promise that they repeat bit for bit.

## Open until the Phase 5A.1 gate

An external review of 5A found that the fused traversal F3 falls behind the raster route from
nine classes on the laptop, not only at 44, and that channels first was never timed.
[Phase 5A.1](../briefs/I5-cuda-samseg-cost.md#phase-5a1--follow-up-before-the-strategy-decision)
measures both. Both local shared-GMM files merge to eight classes.

| Question | Current recommendation |
|---|---|
| Strategy | F3 alone, unless it loses clearly with channels first at seven or eight classes |
| Handling of more than eight classes | A kernel compiled without the alpha cache |
| Alphas held in registers in float64 | Fewer than eight classes if that frees registers without losing time |
| A finite floor that overflows `T` (1e39 with float32) becomes infinite and rejects every trial, where the CPU returns a finite cost | The same error as decision 10 |

Phase 5A.1 has measured them. Its
[results and recommendations](../knowledge/samseg-data-term-benchmark.md#recommendations-for-adr-0018)
wait for the owner. They add one question: channels first with many classes.
