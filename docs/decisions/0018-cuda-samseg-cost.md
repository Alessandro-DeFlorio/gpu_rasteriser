# 0018 — CUDA SAMSEG cost contract (Phase 5)

Status: accepted (2026-12-21), implemented (2026-12-23, Phase 5B). Decisions 7–12 were added at the
Phase 5A gate and 13–17 at the Phase 5A.1 gate, both on 2026-12-21; decision 17 was amended on
2026-12-23 after the 0.5 mm cluster timings.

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
11. **The fast row solver** ([`fast_row_span.hpp`](../../csrc/src/fast_row_span.hpp))
    may enter the library as a private header for the new kernel, with an exhaustive comparison
    against `row_span` in the tests. Moving `rasterize` and `locate` to it is a separate item.
12. **The returned cost may vary between launches** in its last digits (1.7e−8 of 3.8e6 in
    float32), because lanes add their sums in varying order. Moments are atomic sums and follow
    ADR 0017: do not promise that they repeat bit for bit.

## Decided at the Phase 5A.1 gate (2026-12-21)

An external review of 5A found that its fused traversal fell behind the raster route from nine
classes on the laptop, and that channels first had never been timed.
[Phase 5A.1](../knowledge/samseg-data-term-benchmark.md#layouts-class-counts-and-float64-phase-5a1-measured-2026-12-21)
measured both. The owner accepted its
[recommendations](../knowledge/samseg-data-term-benchmark.md#recommendations-for-adr-0018).

13. **Strategy.** One fused traversal in both layouts, with the row spans in 16 bits (F3s in the
    notes). It stores no raster. 128 threads per block, 64 simplices per batch and 16 rows per lane
    and round are internal compile-time constants. On the real snapshot a complete evaluation takes
    7.4 ms against 13.5 for the prototype.
14. **Classes in float32.** A lane holds the alphas of the first eight classes in registers and
    reads the others from memory. One kernel for every class count. Both local shared-GMM files
    merge to eight classes.
15. **Classes in float64.** A lane holds no alphas. On the snapshot 11.4 ms against 13.3 with
    eight. With channels first on the V100 this is 12 % slower than holding eight.
16. **A finite floor that overflows `T`** (1e39 with float32) raises `std::invalid_argument` in the
    CUDA operation, like the floor of decision 10. The CPU operation keeps accepting it.
17. **Channels first with many classes is slow, and documented.** At 44 classes it takes 1.5 to 4.7
    times as long as the raster route at 1 mm, and up to 5.3 times at 0.5 mm on a V100 (2 to 8 times
    as long as channels last; amended 2026-12-23). Because likelihoods are constant across mesh
    optimisation, callers holding `(C, X, Y, Z)` likelihoods can transpose once to channels last
    before the loop. A raster route for that case can still be added later without a change of the
    interface.
