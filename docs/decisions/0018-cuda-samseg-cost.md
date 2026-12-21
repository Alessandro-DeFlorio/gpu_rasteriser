# 0018 — CUDA SAMSEG cost contract (Phase 5)

Status: accepted (2026-12-21). The execution strategy stays open until the owner has seen
the [Phase 5A measurements](../briefs/I5-cuda-samseg-cost.md#phase-5a--candidates-and-profiling).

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

## Open until the Phase 5A gate

The owner decides these from the measurements and the implementer's recommendation.

| Question | Current recommendation |
|---|---|
| Strategy and its compile-time constants | The fastest complete evaluation on the real snapshot that does not lose at 44 classes. The simpler one when they tie |
| Are the mixture, its logarithm and the division also in `T`? A positive floor below the smallest float32 would then act as zero | Yes, unless the low-evidence measurements show a loss |
| Are connectivity indices checked on the device? | No. Documented precondition as for ops 7–11, since `setup_simplices` has already checked them |
| Float32 test bounds against the widened CPU result | Derived elementwise intervals as in ADR 0017 (D5) |
