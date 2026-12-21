# Phase 3D handoff — CUDA interpolation integration and profiling

Phase 3C on `differentiable-interpolation` passed [independent review](../knowledge/build.md#phase-3c-review).
All ten two-GPU tests passed on a pair of V100s.
Phase 3D verifies the full generic CUDA path and measures complete evaluations.
CUDA op 12 and the SAMSEG performance track follow in Phases 5/6. Torch autograd
remains in Phase 4.

## Starting point

- Read [ADR 0017](../decisions/0017-cuda-interpolation.md), including the 2026-12-21
  decisions, [ADR 0015](../decisions/0015-cpu-interpolation.md) for CPU semantics,
  [ADR 0012](../decisions/0012-cuda-backend-contract.md) for streams and devices,
  and the [derivation](../knowledge/samseg-math.md#differentiable-interpolation).
- The CPU and CUDA interfaces now cover ops 7–11. The installed
  [C++ example](../../examples/cpp/main.cpp) checks CUDA geometry on a small
  affine field. The [CUDA tests](../../tests/test_interpolation_geometry_cuda.py)
  isolate each scatter on fixed inputs. The [benchmark](../../benchmarks/interpolation.cu)
  feeds CUDA outputs to downstream operations and reports per-op errors on identical
  inputs. Errors across the whole chain still need measuring.
- Read the [Phase 3C checks](../knowledge/build.md#phase-3c-checks), [geometry results](../knowledge/rasteriser-cuda.md#geometry-gradients)
  and [ops 7–9 tuning](../knowledge/rasteriser-cuda.md#kernel-tuning-of-ops-79).
  At 44 channels on the adult atlas, channels last, float32 CUDA ops 10 and 11
  took 5.115 and 0.481 ms. The two float32 temporaries use 31.04 and 1.25 MiB.
  The corresponding float64 timings were 5.301 and 0.412 ms. These are isolated
  event medians on one laptop GPU.

## Integrate and verify

1. Repeat the [CPU disk and adult pilots](../knowledge/snapping-and-interpolation-error.md#phase-2d-integration-and-cpu-optimisation-pilot)
   with detached GPU arrays and explicit gradients. Use the same raster for
   fixed geometry. For moving vertices include setup, skip validation, rasterisation,
   the field, cost and ops 9–11. Use op 8 only where value gradients are needed.
   Preserve caller-defined masks and the selected owner's slope at shared faces.
2. Check both dtypes and field layouts, D = 1–3, subsets, unowned layers and exact
   inactive zeros. Compare individual stages with identical inputs and the complete
   result against CPU and the independent [NumPy reference](../../tests/interpolation_reference.py).
   Keep continuous finite differences at snapped positions separate from lattice steps
   with fixed ownership. Include both pilot costs and report conditioning near zero
   evidence. Obtain owner decisions before introducing new numerical policies.
3. Preserve the asynchronous index preconditions. Never exercise invalid device
   indices. Validate trial geometry before CUDA ownership rasterisation and respect the
   [ownership contract](../decisions/0014-cuda-ownership.md). With explicit streams,
   the caller orders and keeps inputs and supplied outputs alive. Setup and skip
   validation wait for device results. Test graph replay on prepared interpolation
   inputs separately from those waits.
4. Retain the 20-launch intervals, masking tests and derived guards. Use the measured
   [op 8](../knowledge/rasteriser-cuda.md#gradient-accuracy-checks) and
   [ops 10–11](../knowledge/rasteriser-cuda.md#geometry-accuracy-checks) values to
   evaluate tighter float64 aggregate limits with the owner. Include cancellation
   and high fan-in. Stop and report any DFMA excess over the op 11 elementwise
   interval with the fixture, element, endpoints and measured excess.

## Measure and report

- Capture per-op CUDA event medians and p95, full-step wall time with validation and
  final waits, allocated and peak memory, update counts, numerical errors and
  concurrency spread for fixed and moving meshes. Report host and device costs
  separately. Keep the default pool behaviour visible and record output reuse.
- Rebuild relevant [R6](../research/R6-external-differentiable-mesh-libs.md) controls
  before drawing timing conclusions. D8 and dense float32 op 9 were already tuned.
  Remaining candidates include D7 on coarse meshes and unordered gathers, small-M
  large-C op 9 (D6), and a whole-simplex zero test for sparse op 11. Compare against
  the shipped mapping on the same inputs. Keep the accepted op 9 reduction and
  sample-count rules unless the owner approves a change.
- Repeat the project gates and relevant sanitizer checks, report hardware skips
  and update the knowledge files, architecture and roadmap. For cross-architecture
  or multi-GPU checks beyond the local laptop GPU, see the
  [Triton cluster notes](../knowledge/build.md#cluster-checks-triton) (A100 and below
  only; short surgical runs). Hand off the CUDA SAMSEG evaluation to Phases 5/6.

## Follow-ups from the review

- Use the [V100 and A100 measurements](../knowledge/rasteriser-cuda.md#phase-3c-cluster-measurements)
  to investigate float32 scatter p95. Compare the default pool with a benchmark-only
  change to `cudaMemPoolAttrReleaseThreshold` at the same synchronisation points.
  The cause of the timing spikes is open.
- If float64 matters on those GPUs, measure both layouts for ops 7 and 9. If op 10
  is significant, check generated code for repeated `grad_bary` loads across corners
  in `ScatterMoments<double, D>` before considering a local copy.
- The independent C++ probe covered both overlap directions. The permanent Python
  test covers inputs starting at or before the output and adjacent storage. Consider
  adding the case where the output starts before an overlapping input.
