# 0016 — Fused CPU costs for position optimisation

Status: accepted (2026-12-21), implemented on CPU (2026-12-16). [ADR 0018](0018-cuda-samseg-cost.md)
extends the interface to CUDA.
This brings the gradient-only part of [op 12](0009-op-inventory-and-rasterize-api.md)
forward for SAMSEG. The [measurements](../knowledge/samseg-data-term-benchmark.md#native-cpu-operation)
cover the complete evaluation including setup, validation and the position gradient.

## What changes for a caller

**No existing signature or buffer format changes.** A moving mesh with fixed vertex
values and one local objective can take the short path below. Both paths use the
same snapped setup and the same final operation.

| Step | Generic CPU | Fused CPU |
|---|---|---|
| Geometry | `setup_simplices` | `setup_simplices` |
| Cost and moments | `rasterize`, `interpolate`, field loss, `interpolate_vjp_bary`, `simplex_moments` | `accumulate_samseg` or C++ `accumulate<Cost>` |
| Position gradient | `vertex_grad` | `vertex_grad` |

Use the generic route for a reusable raster, voxel outputs, vertex-value gradients,
objectives coupling neighbouring samples, or costs written in Python. Each fused call
traverses the mesh again. A caller can still add the prior, apply the affine pullback
and impose constraints in the same place. Keep ops 7–11 in the CUDA and Torch plans.
The CPU timings alone do not decide whether CUDA should fuse rasterisation.

## Cost interface

- [C++](../../csrc/include/tetvox/accumulate.hpp) accepts
  `cpu::accumulate(setup, shape, connectivity, cost, mask, moments)`. The const,
  thread-safe `noexcept` functor takes a flat C-order voxel index, simplex index,
  D + 1 vertex indices and `Barycentrics<T, D>`. It returns `VoxelCost<D>` with
  a double value and D reduced derivatives with respect to the independent weights.
  Custom costs validate their own data. The [C++ consumer](../../examples/cpp/main.cpp)
  supplies a linear objective without recompiling tetvox.
- C++ `cpu::accumulate_samseg` and Python `tetvox.accumulate_samseg` implement
  the [vertex likelihood formula](../knowledge/samseg-math.md#swapping-costs).
  Python infers the full grid from the likelihoods and returns `(cost, moments)`.
  The mask is optional and boolean. Vertex values stay channels-last, likelihoods
  support either channel layout. The usual CPU dtype, detached input and `out=`
  rules apply. New Python costs continue to use the generic route.
- The caller explicitly supplies a finite nonnegative `evidence_floor`. Add it once
  to the mixture before taking the log and forming its derivative. Zero gives the
  unfloored objective. No clamp, automatic epsilon or change to the NumPy reference.
- As for the generic chain, meaningful equivalence requires at most one claim per voxel.
  Call `count_claims` if overlap is possible. Masked and unowned voxels have no effect.
  A skipped simplex, a nonpositive or nonfinite active mixture, or a nonfinite total
  returns positive infinity and clears **all** moments. Reject the trial. The caller
  can inspect `count_skipped(setup)`. Malformed inputs raise before output writes.

## Why it is fast

The [implementation](../../csrc/src/accumulate_cpu.cpp) schedules whole simplices
through the library's OpenMP loop. Dispatch happens once per simplex, so a custom
cost can inline in the voxel loop even when the consumer has no OpenMP flags.
The same row traversal as `rasterize` checks the mask before evaluating weights.
Each worker writes a complete (D + 1, D) moment block once, with no moment atomics.
Only `vertex_grad` scatters to shared vertices.

Reconstruct π₀ in the input dtype exactly as in [ADR 0015](0015-cpu-interpolation.md).
Use double for the cost, dot products, derivatives and local moments. Round moments
once on output. The generic float32 chain rounds several intermediate fields too,
so agreement is numerical. Cost sums can vary with thread scheduling. Curvature
and gradients of the vertex values are outside this first fused interface.
