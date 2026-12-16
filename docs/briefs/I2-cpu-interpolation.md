# Phase 2 handoff — Native CPU interpolation and gradients

**Status (2026-12-16).** Phases 2A, [2B](I2B-cpu-interpolation-backward.md) and
[2C](I2C-cpu-geometry-backward.md) are complete and reviewed on
`differentiable-interpolation`. All five CPU operations are available in C++ and
Python. [Phase 2D](I2D-cpu-integration.md) is complete. It covers the runnable
examples, installed C++ consumer and [CPU optimisation pilot](../knowledge/snapping-and-interpolation-error.md#phase-2d-integration-and-cpu-optimisation-pilot).
[ADR 0015](../decisions/0015-cpu-interpolation.md) records the agreed CPU contract for
all five ops, including the provisional zero-gradient shortcut. The
[roadmap](../ROADMAP.md#next) gives the current order, superseding phase numbers in
the earlier handoffs.

The independent [NumPy reference](../../tests/interpolation_reference.py) comes from
the pilot in `94c4916`. Keep CUDA kernels, autograd, fused costs, curvature,
the deformation prior and the 1D setup overflow fix separate.

**Why this order.** The CPU pilot exercised both optimisation paths with explicit gradients.
Phase 3 will port ops 7–11 to CUDA and measure full steps against this baseline.
Phase 4 will use those results to design optional Torch autograd for CPU and CUDA,
including non-leaf vertex positions from a Python parametrisation.
Phase 5 checks performance hypotheses from [R5](../research/briefs/R5-interpolation-efficiency.md).
Phase 6 covers specialised and fused cost evaluation. Keep Phase 2 independent of Torch
autograd and of any particular objective.

**Before coding.** Read [CLAUDE.md](../../CLAUDE.md), the [architecture](../architecture.md)
and the [MVP goals](../interpolation-mvp.md). Resolve any outstanding public or numerical
choices with the owner and record the answers. See the [build notes](../knowledge/build.md)
for editable installation and CPU-only builds.

## Code map

| Start from | Reuse |
|---|---|
| [Forward and backward reference](../../tests/interpolation_reference.py) | Full weights, scatter rules, moments and independent position/value derivatives |
| [Costs](../../examples/python/_costs.py) and [tests](../../tests/test_interpolation.py) | Shared field interface, continuous solve, lattice-step checks and SAMSEG comparison |
| [Public types](../../csrc/include/tetvox/types.hpp) and [CPU backend](../../csrc/src/cpu.cpp) | Dimension and scalar constraints, setup views, validation before writes, OpenMP and explicit instantiation |
| [Bindings](../../csrc/bindings/module.cpp) and [Python wrappers](../../src/tetvox/raster.py) | Dimension dispatch, array checks, allocation, stream conventions and gradient guards |

The pilot helper takes `values` first. The public op 7 takes owners first.
Update call sites explicitly. A 2D image slice of a tetrahedral atlas still has D = 3.

## Goal

Rasterise once, interpolate once, and pass the same field to either pilot cost. Feed its
field gradient to the native ops to recover gradients of vertex values, positions or both.
Neither cost needs to know which backend computed the field. Keep the two cost objects
unchanged and outside the library.

## CPU interface

Use the names and decomposition in [ADR 0009](../decisions/0009-op-inventory-and-rasterize-api.md)
and the dimension-generic shapes in [ADR 0010](../decisions/0010-dimension-generic-rasteriser.md).
With `ids` denoting `simplex_id`, `G` the sample shape, `S` the simplex count, `N` the
vertex count and `C` the channel count, the Python calls agreed in ADR 0015 are

| Call in `tetvox` | Output |
|---|---|
| `interpolate(ids, bary, simplices, values)` | field `(*G, C)` |
| `interpolate_vjp_values(ids, bary, simplices, grad_field, *, num_vertices=N)` | `(N, C)` |
| `interpolate_vjp_bary(ids, simplices, values, grad_field)` | `(*G, D)` |
| `simplex_moments(setup, ids, bary, grad_bary)` | `(S, D+1, D)` |
| `vertex_grad(setup, simplices, moments, *, num_vertices=N)` | `(N, D)` |

All five accept `out=None` and `stream=None`. Use the existing allocation and no-copy rules
for NumPy, detached CPU torch tensors and other CPU DLPack arrays. CPU ignores the stream.
Reject CUDA arrays for each op until its Phase 3 implementation ships. Preserve the rejection of
tensors requiring grad in plain ops.

### Decisions and rationale

- **Vertex count.** Require `num_vertices` on ops 8 and 11 even with `out=`. Inferring it from
  the largest index loses trailing unused vertices and fails on empty connectivity. Passing
  the values or positions just for their shape would add an unused input.
- **Samples.** Derive D from connectivity or setup. Accept contiguous sample shapes of rank
  1 through D, including a 2D slice or a vector of samples from a 3D raster. These operations
  need no voxel coordinates. Requiring a full D-dimensional grid would force the atlas examples
  to reshape slices. Make noncontiguous slices contiguous explicitly at the example call site.
- **Channels.** On ops 7–9 use keyword `channel_axis=-1` for `(*G, C)` or `0` for `(C, *G)`,
  both C-contiguous. Explicit layout avoids ambiguity when extents equal C. Barycentrics
  and their gradients stay `(*G, D)`. Keep `(N, C)` as the vertex baseline in ADR 0010.
  Isolate vertex indexing so R5 can compare `(C, N)` without changing the maths. Decide
  separately whether to expose that second vertex layout. Include gradient writes in the
  comparison. A field layout choice does not determine the vertex layout.
- **Precision.** Keep all public real arrays, including moments, in the call's dtype per
  ADR 0008. Reconstruct π₀ as one minus the sum of the stored weights in that dtype, in
  increasing local index order. Do not clamp or renormalise. Use double for CPU dot products,
  moment sums, normal scaling and vertex reductions, rounding once per op output. This costs
  scratch space for float32 reductions but gives a strong baseline for CUDA comparisons.
  Compare sums within tolerances because parallel update order can vary.
- **Masks.** For the dense baseline keep masks in the cost. The caller intersects the image mask with `ids >= 0`.
  The cost zeros inactive field gradients. The native ops ignore unowned samples before any
  gather, and skip identically zero upstream contributions. This still interpolates every
  owned sample. Compare masked IDs and caller-side compaction in [R5 §A](../research/briefs/R5-interpolation-efficiency.md#a-mask-placement)
  before deciding whether a separate mask argument would help.

## Implementation sequence

1. **2A. Forward interpolation (complete).** The [CPU implementation](../../csrc/src/interpolation_cpu.cpp)
   and [shared procedures](../../csrc/include/tetvox/interpolation.hpp) support both layouts
   for float and double in 1D–3D. See the [tests](../../tests/test_interpolation_cpu.py)
   and [atlas measurements](../knowledge/snapping-and-interpolation-error.md#native-cpu-forward-interpolation-phase-2a).
2. **2B. Interpolation backward (complete).** Op 8 scatters `π_i grad_field` to vertices.
   Op 9 computes `(F_m − F_0) · grad_field` for m = 1…D without reading weights. The calls
   are independent so frozen values cost no scatter. See the [review](../knowledge/build.md#phase-2b-review).
3. **2C. Geometry backward (complete).** Op 10 sums `π_i grad_bary` by owner and local vertex using the
   supplied raster. Op 11 applies `−A⁻ᵀ` once per simplex using rows
   `normals[1:] * bary_scale`, then scatters to global vertices. Skip invalid records before
   reading their geometry. Never snap or determine ownership again. See the
   [gradient derivation](../knowledge/samseg-math.md#differentiable-interpolation) and
   [independent review](../knowledge/build.md#phase-2c-review).
4. **2D. Integration (complete).** The [installed C++ consumer](../../examples/cpp/main.cpp)
   checks all five operations in both builds. The [Python examples](../../examples/python/README.md)
   use the native CPU path and the NumPy helpers live with the tests.

Use OpenMP over samples for ops 7–10 and simplices for op 11. For the first parallel scatter
implementation use relaxed atomic additions to zeroed double accumulators, writing directly
to double outputs or using one output-sized double buffer for float32. Avoid per-thread
copies of the whole mesh. Record one-thread and multithread timing and temporary memory on
the synthetic example and, when available, the adult atlas. Leave CUDA reduction choices open.

Validate before writing. The binding checks ranks, shapes, dtype, device and layout. C++
checks counts, size products, channel layout, connectivity indices and owner IDs in
`[-1, S)` where consumed. Op 10 rejects owners naming skipped records. Sample coordinates
are unavailable for a box check. The caller must supply matching setup, connectivity and
raster from one forward pass and disjoint output storage. Write every output element,
including zeros for unowned samples, unused vertices and empty or skipped simplex rows.

## Acceptance

- Compare all five native outputs independently with NumPy in both dtypes and every D.
  Include both layouts, a single channel, zero channels, empty grids and meshes, repeated
  owners, shared faces, skipped records, unused vertices and slices of 3D rasters.
- Run both costs unchanged through the native chain. Reuse the pilot's float64 continuous
  finite differences, lattice-step checks with stable owners, direct SAMSEG formula and
  optional 8,192-sample adult atlas comparison. Include cancellation and many contributions
  to one vertex when calibrating named float32 and float64 tolerances against the reference.
- Test prefilled `out=` reuse, rejected inputs leaving buffers untouched, CPU torch allocation
  and rejection of unsupported devices and autograd inputs. Compare serial and parallel
  results. Run the installed C++ consumer in both builds and `scripts/check.sh`.

Regenerate the binding stub with
`python -m nanobind.stubgen -m tetvox._core -o src/tetvox/_core.pyi` in the CUDA-enabled
development build. At handoff, report the tested configurations, numerical errors, timing
method and any open decisions. Update the roadmap and link the measurements for Phase 3.
