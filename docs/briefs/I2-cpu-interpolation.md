# Phase 2 handoff — Native CPU interpolation and gradients

Draft for review on `differentiable-interpolation`. The proposals below apply to the CPU
implementation of ops 7–11. The [NumPy pilot](../../examples/python/differentiable_interpolation.py)
in `94c4916` supplies the reference. Keep CUDA kernels, autograd, fused costs, curvature,
the deformation prior and the 1D setup overflow fix separate.

## Start here in a fresh chat

> Continue Phase 2 on `differentiable-interpolation`. Read this brief, the
> [MVP goals](../interpolation-mvp.md) and the [roadmap](../ROADMAP.md#in-progress).
> Review the proposed public signatures and numerical choices with the owner, then start
> with 2A, native CPU forward interpolation. Preserve the independent NumPy reference.
> Leave the separate 1D overflow issue deferred. No need to rerun the literature review.

**Starting state on 2026-12-15.** Native ops 1–6 work on CPU and CUDA. Ops 7–11 exist
only in the examples. The pilot passed 19 tests, including the optional adult atlas test.
The full suite at that commit passed 267 tests with two multi-GPU skips. Check the current
branch and local changes before starting. Use the existing branch.

**Why this order.** The product goal is differentiable interpolation in a user's own
optimisation loop. Phase 3 will exercise Torch autograd on CPU, including non-leaf vertex
positions from a Python parametrisation. Phase 4 ports the native operations to CUDA.
Phase 5 checks performance hypotheses from [R5](../research/briefs/R5-interpolation-efficiency.md).
Phase 6 covers specialised and fused cost evaluation. Keep Phase 2 independent of Torch
autograd and of any particular objective.

**Before coding.** Read the repository conventions in [CLAUDE.md](../../CLAUDE.md),
the [architecture](../architecture.md) and the decisions linked below. The operation
names and mathematical decomposition are settled. The keyword arguments, layout,
precision, validation details, parallel reduction strategy and test tolerances below are
proposals. Record agreed public decisions in an ADR. Keep benchmark hypotheses separate
from measured results.

**Baseline commands** from the repository root

```bash
git status --short --branch
source ~/miniconda3/etc/profile.d/conda.sh
conda activate tetvox-dev
python -m pytest -q tests/test_interpolation.py
python examples/python/differentiable_interpolation.py
```

See the [build notes](../knowledge/build.md) for editable installation and CPU-only builds.
Synthetic tests need no local data. The optional atlas check uses synthetic likelihoods.

## Code map

| Start from | Reuse |
|---|---|
| [Forward reference](../../examples/python/_common.py) and [backward reference](../../examples/python/_interpolation.py) | Full weights, scatter rules, moments and independent position/value derivatives |
| [Costs](../../examples/python/_costs.py) and [tests](../../tests/test_interpolation.py) | Shared field interface, continuous solve, lattice-step checks and SAMSEG comparison |
| [Public types](../../csrc/include/tetvox/types.hpp) and [CPU backend](../../csrc/src/cpu.cpp) | Dimension and scalar constraints, setup views, validation before writes, OpenMP and explicit instantiation |
| [Bindings](../../csrc/bindings/module.cpp) and [Python wrappers](../../src/tetvox/raster.py) | Dimension dispatch, array checks, allocation, stream conventions and gradient guards |

The pilot helper takes `values` first. The proposed public op 7 takes owners first.
Update call sites explicitly. A 2D image slice of a tetrahedral atlas still has D = 3.

## Goal

Rasterise once, interpolate once, and pass the same field to either pilot cost. Feed its
field gradient to the native ops to recover gradients of vertex values, positions or both.
Neither cost needs to know which backend computed the field. Keep the two cost objects
unchanged and outside the library.

## Proposed interface

Use the names and decomposition in [ADR 0009](../decisions/0009-op-inventory-and-rasterize-api.md)
and the dimension-generic shapes in [ADR 0010](../decisions/0010-dimension-generic-rasteriser.md).
With `ids` denoting `simplex_id`, `G` the sample shape, `S` the simplex count, `N` the
vertex count and `C` the channel count, the Python calls would be

| Call in `tetvox` | Output |
|---|---|
| `interpolate(ids, bary, simplices, values)` | field `(*G, C)` |
| `interpolate_vjp_values(ids, bary, simplices, grad_field, *, num_vertices=N)` | `(N, C)` |
| `interpolate_vjp_bary(ids, simplices, values, grad_field)` | `(*G, D)` |
| `simplex_moments(setup, ids, bary, grad_bary)` | `(S, D+1, D)` |
| `vertex_grad(setup, simplices, moments, *, num_vertices=N)` | `(N, D)` |

All five accept `out=None` and `stream=None`. Use the existing allocation and no-copy rules
for NumPy, detached CPU torch tensors and other CPU DLPack arrays. CPU ignores the stream.
Reject CUDA arrays for these five ops until Phase 4. Preserve the existing rejection of
tensors requiring grad in plain ops.

### Decisions proposed for review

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

1. **2A. Forward interpolation.** Add a public `tetvox/interpolation.hpp` for small
   `TETVOX_HD` procedures. Declare `tetvox::cpu` operations alongside the raster ops and
   implement them in a separate CPU translation unit. Use `<Real T, std::size_t D>` for
   float and double in 1D–3D. Pass flat sample counts, caller-owned pointers, connectivity
   with N and S, and explicit channel layout with C. Use 64-bit counts and offsets. Bind
   op 7 and compare with the NumPy forward pass before adding gradients.
2. **2B. Interpolation backward.** Implement op 8 by scattering `π_i grad_field` to vertices.
   Implement op 9 independently using `(F_m − F_0) · grad_field` for m = 1…D. It reads no
   weights. Keep the two operations independently callable so frozen values cost no scatter.
3. **2C. Geometry backward.** Op 10 sums `π_i grad_bary` by owner and local vertex using the
   supplied raster. Op 11 applies `−A⁻ᵀ` once per simplex using rows
   `normals[1:] * bary_scale`, then scatters to global vertices. Skip invalid records before
   reading their geometry. Never snap or determine ownership again. See the
   [gradient derivation](../knowledge/samseg-math.md#differentiable-interpolation).
4. **2D. Integration.** Export each operation through nanobind, typed top-level wrappers and
   regenerated stubs in the same increment as its C++ entry point. Extend the installed C++
   consumer and switch the runnable examples to the native chain. Retain the NumPy helpers
   as independent test references. Update the architecture, usage notes and roadmap.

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
