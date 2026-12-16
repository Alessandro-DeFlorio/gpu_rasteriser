# Brief R6 — CUDA interpolation and gradient reductions for Phase 3

**Revised 2026-12-16.** Use modern rasterisers and FEM libraries to guide the CUDA
implementation of ops 7–11. The [roadmap](../../ROADMAP.md#next) puts optional Torch
autograd over CPU and CUDA in Phase 4. This investigation precedes kernel implementation.

Output: `docs/research/R6-external-differentiable-mesh-libs.md` (follow `docs/research/_template.md`).

## Context

[R4](../R4-nvdiffrast-lessons.md) studied `NVlabs/nvdiffrast` (`253ac4f`) in depth. While
`nvdiffrast` contributed valuable CUDA kernel ideas (persistent work counters, warp-coalesced
atomics, zero-gradient early exit), its surrounding C++/Python engineering dates from 2020–2022,
carries a non-commercial licence (copy no code), links directly against `libtorch`, has no public
C++ API or repository test suite, crashes on empty tensors, and recomputes unsnapped geometry per
pixel in backward.

The Phase 2C scout (2026-12-16) identified four repositories for further investigation.

- **`nerfstudio-project/gsplat`** (`512d366`, UC Berkeley & NVIDIA Corp, Apache-2.0)
- **`NVIDIA/warp`** (`705d5b4`, NVIDIA Corp, Apache-2.0)
- **`NVIDIAGameWorks/kaolin`** (`669c1c3`, NVIDIA Corp, Apache-2.0)
- **`pytorch/pytorch` ATen** (`d3c95b8`, `aten/src/ATen/native/GridSampler.cpp`, BSD-3-Clause)

## Preliminary verified discoveries (2026-12-16 scout)

1. **Shared per-(primitive, sample) math headers vs kernel scheduling (`gsplat`).**
   `gsplat/cuda/csrc/RasterizeToPixels3DGSDevice.cuh` isolates pure per-(gaussian, pixel) forward
   and backward math in a shared header while keeping tile iteration, shared-memory batching, warp
   reductions, and atomic scatters inside the kernel TUs. **[V]** (`gsplat` `512d366`) This matches
   `tetvox`'s split between `csrc/include/tetvox/{raster,interpolation}.hpp` and backend TUs.
2. **Reference-element moments vs per-cell inverse Jacobian (`NVIDIA/warp` vs `nvdiffrast`/`kaolin`).**
   `warp/_src/fem/geometry/tetmesh.py` separates reference-tet coordinates from
   `cell_inverse_deformation_gradient` ($A^{-1}$). **[V]** (`warp` `705d5b4`) By contrast,
   `kaolin/csrc/render/mesh/rasterization_cuda.cu` recomputes quotient-rule partials per pixel and
   issues 6 global `atomicAdd`s inside the inner feature-channel loop, and `nvdiffrast`
   (`rasterize.cu:172-211`) recomputes float edge functions per pixel with an asymmetric backward
   area epsilon `1e-6f` absent from forward. **[V]** (`kaolin` `669c1c3`, `nvdiffrast` `253ac4f`)
   This confirms `tetvox`'s `interpolate_vjp_bary → simplex_moments → vertex_grad` factorisation.
3. **Lazy optional PyTorch interop without core `libtorch` linkage (`NVIDIA/warp`).**
   `warp/_src/torch.py` defers `import torch` until a caller passes or requests a Torch object and
   shares memory zero-copy via pointers / DLPack, keeping the C++/CUDA core independent of
   PyTorch. **[V]** (`warp` `705d5b4`)
4. **Empty-tensor and widened-opmath conventions (`pytorch/pytorch` ATen).**
   `grid_sampler_3d_backward_cpu_impl` (`GridSampler.cpp:321-345`) validates inputs first, uses
   `at::opmath_type<scalar_t>` for accumulation, and when `grid.numel() == 0 || input.numel() == 0`
   zeroes `grad_grid` and returns early without entering the parallel kernel — unlike `nvdiffrast`
   (`torch_interpolate.cpp:43-46`), which rejects zero extents. **[V]** (`pytorch` `d3c95b8`)
5. **Gradient testing beyond scalar `allclose` (`gsplat`).**
   `gsplat/_helper.py` complements elementwise tolerance checks with:
   - `assert_grad_sparsity`: per-row L1 magnitude ratios (`min(a, e) / max(a, e) >= min_ratio`) to
     catch missing-gradient / dropped-atomic bugs that hide inside `atol` near zero;
   - `assert_grad_reference_close`: vector-level guards (`max_rel_l2`, `min_cosine`,
     `max_signed_bias`) alongside elementwise tolerances;
   - `assert_close_with_boundary_band`: separates smooth interior samples from discontinuity bands
     and checks directional symmetry of boundary flips;
   - explicit `isfinite` checks up front because `NaN > tol` evaluates to `False` and can slip past
     naive predicate masks. **[V]** (`gsplat` `512d366`)

## Questions for the full investigation

### 1. Which CUDA kernel should each operation start with?

Read the actual forward and backward kernels in gsplat, Warp (including FEM assembly),
Kaolin and PyTorch ATen. Include Dr.Jit, Mitsuba 3, NVIDIA documentation and CCCL/CUB
where relevant. For each approach, explain its assumptions about sample order, primitive
reuse, connectivity and channels. Compare them with tetvox's [CPU implementation](../../../csrc/src/interpolation_cpu.cpp),
[shared maths](../../../csrc/include/tetvox/interpolation.hpp) and [CUDA raster backend](../../../csrc/src/cuda.cu).

| Stage | Operation | Comparisons to make |
|---|---|---|
| 3A | 7. `interpolate` | Thread per sample or sample-channel pair, warp per sample, channel tiling and vectorised loads. Weigh repeated gathers against reuse and register pressure. |
| 3B | 8. `interpolate_vjp_values` | Direct atomics, warp grouping by simplex or destination vertex, block aggregation, segmented reduction and adjacency-based gather. Include preprocessing and storage when owners change. |
| 3B | 9. `interpolate_vjp_bary` | Serial and cooperative channel reductions for D dot products. Check cancellation and the cost of widening differences. |
| 3C | 10. `simplex_moments` | Estimate how often adjacent lanes can combine the D(D+1) components by owner using [atlas statistics](../../knowledge/atlas-format.md#k3-row-workload-and-scatter-statistics-measured-in-research-r4-2026-11-24). Recheck the assumptions for unordered and repeated samples. |
| 3C | 11. `vertex_grad` | Compare corner scatter with gather through a cached vertex-to-simplex CSR table. Account for inverse reuse, zero moments and fixed connectivity with moving vertices. |

Keep all five ops independently callable. Cover 1D–3D, float32 and float64, both field
layouts, vertex storage `(N,C)`, empty inputs, slices and arbitrary gathered samples.
Compare small and large channel counts including 0, 1, 2, 3, 8, 16, 41 and 44. Rank a
simple initial kernel and the most informative alternatives for each op.

### 2. How accurate and expensive are the reductions?

Start from [ADR 0010 D3](../../decisions/0010-dimension-generic-rasteriser.md) on combining
contributions per warp and simplex before measuring block reductions. Assess its proposed
two-level precision against direct FP32 and FP64 atomics, wider local sums, pairwise
and compensated sums. Explain where each strategy applies. Check consumer GPU FP64
throughput on the development hardware. Flag any departure from an accepted ADR.

Separate π₀ reconstruction in the input dtype, product and difference precision, accumulation,
intermediate rounding and final casts. Preserve the selected owner and snapped inverse.
Use the [CPU contract](../../decisions/0015-cpu-interpolation.md) and
[NumPy reference](../../../tests/interpolation_reference.py) to propose per-op accuracy checks.
Distinguish exact invariants from reduction bounds and run-to-run variation. Leave new
precision policies and tolerances for owner approval.

### 3. What must the CUDA execution path guarantee?

Trace validation and output writes through the C++ API, bindings and Python wrappers.
Review [ADR 0012](../../decisions/0012-cuda-backend-contract.md) and
[ADR 0014](../../decisions/0014-cuda-ownership.md). Identify required host waits, device
guards, zeroing, stream-ordered scratch lifetimes and opportunities to reuse existing code.
Check empty inputs, invalid connectivity and owners, skipped records, aliasing, output
reuse and CUDA graph capture constraints.

Keep C++ independent of libtorch. Limit Torch research to decisions that affect CUDA
now, including detached DLPack arrays, stream ordering, allocator lifetime, saved state,
selective gradients and the boundary between strided upstream gradients and contiguous
native inputs. Defer the choice of `autograd.Function` or `torch.library.custom_op`,
`torch.compile`, `gradcheck` integration, `vmap` and higher-order derivatives to Phase 4.

### 4. What evidence should Phase 3D collect?

- Inspect `gsplat/_helper.py`, `gsplat/tests/cpp/` and `warp/tests/interop/test_torch.py`.
  Identify which sparsity, relative L2, cosine, bias, finiteness and boundary checks catch
  errors missed by current CPU tests. Include high fan-in, cancellation, zero upstream
  vectors, nonfinite masking, failed calls preserving outputs, repeated launches, multiple
  devices and cross-stream reuse. Check full SAMSEG and squared-error gradients too.
- Use the [Phase 2D pilot](../../knowledge/snapping-and-interpolation-error.md#phase-2d-integration-and-cpu-optimisation-pilot)
  at `a6a04a4` and the [CUDA raster timings](../../knowledge/rasteriser-cuda.md#public-python-timings-2026-12-15)
  as separate baselines. On the 181 × 217 × 181 adult grid, 6,998,400 samples are owned
  and each dense 44-channel float32 field occupies 1.165 GiB. Explain the cost of the
  fixed-mesh value scatter and the moving-mesh field and cost separately.
- Derive per-op logical bytes, arithmetic, atomic updates and peak live storage. State
  assumptions about cache reuse and distinguish these estimates from measured DRAM traffic.
  Consider implications for sparse values, compaction and future fusion. Leave systematic
  optimisation comparisons to [R5](R5-interpolation-efficiency.md) and specialised costs to Phase 6.
- Propose synthetic and atlas checks for fixed and moving meshes using explicit gradients.
  Report CUDA event and host times, validation, synchronisation, warm-up, median, p95,
  peak memory and relevant profiler counters. Separate rasterisation, interpolation,
  cost, backward and update. Mark hypotheses and avoid projecting unmeasured speedups.

## Deliverable

Follow the [research template](../_template.md). Recheck the preliminary findings at pinned
commits. Cite primary sources with permanent links and `file:lines`. Mark claims verified
`[V]` or inferred `[I]`. Verify file-specific licences and attribution. Copy no external code.
Run any isolated probes in `tetvox-dev` under `scratch/` or `/tmp`. Remove only files created
for this investigation and preserve the local Phase 2D pilot.

Write only the report named above. Include a comparison of external implementations,
ranked recommendations for 3A–3D, a verification and profiling plan, and a decision list.
For each decision state options, recommendation, evidence, trade-offs, ADR impact and
whether it needs owner input before implementation or can wait for measurements.
Summarise constraints for Phase 4 separately. Leave code, ADRs and the roadmap unchanged.
