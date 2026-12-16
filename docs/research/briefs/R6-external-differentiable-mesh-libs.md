# Brief R6 — Modern differentiable rasteriser and FEM codebase practices beyond nvdiffrast

Output: `docs/research/R6-external-differentiable-mesh-libs.md` (follow `docs/research/_template.md`).

## Context

[R4](../R4-nvdiffrast-lessons.md) studied `NVlabs/nvdiffrast` (`253ac4f`) in depth. While
`nvdiffrast` contributed valuable CUDA kernel ideas (persistent work counters, warp-coalesced
atomics, zero-gradient early exit), its surrounding C++/Python engineering dates from 2020–2022,
carries a non-commercial licence (copy no code), links directly against `libtorch`, has no public
C++ API or repository test suite, crashes on empty tensors, and recomputes unsnapped geometry per
pixel in backward.

During the Phase 2C brainstorm (2026-12-16), a preliminary read-only scout of four actively
maintained permissive-licence repositories surfaced stronger modern references for **Phase 2C/2D
(CPU backward & tests)**, **Phase 3 (optional Torch autograd)**, and **Phase 4 (CUDA backward)**:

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

## Questions for full researcher scout

1. **Phase 3 (Torch autograd & `torch.compile` / `gradcheck` integration).**
   Compare how `NVIDIA/warp` (`wp.from_torch` + Python `torch.autograd.Function`, stream ordering,
   `needs_input_grad`, non-contiguous upstream `grad_output`) and `gsplat` (Python
   `autograd.Function` vs `TORCH_LIBRARY` custom ops, inference/no-grad bypass) expose
   differentiable ops without breaking `tetvox` ADR 0001 (no `libtorch` build dependency). Check
   whether `torch.library.custom_op` (pure Python registration in PyTorch ≥ 2.4) buys `torch.compile`
   support cleanly over our DLPack ops, or adds unwanted copies/constraints.
2. **Phase 4 (CUDA backward kernels, precision, and scatter strategies).**
   Inspect `gsplat`'s backward kernels (`RasterizeToPixels*Bwd.cu`), `warp/native/mesh.{h,cu}` and
   `warp/_src/fem/` assembly kernels, and `drjit`/`mitsuba3` (Wenzel Jakob, BSD-3-Clause, nanobind
   author) if relevant:
   - How do they handle warp-local reductions before global `atomicAdd`?
   - Do any use FP64 accumulators on GPU, Kahan/compensated FP32, or pure FP32, and how do they
     handle consumer-GPU FP64 throughput penalties?
   - When does `warp/fem` gather via a cached vertex-to-tet CSR table vs scatter via atomics
     (comparing with R4 §6.2 item 7 for `vertex_grad`)?
3. **Validation, stream safety, and memory lifetime pitfalls.**
   Check `warp/_src/torch.py` and `gsplat` for stream-ordering bugs (`record_stream`, `wait_stream`,
   aliasing, non-contiguous `grad_output` coming out of PyTorch losses such as `.expand()` or
   sliced views) so Phase 3's `tetvox.torch` wrapper handles PyTorch's non-contiguous backward
   cotangents safely while keeping core ops strict C-contiguous (ADR 0008).
4. **Testing & numerical verification patterns.**
   Read `gsplat/_helper.py`, `gsplat/tests/cpp/`, and `warp/tests/interop/test_torch.py` in full.
   Identify which checks (`assert_grad_sparsity`, cosine/signed-bias guards, discontinuity-band
   checks for finite differences across simplex faces, C++ unit test harnesses) add real bug-catching
   power on top of `tetvox`'s deterministic Higham $\gamma_k$ reduction bounds (ADR 0015).
5. **Licence & attribution rules.**
   Verify the exact SPDX licences of any referenced files (`gsplat`, `warp`, `kaolin` are Apache-2.0;
   `pytorch` and `drjit` are BSD-3-Clause; `nvdiffrast` remains non-commercial per R4). Reiterate
   whether ideas only should be reimplemented in MIT `tetvox` (recommended: reimplement clean-room
   throughout so `tetvox` stays pure MIT with zero third-party notice obligations).

## Deliverable specifics

- Read actual source at named commit SHAs; cite `file:lines` and mark every claim `[V]` or `[I]`.
- Keep any cloned repositories or probe scripts strictly inside `scratch/` (or `/tmp`) and remove
  them when finished; copy no code into `tetvox`.
- Produce a ranked list of concrete recommendations grouped by **Phase 2C/2D**, **Phase 3 (Torch)**,
  and **Phase 4 (CUDA)**, stating explicitly whether any recommendation touches an accepted ADR.
