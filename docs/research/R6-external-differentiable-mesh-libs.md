# R6 — CUDA differentiable interpolation and gradient reductions for Phase 3

Status: draft
Brief: `briefs/R6-external-differentiable-mesh-libs.md`

**Phase 3A review, 2026-12-17.** [ADR 0017](../decisions/0017-cuda-interpolation.md)
records the owner's decisions after this draft. Use its arithmetic and validation
rules for implementation. The review corrected the derived atomic throughput
estimates in §§2.3, 2.5, 2.6 and 5.2. The original measurements are unchanged.

Tags: **[V]** verified (read directly in the cited primary source at its pinned commit, or in the
current `tetvox` tree at `a6a04a4`), **[M]** measured by an isolated CUDA C++ microbenchmark written
for this report and run on the development RTX PRO 1000 Blackwell Generation Laptop GPU (`sm_120`;
method in §6), **[I]** inferred (explicitly labelled **analytical estimate** for derived byte/FLOP/VRAM
models and error bounds, or **hypothesis** for unmeasured end-to-end performance projections).

## Question

1. **Kernel selection (Phase 3A–3C):** Comparing `gsplat`, `NVIDIA/warp`, `kaolin`, `pytorch` ATen,
   `nvdiffrast`, `drjit`, `mitsuba3`, and CUDA 13.5 CCCL/`cooperative_groups` against `tetvox`'s CPU
   implementation and CUDA raster backend, which simple initial CUDA kernel and ranked alternatives
   should each of operations 7–11 (`interpolate`, `interpolate_vjp_values`, `interpolate_vjp_bary`,
   `simplex_moments`, `vertex_grad`) use across 1D–3D, `float32`/`float64`, both channel layouts,
   `(N, C)` vertex storage, `C ∈ {0, 1, 2, 3, 8, 16, 41, 44, 8192}`, empty inputs, slices, and
   arbitrary gathered samples?
2. **Reductions and precision:** How accurate and expensive are direct FP32, direct FP64, two-level
   warp-FP32/global-FP64 (ADR 0005 / ADR 0010 D3), full FP64-widened (ADR 0015), and `FloatFloat`
   compensated reductions on consumer GPUs? How should $\pi_0$ reconstruction, product/difference
   widening, accumulation, intermediate rounding, and final casts be separated, and what per-op
   accuracy checks distinguish exact invariants, reduction bounds, and run-to-run spread?
3. **CUDA execution contract and Phase 4 boundary:** What host checks, device validation pre-passes,
   stream synchronisations, zeroing, `cudaMallocAsync` scratch lifetimes, device guards, aliasing
   rules, and CUDA graph constraints must the C++ API, nanobind bindings, and Python wrappers
   guarantee without `libtorch` linkage, and which Phase 4 PyTorch autograd constraints affect
   Phase 3 now?
4. **Phase 3D verification and profiling:** Which `gsplat` and `warp` test patterns close concrete
   gaps in `tetvox`'s current test suite, what are the per-op logical memory, arithmetic, atomic,
   and peak live VRAM budgets on the `181 × 217 × 181` adult atlas, and what synthetic and atlas
   benchmarking and Nsight Compute protocol should Phase 3D execute?

## Recommendation

**Licence verdict first: copy no external code into `tetvox` (MIT).** `gsplat` (`512d366`),
`NVIDIA/warp` (`705d5b4`), and the mesh/deftet CUDA kernels of `kaolin` (`669c1c3`) are Apache-2.0
**[V]** [1, 2, 3]; `pytorch` (`d3c95b8`), `drjit` (`f8dcb62`), and `mitsuba3` (`c174d23`) are
BSD-3-Clause **[V]** [4, 6, 7]. However, Apache-2.0 §4 requires attribution/NOTICE preservation if
source is copied **[V]** [1], `kaolin` also ships a non-commercial `LICENSE.NSCL` alongside
proprietary SPC headers (`kaolin/csrc/ops/spc/point_utils.h:1-12`) **[V]** [3], and `nvdiffrast`
(`253ac4f`) remains non-commercial **[V]** [5]. Reimplement architectural and algorithmic ideas only,
keeping `csrc/include/tetvox/interpolation.hpp` as the single shared math source **[I]**.

1. **Preserve ADR 0015's `double`-widened arithmetic across all five CUDA ops in Phase 3A–3C, and
   formally supersede ADR 0005 / ADR 0010 D3's *"float32 inside a block, float64 across blocks"*
   rule for Phase 3 correctness.** On the development consumer Blackwell GPU (`sm_120`), SM FP64 FMA
   throughput is 1:55.1 of FP32 (`222.4` vs `12,247.3 GFLOP/s`). The separate §2.1
   microbenchmark measured `atomicAdd` at `3.64 Gatom/s` for `double` and `6.79 Gatom/s`
   for `float` **[M]**. Rounding products, vertex
   differences, or intra-warp partial sums to `float32` breaks ADR 0015's exact precision invariants
   ($(1+\varepsilon)^2 - (1+2\varepsilon) = \varepsilon^2$, $(2^{24}-(-1)) - 2^{24} = 1$) **[V]**
   and slows or degrades real atlas scatters, whereas direct L2 `double` atomic accumulation into a
   stream-ordered `Temporary<double>` buffer matches CPU `float32` outputs **bit for bit (`0`
   mismatches)** on all tested adult-atlas backward scatters **[M]**. Defer any optional pure-FP32
   fast math mode (which speeds `interpolate` by `3.0×` and `interpolate_vjp_bary` by `2.6×` on
   1:64 consumer GPUs **[M]**) to Phase 5 / R5 behind an explicit owner decision.
2. **Op 7 (`interpolate`, Phase 3A): ship 1-thread-per-sample (`128` threads/block) calling
   `reconstruct_barycentrics` and `interpolate_channel` from `tetvox/interpolation.hpp`.** It uses
   zero dynamic/shared memory, handles arbitrary runtime `C` (including `0, 1, 41, 44, 8192`)
   with `O(D)` registers (`55–56` regs, `0` spill bytes), achieves `0` bit mismatches against CPU
   across all `312,802,028` adult-atlas `float32` values (`DFMA` is algebraically bit-identical to
   `DMUL + DADD` on widened `float32` operands **[I, analytical]** and verified empirically **[M]**),
   and beats `(sample, channel)` and sub-warp cooperative variants on C-order grids across every
   tested `C ∈ {1, 3, 8, 16, 44}` (`1.19–33.32 ms` in `f32`, `20.95 ms` in `f64`) **[M]**. Rank a
   16-lane sub-warp cooperative kernel (`38.83 ms` vs `56.12 ms` on random unordered `C = 44`
   gathers **[M]**) as the primary Phase 5 / R5 alternative.
3. **Op 8 (`interpolate_vjp_values`, Phase 3B): ship 1-thread-per-`(sample, channel)` pair (`128`
   threads/block, grid-stride safe above `max_blocks`) scattering into a zeroed `Temporary<double>`
   (`N · C` doubles, `18.33 MiB` at `C = 44`, resident in the `32 MiB` L2 cache) followed by a
   `double → float` cast kernel.** For `ChannelLayout::last`, adjacent threads read `grad_field`
   with unit stride and scatter to distinct channel addresses `v_j · C + c` with zero intra-warp
   address collisions when `C >= 32`, completing the full `C = 44` adult-atlas scatter in `34.63 ms`
   (`39.11 ms` unordered) — `1.89×` faster than 1-thread-per-sample (`65.40 ms`), `3.95×` faster
   than SM-side warp-owner `double` reductions (`136.82 ms`), and `~38–43×` faster than the 14-core
   CPU pilot (`1303–1476 ms`) **[M, V]**. By contrast, direct `float32` atomics (`21.80 ms`) suffer
   catastrophic swamping on high-degree boundary vertices (`max_abs = 1.759`!) **[M]**. Preserve
   ADR 0015's sample-level non-finite masking without scanning all `C` channels per thread: when
   `u == 0`, skip atomics immediately if `isfinite(weights.pi[0])`, and fall back to scanning
   `zero_upstream(s)` only when `!isfinite(weights.pi[0])` **[I, analytical]**.
4. **Op 9 (`interpolate_vjp_bary`, Phase 3B): ship 1-thread-per-sample with `zero_upstream` early
   exit and widened `double` differences/accumulators, plus a 32-lane warp-cooperative fast path
   when `ChannelLayout::last` and `num_samples` is small relative to `num_channels` (e.g.
   `num_samples < 65,536 && num_channels >= 64`).** On the `7.11M × 44` atlas, 1-thread-per-sample
   runs in `36.02 ms` (`last`) / `36.07 ms` (`first`) — `1.82×` faster than 16-lane cooperative
   reduction (`65.64 ms`) because 1:64 FP64 widening dominates over memory coalescing **[M]**. On
   small-sample high-channel workloads (`M = 1,024, C = 8,192`), 1-thread-per-sample launches only
   8 blocks (underfilling 20 SMs) whereas 32-lane cooperative reduction is `2.41×` faster (`1.12 ms`
   vs `2.70 ms`) **[M]**.
5. **Op 10 (`simplex_moments`, Phase 3C): ship 1-thread-per-sample direct `double` atomic scatter
   into `Temporary<double>` (`S · (D+1) · D`, `31.04 MiB` on adult atlas) with zero-`grad_bary`
   skip, and keep `__match_any_sync` warp-owner coalescing as a profiled Phase 3D / R5 alternative
   for extreme single-simplex contention.** Because `31.04 MiB` fits in the `32 MiB` L2 cache and
   C-order warps average only `2.1519` owned voxels per `(warp, tet)` group (`1.0027` on random
   gathers; 128-thread blocks reach only `2.2135`, ruling out block shared-memory reductions!),
   direct `double` atomics finish in `4.91 ms` C-order (`4.70 ms` unordered) vs `9.89 ms` for
   warp-coalesced `double` shuffles (which shift additions onto the 1:64 SM FP64 ALU) and only `4.3%`
   slower than direct `float32` atomics (`4.71 ms`) while achieving `0` bit mismatches vs CPU **[M]**.
   Warp-owner coalescing wins only under extreme hotspot contention (`131,072 → 1` simplex: `0.25 ms`
   vs `1.46 ms` **[M]**).
6. **Op 11 (`vertex_grad`, Phase 3C): ship 1-thread-per-simplex scatter with `SimplexStatus::ok`
   guard, per-simplex/per-corner zero-moment skip, `simplex_inverse` + `corner_position_grad` in
   `double`, and `double` atomics into `Temporary<double>` (`N · D`, `1.25 MiB`).** It runs in
   `0.38–0.42 ms` dense (`0.33 ms` at 5% active simplices) with `0` bit mismatches vs CPU **[M]**,
   beating vertex-parallel CSR gather (`1.21 ms` gather alone + `0.19 ms` CSR sort/build + `5.38 MiB`
   persistent table **[M]**) because CSR gather recomputes `simplex_inverse` up to `D + 1 = 4` times
   per simplex across incident vertices.
7. **Fuse two-array device validation pre-passes into a single stream synchronisation before any
   output or scratch write, and expose internal unchecked launchers behind the validating C++ API.**
   Under ADR 0008, ADR 0012, and ADR 0015, every public op 7–11 validates device-resident indices
   (`simplices` in `[0, N)`, `simplex_id` in `[-1, S)`, and `status[owner] == ok` in Op 10) before
   writing `out` **[V]**. Queueing `ValidVertexIndex` and `ValidOwner` against one two-int
   `Temporary<InvalidFlags>` and executing a single `read_back` (`~0.24–0.27 ms` **[M]**) preserves
   exact CPU exception priority and `out=` failure safety with one `cudaStreamSynchronize` per call,
   while documenting cleanly that public ops 7–11 (like `setup_simplices` and `barycentrics`) are
   not CUDA-graph-capturable unless a future opt-in unchecked path (R5 B) calls the factored inner
   launchers **[I]**.
8. **Harden `module.cpp` and `src/tetvox/interpolation.py` for multi-stream and multi-GPU safety
   now, keeping `libtorch` out of C++.** Template `bind_interpolation<T, Backend>` on `Cpu`/`Cuda`
   with `Backend::Scope` (`DeviceScope`), replace `_require_cpu` in `interpolation.py` with a
   capsule-free same-device check before `_empty(...)` (preventing wasted `1.165–2.331 GiB`
   allocations on mixed-device errors), and call `_prepare_outputs(stream, out)` on newly allocated
   CUDA outputs **[V, I]**. Adopt `gsplat`'s finiteness, sparsity, relative-$L_2$, cosine, and
   signed-bias checks alongside `warp`'s non-default stream, multi-GPU, and Compute Sanitizer
   stream-race checks in Phase 3A–3D **[V, I]**.

---

## Findings

### 1. External implementations, licences, and audit of preliminary discoveries

#### 1.1 Repository & file-level licence audit

All seven external codebases were inspected at pinned commits **[V]**:

| Repository | Pinned commit | Repository licence | Inspected file licences & MIT compatibility verdict |
|---|---|---|---|
| `nerfstudio-project/gsplat` [1] | `512d366b67` | Apache-2.0 (`LICENSE`) | `gsplat/cuda/csrc/*.{cu,cuh,h}`, `gsplat/cuda/include/Utils.cuh`, `gsplat/_helper.py`, `tests/cpp/*.cpp` carry `SPDX-License-Identifier: Apache-2.0` (UC Berkeley & NVIDIA) **[V]**. (`gsplat/rendering.py:1199-1226` warns that optional third-party Inria wrappers are non-commercial; no Inria code exists in `gsplat/cuda/csrc/` **[V]**.) Copy no code to avoid Apache-2.0 §4 NOTICE obligations in MIT. |
| `NVIDIA/warp` [2] | `705d5b4be3` | Apache-2.0 (`LICENSE.md`) | `warp/_src/fem/**`, `warp/_src/torch.py`, `warp/tests/interop/test_torch.py` carry `SPDX-License-Identifier: Apache-2.0` **[V]**. Reimplement ideas only. |
| `NVIDIAGameWorks/kaolin` [3] | `669c1c3417` | Dual: Apache-2.0 (`LICENSE`) + Non-commercial (`LICENSE.NSCL`) | **Mixed-licence hazard:** `kaolin/csrc/render/mesh/{rasterization_cuda,deftet_cuda}.cu` carry Apache-2.0 headers (`:1-14`), **but** `LICENSE.NSCL` imposes a non-commercial restriction (§3.3) and `kaolin/csrc/ops/spc/point_utils.h:1-12` carries an all-rights-reserved proprietary NVIDIA header **[V]**. Copy nothing. |
| `pytorch/pytorch` [4] | `d3c95b8263` | BSD-3-Clause (`LICENSE`) | `aten/src/ATen/OpMathType.h`, `aten/src/ATen/native/GridSampler.cpp`, `aten/src/ATen/native/cuda/{GridSampler,EmbeddingBackwardKernel}.cu` are BSD-3-Clause **[V]**. Ideas free to reimplement. |
| `NVlabs/nvdiffrast` [5] | `253ac4fcea` | NVIDIA Source Code License (1-Way Commercial) | Non-commercial derivative restriction (`LICENSE`); incompatible with MIT as established in R4 **[V]**. Copy nothing. |
| `mitsuba-renderer/drjit` [6] | `f8dcb6238f` | BSD-3-Clause (`LICENSE`) | `include/drjit/{array_router,extra}.h` and `docs/optim.rst` are BSD-3-Clause **[V]**. Ideas free to reimplement. |
| `mitsuba-renderer/mitsuba3` [7] | `c174d23dd1` | BSD-3-Clause (`LICENSE`) | `src/render/mesh.cpp` and `src/textures/mesh_attribute.cpp` are BSD-3-Clause **[V]**. Ideas free to reimplement. |

#### 1.2 Recheck and refinements of the five preliminary scout discoveries

1. **Shared per-(primitive, sample) math headers vs kernel scheduling (`gsplat` `512d366`) —
   confirmed with a call-site nuance.** `gsplat/cuda/csrc/RasterizeToPixels3DGSDevice.cuh:45-173`
   isolates pure `__device__` functions `eval_gaussian_weight` (`:45-60`),
   `rasterize_to_pixels_3dgs_blend_fwd` (`:62-95`), and `rasterize_to_pixels_3dgs_blend_bwd`
   (`:105-173`), leaving tile binning, shared-memory staging, warp reductions, and global atomics in
   the `.cu` translation units **[V]** [1]. Nuance: only `RasterizeToPixelsSparseBwd.cu:222` calls
   `rasterize_to_pixels_3dgs_blend_bwd`, whereas `RasterizeToPixels3DGSSerialBatchFwd.cu:250-303`
   and `RasterizeToPixels3DGSSerialBatchBwd.cu:177-325` call `eval_gaussian_weight` and inline the
   channel blend loop directly to specialize register arrays (`pix_out[PPT][CDIM]`) and warp
   reductions **[V]** [1]. `tetvox`'s `csrc/include/tetvox/interpolation.hpp:12-59` achieves the
   cleaner separation because its per-sample/per-corner primitives (`reconstruct_barycentrics`,
   `interpolate_channel`, `simplex_inverse`, `corner_position_grad`) are scalar or fixed-`D`
   (`D ≤ 3`), independent of runtime `C` **[V]**.
2. **Reference-element weights vs per-cell inverse Jacobian (`warp` vs `kaolin`/`nvdiffrast`) —
   confirmed at exact lines.** `warp/_src/fem/geometry/tetmesh.py:177-198` and
   `warp/_src/fem/space/shape/tet_shape_function.py:407-420` separate reference-simplex gradients
   (`dw_dc[m] - dw_dc[0]`, `m ∈ {1, 2, 3}`) from `cell_inverse_deformation_gradient` ($A^{-1}$)
   **[V]** [2]. By contrast, `kaolin/csrc/render/mesh/rasterization_cuda.cu:279-388` recomputes 2D
   quotient-rule partials per pixel and issues **6 global `atomicAdd`s inside the inner
   `for (int feat_dim = 0; feat_dim < num_feat; ++feat_dim)` loop** (`:372-387`), plus a launch-grid
   truncation bug `const int blocks = total_num_pixels / threads` (`:424`, launching `0` blocks when
   `total_num_pixels < 512`!) **[V]** [3]; and `nvdiffrast/csrc/common/rasterize.cu:172-211`
   recomputes `float32` edge functions per pixel with an asymmetric `copysignf(1e-6f, at)` (`:192`)
   absent from forward **[V]** [5].
3. **Lazy optional PyTorch interop without core `libtorch` linkage (`warp` `705d5b4`) — confirmed.**
   `warp/_src/torch.py:15-459` imports `torch` lazily inside helper functions (`stream_from_torch`
   `:410-436`, `from_torch` `:192-343`, `to_torch` `:346-407`) and exchanges raw device pointers,
   shapes, strides, and `cuda_stream` handles zero-copy without linking `warp`'s C++/CUDA core
   against `libtorch` **[V]** [2].
4. **Empty-tensor and widened-opmath conventions (`pytorch` `d3c95b8` vs `nvdiffrast` `253ac4f`) —
   confirmed with two critical corrections:**
   - *Correction 1 (`nvdiffrast` line numbers):* `nvdiffrast` rejects zero extents in
     `csrc/torch/torch_interpolate.cpp:67-69` (forward) and `:173-176` (backward) with
     `rast.size(...) > 0`, `tri.size(0) > 0`, `attr.size(...) > 0` (`:43-46` is the function header
     and stream guard) **[V]** [5].
   - *Correction 2 (`at::opmath_type<float>` is `float`, not `double`!):* While
     `GridSampler.cpp:321-345` validates shapes first, honours `output_mask[0]` (`input_requires_grad`),
     and zeroes `grad_grid` before returning early on `grid.numel() == 0 || input.numel() == 0`
     **[V]** [4], `aten/src/ATen/OpMathType.h:17-55` maps only `at::Half`, `at::BFloat16`, and
     `Float8_*` to `float`; **`at::opmath_type<float>` is `float`** (not `double`!) **[V]** [4].
     Furthermore, on CUDA, `grid_sampler_3d_backward_kernel` (`GridSampler.cu:770-975`) accumulates
     trilinear gradients in `scalar_t` (`float32` for `float32` inputs) and scatters via `float32`
     global `atomicAdd` (`fastAtomicAdd`), calling `globalContext().alertNotDeterministic(...)`
     (`:1126, 1188`) **[V]** [4]. Thus `tetvox`'s ADR 0015 (`double` widening for `float32` inputs)
     is **stricter** than PyTorch's `grid_sampler`, closer instead to `warp`'s FEM assembly default
     `accumulate_dtype=wp.float64` (`warp/_src/fem/integrate.py:2963, 2991`) **[V]** [2, 4].
5. **Gradient testing beyond scalar `allclose` (`gsplat` `512d366`) — confirmed.**
   `gsplat/_helper.py` implements `assert_grad_sparsity` (`:348-431`),
   `assert_grad_reference_close` (`:439-596`), and `assert_close_with_boundary_band` (`:604-853`)
   with upfront `torch.isfinite` guards (`:498-503, 710-715`) and `float64` metric evaluation
   (`rel_l2`, `rel_l1`, `cosine`, `signed_bias`); C++ tests reside at root `tests/cpp/`
   (`tests/cpp/test_raster_eval3d.cpp` and `tests/cpp/test_torchutils.cpp:224-340`), not
   `gsplat/tests/cpp/` **[V]** [1].

#### 1.3 Cross-library comparison of forward and backward kernel designs

| System | Sample & primitive assumptions | Channel support & layout | Value backward (Op 8 analogue) | Geometry backward (Ops 9–11 analogue) | Reduction precision (`f32` inputs) |
|---|---|---|---|---|---|
| **`gsplat`** (`512d366`) [1] | Pre-binned, depth-sorted 2D tiles (`16×16` pixels); all 32 lanes in a warp visit the **same** primitive `id_batch[t]` in lockstep (`SerialBatchBwd.cu:188-265`) **[V]**. | Compile-time `CDIM` list `GSPLAT_NUM_CHANNELS` (`Config.h:71-73`); `C ∈ {0, 41, 44, 8192}` unsupported without rebuild (`SerialBatchBwd.cu:375-381`). High `CDIM` forces `PPT=1` to stop `10×` register-spill slowdown (`SerialBatchFwd.cu:392-403`) and exceeds 48 KiB smem at `CDIM ≥ 32` (`SerialBatchBwd.cu:387-398`) **[V]**. | Full-warp butterfly `cg::reduce(warp, ..., cg::plus<float>())` across all 32 tile pixels + 1 `gpuAtomicAdd` per warp (`SerialBatchBwd.cu:156, 267-320`) **[V]**. | Per-(pixel, gaussian) analytic partials reduced across warp in registers + 1 `gpuAtomicAdd` per warp (`SerialBatchBwd.cu:285-324`) **[V]**. | `float32` warp tree + `float32` global `atomicAdd` **[V]**. |
| **`NVIDIA/warp` FEM** (`705d5b4`) [2] | Arbitrary quadrature points per element; optional prebuilt node-to-element CSR (`compress_node_indices` via `radix_sort_pairs` + RLE + scan, `fem/utils.py:66-153`) **[V]**. | Templated small vector/matrix fields; not arbitrary `C=44..8192` dynamic channels **[V]**. | Two-stage element dispatch → `node_sums[4·T]` → CSR node gather (`integrate.py:2060-2115`), or direct atomic scatter when unindexed **[V]**. | Reference-tet weight gradient `(dw_dc[m] - dw_dc[0])` × pre-inverted $A^{-1}$ (`tetmesh.py:188-198`, `tet_shape_function.py:407-420`) **[V]**. | Defaults to **`float64`** accumulation (`integrate.py:2963, 2991`) even for `float32` outputs **[V]**. |
| **`kaolin`** (`669c1c3`) [3] | 2D screen pixels (`rasterization_cuda.cu`) or tet vertices (`deftet_cuda.cu`); features pre-gathered per face `(B, F, 3, C)` **[V]**. | Arbitrary runtime `C` channels-last `(..., C)` **[V]**. | 1 thread/pixel loops `c = 0..C-1`, issuing `3·C` direct `float` `atomicAdd`s to `(B, F, 3, C)` (`rasterization_cuda.cu:352-357`) **[V]**. | Recomputes 2D edge partials from rounded barycentrics with `copysign(eps, k3)` applied twice; `6·C` global `atomicAdd`s inside channel loop (`:285-387`) **[V]**. | Pure `float32` arithmetic and `float32` global `atomicAdd` **[V]**. |
| **`pytorch` ATen** (`d3c95b8`) [4] | `GridSampler.cu`: 1 thread/output sample (`:770-975`). `EmbeddingBackwardKernel.cu`: sorts indices by target row, splits into `NROWS_PER_THREAD=10` segments with warp-strided channels (`:27-160, 270-360`) **[V]**. | Arbitrary runtime `C`; `(N, C, D, H, W)` (`GridSampler.cu`) or `(N, C)` (`Embedding`) **[V]**. | `GridSampler`: `8·C` direct `float32` `fastAtomicAdd`s per sample (`:850-955`). `Embedding` deterministic mode: `FloatFloat` (`hi + lo` Knuth two-sum) segmented gather (`:272-340`) **[V]**. | `GridSampler`: per-sample channel loop accumulating `gix, giy, giz` in `scalar_t` (`float32`), single write per sample (`:884-972`) **[V]**. | `float32` in `GridSampler`; ~48-bit `FloatFloat` in deterministic `EmbeddingBackward` **[V]**. |
| **`nvdiffrast`** (`253ac4f`) [5] | 2D grid pixels (`(N, H, W, 4)`), triangle id bit-packed in `float32` (`common.h:192-193`) **[V]**. | Arbitrary `C > 0` channels-last `(N, H, W, C)` (`interpolate.cu:58-68`) **[V]**. | 1 thread/pixel loops `c = 0..C-1`; `caAtomicAdd` stages via **shared-memory `float` `atomicAdd`** per `__match_any_sync` leader (`common.h:205-228`, `interpolate.cu:178-210`) **[V]**. | Separate ops: `interpolate` writes `(gb0, gb1)`, `rasterize_grad` recomputes unsnapped float edge functions + `1e-6f` area clamp per pixel (`rasterize.cu:170-211`) **[V]**. | Non-deterministic shared-mem `float32` atomic + global `float32` atomic **[V]**. |
| **`drjit` / `mitsuba3`** (`f8dcb62`, `c174d23`) [6, 7] | Arbitrary ray-hit samples (`SurfaceInteraction3f`); no spatial grid order (`mesh.cpp:2194-2287`) **[V]**. | `mesh.cpp:2537-2540` restricts `add_attribute` to `1..4` `float32` channels (`eval_attribute_n<1\|3>`) **[V]**. | `dr.scatter_add` with `ReduceMode.Local` (warp butterfly pre-reduction) vs `ReduceMode.Direct` (plain atomic; faster when destination array is large and warp collisions are rare, `optim.rst:157-188`) **[V]**. | Per-ray-hit $2×2$ Gram matrix $(e_i \cdot e_j)^{-1}$ inversion onto barycentrics (`mesh.cpp:2274-2286`) **[V]**. | Storage precision (`float32` or `float64`) **[V]**. |
| **`tetvox` Phase 3 target** | Arbitrary 1D–3D sample shapes `(*G,)` (C-order grids, strided slices, unordered/repeated gathers); unique snapped owner `∈ [-1, S)` **[V]**. | Arbitrary runtime `C ≥ 0` (`int64_t`), both `(*G, C)` (`last`) and `(C, *G)` (`first`), vertex storage `(N, C)`, `f32` & `f64` **[V]**. | Op 8 `interpolate_vjp_values`: independent VJP `(N, C)` **[V]**. | Factorised Ops `9 → 10 → 11`: `interpolate_vjp_bary` `(*G, D)` → `simplex_moments` `(S, D+1, D)` → `vertex_grad` `(N, D)` using snapped `setup` ($A^{-1}$) **[V]**. | ADR 0015: $\pi_0$ in `T`; products, diffs, and sums widened to `double`; round at op boundary **[V]**. |

---

### 2. Kernel decomposition and ranked strategies for operations 7–11 (Sub-question 1)

#### 2.1 Development GPU hardware baselines and adult-atlas coalescing statistics

Microbenchmarks on the development **NVIDIA RTX PRO 1000 Blackwell Generation Laptop GPU** (`sm_120`,
20 SMs, `32 MiB` L2 cache, 128-bit GDDR7 @ `384.0 GB/s` theoretical, `8,151 MiB` total / `8,080 MiB`
usable VRAM) establish four hardware facts that govern every kernel choice **[M]** (§6):

- **Consumer Blackwell 1:64 SM FP64 ALU ratio:** Sustained FP32 FMA throughput is `12,247.3 GFLOP/s`
  vs **`222.4 GFLOP/s`** for FP64 FMA — a measured **`55.08 : 1`** ratio (architectural 1:64 FP64
  throughput per SM subpartition) **[M]**. Crucially, `float ↔ double` conversion instructions
  (`F2F.F64.F32` / `F2F.F32.F64`) also execute through the throttled FP64 pipe **[I]**.
- **DRAM bandwidth and L2 residence:** Sustained device-to-device `float4` copy bandwidth (`2 ×
  1.251 GB`) is **`325.1 GB/s`** (84.7% of theoretical peak) **[M]**. Because `sm_120` has a
  **`32 MiB` L2 cache**, the entire adult-atlas vertex table (`54,598 × 44 × 4 B = 9.16 MiB`),
  connectivity (`338,993 × 4 × 4 B = 5.17 MiB`), `Op 8` `double` scatter buffer (`18.33 MiB`),
  `Op 10` `double` moment buffer (`31.04 MiB`), and `Op 11` `double` position buffer (`1.25 MiB`)
  each fit inside L2 **[I, analytical]**.
- **Fast hardware L2 `double` atomics:** Across `4.19M` L2-resident targets, global `atomicAdd`
  achieves `6.79 Gatom/s` in `float32` (`1.235 ms` for `8.39M` updates) and **`3.64 Gatom/s` in
  `float64`** (`2.303 ms` — only **`1.87×` slower** than `float32`, **not** `55×` slower!) **[M]**.
  Hardware L2 ROP/atomic units execute `atomicAdd(double*, double)` inside L2 cache slices without
  consuming the SM's 1:64 FP64 ALU **[I]**. Under pathological single-address contention (`1.05M → 1`
  address), direct L2 atomics serialize to `0.74 Gatom/s` (`1.426 ms` `f32`, `1.424 ms` `f64`), and
  warp-leader coalescing restores **`31.0×` speedup** (`0.046 ms` for both `f32` and `f64`) **[M]**.

Exact ownership and connectivity statistics on the `181 × 217 × 181` adult atlas (`M = 7,109,137`
voxels, `M_own = 6,998,400` owned, `N = 54,598`, `T = 338,993`, `0` skipped) when indexed flat by
1-thread-per-sample (`32`-lane warps, `128`-thread blocks) **[M]**:

| Sample ordering | Total samples | Owned samples | Active warps | Unique `(warp, owner)` groups | Singleton groups (`size == 1`) | Mean owned lanes / `(warp, owner)` | Unique `(block128, owner)` groups | Mean owned lanes / `(block128, owner)` | Unique `(warp, vertex)` groups (vs `4·M_own` refs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **C-order full grid** (`181×217×181`) | 7,109,137 | 6,998,400 | 220,083 | 3,252,264 | 1,759,720 (54.1%) | **2.1519×** | 3,161,628 | **2.2135×** | 4,942,064 (**5.6644×**) |
| **Strided `2×2×2` slice** (`91×109×91`) | 902,629 | 874,800 | 27,726 | 584,373 | 439,048 (75.1%) | **1.4970×** | 520,404 | **1.6810×** | 1,064,066 (**3.2885×**) |
| **Random permuted grid** (full) | 7,109,137 | 6,998,400 | 222,161 | 6,979,620 | 6,961,078 (99.7%) | **1.0027×** | 6,924,243 | **1.0107×** | 27,224,202 (**1.0283×**) |
| **Random permuted owned** (gather) | 6,998,400 | 6,998,400 | 218,700 | 6,979,052 | 6,959,940 (99.7%) | **1.0028×** | 6,922,777 | **1.0109×** | 27,212,302 (**1.0287×**) |

Three structural findings follow immediately from this table **[M, I]**:

1. **1D flat block reductions buy almost nothing over warp reductions (`2.2135×` vs `2.1519×` — a
   `2.8%` atomic reduction)!** Because `128 < 181` (one $z$-scanline) and convex tetrahedra intersect
   each $z$-line in a single contiguous interval (`warp_contiguous_runs == warp_unique_owner_groups ==
   3,252,264` **[M]**!), two warps in a 128-thread block share an owner at most at the single
   boundary voxel between lane 31 and lane 32 **[I, analytical]**. Shared-memory block reductions
   are therefore ruled out for 1D sample-indexed kernels (which must accept arbitrary 1D–3D shapes
   `(*G,)` without knowing spatial axes).
2. **Tail fan-in on the adult atlas is heavy-tailed:** Across all `338,993` tetrahedra, `3,636`
   (1.07%) own `0` voxels, median fan-in is `8`, mean is `20.645`, p95 is `48`, p99 is `164`, and
   **maximum single-tet fan-in is `20,724` voxels** (outer background/scalp tets) **[M]**. Vertex
   incident-simplex degree has min `2`, median `24`, mean `24.836`, p95 `38`, **max `76` tets** (`0`
   isolated vertices) **[M]**, so outer vertices receive $> 80,000$ sample-corner updates per step!
3. **Unordered gathers collapse warp owner multiplicity to `1.0027×` (99.7% singletons):** Any warp
   coalescing helper must check `if ((subMask & (subMask - 1u)) == 0u)` to bypass warp shuffles on
   singleton lanes; even then, `__match_any_sync` overhead must not penalise unordered gathers **[I]**.

---

#### 2.2 Stage 3A — Op 7 (`interpolate`)

**Comparison with external kernels and `tetvox` CPU:** `nvdiffrast` (`interpolate.cu:5-69`) and
`tetvox` CPU (`interpolation_cpu.cpp:132-150`) assign 1 thread/iteration per sample, loading `owner`,
`D + 1` vertex indices, and `D` stored weights once and looping over `c ∈ [0, C)` **[V]** [5].
`gsplat` (`SerialBatchFwd.cu:250-303`) buffers `CDIM` channels in per-thread registers, which spills
to local memory at large `CDIM` and forbids dynamic runtime `C` **[V]** [1]. Alternative mappings
assign 1 thread per `(sample, channel)` pair (eliminating channel loops and coalescing
`ChannelLayout::last` writes, at the cost of redundant `owner`/`simplices`/`bary` loads) or assign a
$K$-lane sub-warp tile ($K \in \{8, 16, 32\}$) per sample (sharing `owner`, `simplices`, and $\pi$ via
`__shfl_sync` while striding coalesced across `c`) **[I]**.

**Measured timings on `181 × 217 × 181` adult atlas (`M = 7,109,137`, `D = 3`, `128` threads/block,
`0` spill bytes across all kernels) **[M]**:**

| Kernel variant (`Op 7`) | Regs (`f32`) | `C=1` `last` | `C=3` `last` | `C=8` `last` | `C=16` `last` | `C=44` `last` (C-order) | `C=44` `first` (C-order) | `C=44` `last` (unordered) | `f64` `C=44` `last` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1. `SampleThread` (`f64`-widened, ADR 0015)** | 56 | **1.186 ms** | **2.677 ms** | **5.777 ms** | **12.197 ms** | **31.59–33.32 ms** | **29.429 ms** | 56.122 ms | **20.954 ms** |
| **2. `SubWarpCoop16` (`f64`-widened, dead-lane guarded)** | 48 | 15.058 ms | 15.466 ms | 15.051 ms | 15.729 ms | 35.771 ms | N/A (`last` only) | **38.826 ms** | 21.365 ms |
| **3. `SampleChannel` (`f64`-widened)** | 26 | 1.268 ms | 3.103 ms | 8.129 ms | 15.248 ms | 42.323 ms | 58.347 ms | 43.997 ms | 31.325 ms |
| *(Diagnostic: `SampleThread` pure-`f32` accum)* | 46 | — | — | — | — | *(18.586 ms)* | — | — | — |
| *(Diagnostic: `SubWarpCoop16` pure-`f32` accum)* | 48 | — | — | — | — | *(11.002 ms)* | — | — | — |

**Why `float64` (`20.95 ms`) ran faster than `float32` (`31.59–33.32 ms`) under ADR 0015 **[M, I]**:**
At `C = 44`, `6,998,400 × 44 = 3.079 × 10⁸` channel evaluations occur. In `float64`, vertex values
are already `double`, requiring only `4 DFMA`s per evaluation (`1.232 × 10⁹` FP64 instructions →
`11.1 ms` compute overlapped with `2.50 GB` writes) **[I, analytical]**. In `float32`, widening four
vertex `float`s to `double` and narrowing `sum` back to `float` adds **`5` `F2F` conversion
instructions + `4` `DFMA`s = `9` FP64-pipe instructions per evaluation (`2.77 × 10⁹` instructions)**,
making `float32` `interpolate` **compute-bound on `sm_120`'s 1:64 FP64 pipe** rather than memory-bound
**[M, I]**! When pure `float32` accumulation is tested diagnostically, `SampleThread` drops to
`18.59 ms` (uncoalesced stride-44 writes) and `SubWarpCoop16` drops to **`11.00 ms` (`3.0×` faster)**,
at the cost of `3,031,421 / 312,802,028` (`0.97%`) 1–2 ulp differences (`max_abs = 1.192e-07`,
`4,142` cells > 1 ulp) against `tetvox`'s widened CPU reference **[M]**.

**Ranked recommendations for Op 7:**
1. **Initial kernel (Phase 3A):** **1-thread-per-sample (`128` threads/block)** calling
   `reconstruct_barycentrics<T, D>` once and `interpolate_channel<T, D>` inside `for (c = 0..C-1)`.
   Simple, dimension-generic (`1D–3D`), layout-generic (`ChannelStrides`), `O(D)` registers, `0`
   shared memory, exact `0` bit mismatches with CPU in `float32`, and fastest across all C-order
   channel counts `C ∈ {1..44}` in both layouts.
2. **Alternative A (Phase 5 / R5):** **Adaptive sub-warp cooperative kernel (`K = 16` or `32` lanes
   per sample when `layout == last && C >= 16`)**, particularly valuable if unordered gathers
   (`38.83 ms` vs `56.12 ms` **[M]**) or an opt-in FP32 fast-math policy (`11.00 ms` **[M]**) are
   prioritised, or when `M` is small and `C` is large (`M = 1,024, C = 8,192`).
3. **Alternative B:** 1-thread-per-`(sample, channel)` — rejected as slower than `SampleThread` on
   C-order grids at every `C` (`42.32 ms` vs `31.59 ms` at `C = 44` `last`; `58.35 ms` vs `29.43 ms`
   `first` **[M]**) due to `C×` redundant weight reconstructions and integer divisions `idx / C`.

---

#### 2.3 Stage 3B — Op 8 (`interpolate_vjp_values`)

**Comparison with external kernels:** `kaolin` (`rasterization_cuda.cu:352-357`) and `nvdiffrast`
(`interpolate.cu:199-210`) loop over `C` inside 1-thread-per-pixel; `nvdiffrast` pre-reduces matching
triangles in a warp via shared-memory `float32` atomics (`common.h:221-228`), which is
non-deterministic even intra-warp and operates only in `float32` **[V]** [3, 5]. `warp` FEM
(`integrate.py:2060-2115`) and PyTorch `EmbeddingBackwardKernel.cu:27-160` sort/CSR-index destinations
for atomic-free gather, which requires preprocessing whenever sample owners change **[V]** [2, 4].

**Measured timings (including output/scratch `cudaMemsetAsync` + `double → float` cast) and accuracy
on `181 × 217 × 181` adult atlas (`M = 7,109,137`, `N = 54,598`) **[M]**:**

| Kernel variant (`Op 8`, `f32` inputs) | Regs | `C=1` `last` | `C=8` `last` | `C=16` `last` | `C=44` `last` (C-order) | `C=44` `last` (unordered) | `C=44` `first` (C-order) | `C=44` `max_abs` vs CPU (`bit_mism / 2.40M`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **1. `SampleChannel_FP64` (1 thr / `(s, c)`, L2 `f64` atomic)** | 30 | 2.067 ms | **6.781 ms** | **14.517 ms** | **34.625 ms** | **39.110 ms** | **81.535 ms** | **`0.000e+00` (`0` mism)** |
| **2. `Tiled8x16_RunMerge_FP64` (`4.6 KiB` smem, $z$-run merge)** | 27 | — | — | — | 61.392 ms | — | — | `0.000e+00` (`0` mism) |
| **3. `SampleThread_FP64` (1 thr / `s`, serial `c` loop)** | 55 | **2.054 ms** | 13.512 ms | 35.294 ms | 65.400 ms | — | — | `0.000e+00` (`0` mism) |
| **4. `WarpOwner_FP32Local_FP64Global` (`__match_any_sync`)** | 40 | 2.570 ms | 16.052 ms | 34.326 ms | 95.584 ms | — | — | `4.883e-04` (`95,963` mism) |
| **5. `WarpOwner_FP64Local_FP64Global` (`__match_any_sync`)** | 40 | 3.304 ms | 25.978 ms | 48.762 ms | 136.823 ms | 80.225 ms | 132.461 ms | `0.000e+00` (`0` mism) |
| *(Diagnostic: `SampleChannel_FP32` direct `f32` atomic)* | 28 | *(2.161 ms)* | *(4.710 ms)* | *(7.731 ms)* | *(21.795 ms)* | — | — | **`1.759e+00` (`2,029,455` mism!)** |

**Key insights from Probe C **[M, I]**:**
1. **Why `SampleChannel_FP64` wins decisively (`34.63 ms` vs `65.40–136.82 ms`, and `~40×` faster
   than 14-core CPU's `1303–1476 ms`):** For `ChannelLayout::last`, mapping `idx = s * C + c` gives
   100% unit-stride coalesced reads of the `1.165 GiB` `grad_field` tensor **and** spreads the 32
   threads of a warp across 32 *distinct* channel offsets `v_j * C + c` inside the L2-resident
   `18.33 MiB` `Temporary<double>` buffer.
   **Throughput correction [I, analytical].** Before skips there are at most
   `6,998,400 × 44 × 4 = 1,231,718,400` updates. At the §2.1 microbenchmark rate of
   `3.64 Gatom/s` these would take **338.4 ms**. The earlier `33.8 ms` estimate was
   off by a factor of ten. The reported `34.625 ms` **[M]** is a whole-op timing.
   The issued update count and a comparable peak rate were not established, so the
   earlier claim of 97.6% utilisation is withdrawn.
   By contrast, SM-side warp-owner `double` reductions (`136.82 ms`) and shared-memory run merging
   (`61.39 ms`) move `double` additions onto the 1:64 throttled SM FP64 pipe (or add barrier/strided
   overhead) and run `1.77×–3.95×` slower **[M]**.
2. **Direct `float32` global atomics fail catastrophically on the real adult atlas:**
   `SampleChannel_FP32` (`21.80 ms`) produces **`max_abs = 1.759`** (`84.5%` elements wrong) because
   high-degree outer vertices accumulate $> 80,000$ updates in arbitrary order and stagnate once the
   running sum exceeds $2^{24}$ times individual voxel contributions **[M, I]**.
3. **Sample-order preprocessing (`cub::DeviceRadixSort::SortPairs`) cost:** Sorting `M = 7,109,137`
   `(owner, sample_idx)` pairs (20-bit radix) takes only **`1.159 ms`** on `sm_120`, **but** requires
   **`55.03 MiB` CUB scratch + `54.24 MiB` sorted pair buffers (`109.3 MiB` total)** **[M]**, and a
   full corner-vertex CSR gather over `4 · M_own = 27.99M` pairs would require `~440 MiB` of
   temporary sort buffers **[I, analytical]**. When owners are fixed across hundreds of pure
   value-fitting iterations (R5), pre-building a sample-to-vertex CSR once could pay off; for an
   independently callable stateless Op 8, `SampleChannel_FP64` needs only `18.33 MiB` scratch and is
   nearly invariant to sample ordering (`34.63 ms` C-order vs `39.11 ms` random gather) **[M]**.
4. **Preserving ADR 0015 sample-level non-finite masking in a `(sample, channel)` kernel:** As proved
   in `interpolation_cpu.cpp:77-84, 165-177` and `test_interpolation_vjp_cpu.py:214-231` **[V]**, an
   owned sample with `bary = [inf]` and `grad_field = [0, 1]` must write `NaN` (not `0`) to channel 0
   because the sample's upstream vector is *not* entirely zero, whereas `grad_field = [0, -0.0]` must
   write `0`. In `SampleChannel_FP64`, thread `(s, c)` checks `owner = simplex_id[s]`; if `owner < 0`
   it returns. Next it loads `u = grad_field[idx]` and reconstructs `w = reconstruct_barycentrics(bary + s*D)`:
   - If `u != 0`: scatter `double(w.pi[j]) * double(u)` immediately (`zero_upstream(s)` is false).
   - If `u == 0 && isfinite(w.pi[0])`: return immediately without touching `simplices` or atomics!
     (Since `w.pi[0] = 1 - sum_{j=1}^D pi_j` is finite iff all `w.pi[0..D]` are finite **[I,
     analytical]**, `double(w.pi[j]) * 0.0` is identically `+0.0`, so skipping the atomic add is
     100% IEEE-754 equivalent to adding `0.0` into a `+0.0`-initialised buffer!)
   - If `u == 0 && !isfinite(w.pi[0])` (rare non-finite `bary` edge case): scan `zero_upstream(s)`
     across the `C` channels of sample `s`; if false, execute the 4 `atomicAdd`s of `w.pi[j] * 0.0`
     to propagate `NaN`, else return **[I, analytical]**.

**Ranked recommendations for Op 8:**
1. **Initial kernel (Phase 3B):** **1-thread-per-`(sample, channel)` pair (`128` threads/block,
   grid-stride loop if `ceil(M·C / 128) > max_blocks`)** accumulating into `Temporary<double>(N · C)`
   (or directly into `out` when `T == double`) with the `u == 0 && isfinite(w.pi[0])` fast skip,
   followed by `for_each` `double → float` cast when `T == float`.
2. **Alternative A (Phase 5 / R5, `ChannelLayout::first` tuning):** For `ChannelLayout::first` at
   large `C` (`81.54 ms` vs `34.63 ms` `last` **[M]**, slower because 32 adjacent threads share the
   same `c` and collide on `v_j * C + c`), a 2D `(sample_tile × channel_tile)` transposition or
   warp-owner pre-reduction can reduce L2 same-address atomic serialization if `(C, *G)` becomes hot.
3. **Alternative B (Phase 5 / R5, fixed-mesh multi-step fitting):** Precomputed sample-to-vertex CSR
   segmented gather (`FloatFloat` or `double`), amortising the sort/CSR build across fixed-mesh steps.

---

#### 2.4 Stage 3B — Op 9 (`interpolate_vjp_bary`)

**Comparison with external kernels:** `nvdiffrast` (`interpolate.cu:195-213`) fuses `gb0, gb1`
accumulation into the per-pixel channel loop of `InterpolateGradKernel` in `float32`, whereas
`tetvox` keeps Op 9 independently callable (`ADR 0009`, `ADR 0015`) so moving-mesh registration with
frozen vertex probabilities (`Phase 2D`) skips Op 8 completely **[V]** [5]. Op 9 has **no cross-sample
atomics**: each owned sample computes $D$ dot products $g_m = \sum_{c=0}^{C-1} (F_{v_m,c} - F_{v_0,c})\, u_c$
in `double` and writes `(*G, D)` **[V]**.

**Measured timings and accuracy (`M = 7,109,137` adult atlas + `M = 1,024, C = 8,192` high-channel
microbenchmark) **[M]**:**

| Kernel variant (`Op 9`) | Regs (`f32`) | `C=1` `last` | `C=8` `last` | `C=16` `last` | `C=44` `last` (`7.11M`) | `C=44` `first` (`7.11M`) | `M=1,024, C=8,192` `last` | `C=44` `max_abs` vs CPU (`bit_mism`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **1. `SampleThread_FP64` (1 thr / `s`, ADR 0015)** | 55 | **1.335 ms** | **6.719 ms** | **13.013 ms** | **36.017 ms** | **36.067 ms** | 2.703 ms | **`0.000e+00` (`0` mism)** |
| **2. `SubWarpCoop16_FP64` (16 lanes / `s`, `shfl_down`)** | 50 | 30.992 ms | 31.002 ms | 31.010 ms | 65.636 ms | N/A | — | `0.000e+00` (`0` mism) |
| **3. `SubWarpCoop32_FP64` (32 lanes / `s`, `shfl_down`)** | 48 | 68.262 ms | 68.274 ms | 68.287 ms | 118.687 ms | N/A | **1.122 ms** | `0.000e+00` (`0` mism) |
| *(Diagnostic: `SampleThread_FP32` pure-`f32` diffs/sums)* | 56 | *(0.684 ms)* | *(1.719 ms)* | *(3.802 ms)* | *(13.902 ms)* | — | — | `1.192e-07` (`4.87M` mism; **fails `2^24` test!**) |

**Key insights from Probe D **[M, I]**:**
1. On dense 3D volumes (`M = 7.11M`), `SampleThread_FP64` (`36.02 ms` `last`, `36.07 ms` `first`)
   saturates all 20 SMs (`55,541` blocks of 128 threads) and is `1.82×–3.30×` faster than sub-warp
   cooperative kernels (`65.64–118.69 ms`), because sub-warp Reduction adds `3 × log2(K)` 64-bit
   warp shuffles + `3 × log2(K)` `DADD`s on the 1:64 FP64 unit plus padded idle lanes when `C` is not
   a multiple of `K` (`44 % 16 = 12`, `44 % 32 = 12`) **[M, I]**.
2. Conversely, when `M` is small and `C` is huge (`M = 1,024, C = 8,192`, e.g. `test_cancellation_and_high_fan_in`
   where `M = 1, C = 8,192`!), `SampleThread_FP64` launches only `1–8` blocks (leaving 60–95% of SMs
   idle and serialising `8,192` iterations on 1 lane!), whereas `SubWarpCoop32_FP64` is **`2.41×`
   faster** (`1.122 ms` vs `2.703 ms` at `M = 1,024`, and up to `~32×` faster at `M = 1, C = 8,192`
   **[I, analytical]**) while remaining deterministic!
3. **Important non-finite rule in `SampleThread_FP64` (`interpolation_cpu.cpp:193-203`):** Check
   `zero_upstream(grad_field, sample, s, C)` once at the top of owned sample `s` (or compute a warp
   `__any_sync` over chunks in `SubWarpCoop32`), and **do not** skip individual `u == 0` channels
   inside the `c` loop when `zero_upstream` is false — otherwise `values = [inf, 1]` with
   `u = [0, 1]` would skip `inf * 0 = NaN` and violate `test_nonfinite_masking` (`:225, 230`) **[V]**!

**Ranked recommendations for Op 9:**
1. **Initial kernel (Phase 3B):** **1-thread-per-sample (`SampleThread_FP64`, `128` threads/block)**
   checking `owner == -1 || zero_upstream(...)` before accumulating `(double(val) - double(base)) *
   double(u)` in `double sums[D]`. Optionally dispatch to a 32-lane warp-per-sample kernel when
   `layout == ChannelLayout::last && num_samples < 65536 && num_channels >= 64` (25-line template,
   exact deterministic tree sum, solves small-`M` large-`C` under-occupancy cleanly).
2. **Alternative A (Phase 5 / R5):** Opt-in FP32 accumulation (`13.90 ms` **[M]**) only if an
   explicit fast-math policy is ever requested by the owner.

---

#### 2.5 Stage 3C — Op 10 (`simplex_moments`)

**Comparison with ADR 0010 D3 and external kernels:** ADR 0010 D3 proposed warp-coalescing per-voxel
moment contributions by `owner` (`__match_any_sync`) in `float32` inside a warp and scattering in
`float64` across blocks, deferring block reductions until measured **[V]**. Section 2.1 already
measured that 128-thread block reductions cut unique owner groups by only `2.8%` over 32-lane warps
(`3.162M` vs `3.252M`) **[M]**. Probe E tests all six warp/direct × precision combinations directly on
`sm_120` **[M]**:

| Kernel variant (`Op 10`, `D=3`, `12` moments/tet) | Regs | C-order atlas (`7.11M`, med / p95) | Unordered gather (`7.11M`) | High fan-in (`131,072 → 1` tet) | Atlas `max_abs` vs CPU (`bit_mism / 4.07M`) | High fan-in `abs_err` (`exact = 2112.5`) |
|---|---:|---:|---:|---:|---|---|
| **1. `Direct_FP64_Global` (1 thr / `s`, L2 `f64` atomic)** | 34 | **4.913 / 4.949 ms** | **4.704 ms** | 1.455 ms | **`0.000e+00` (`0` mism)** | **`1.526e-05` (`0` ulp in `f32`)** |
| **2. `WarpOwner_FP32Local_FP64Global` (ADR 0005 / 0010 D3)** | 38 | 5.537 / 5.594 ms | — | **0.240 ms** | `1.907e-06` (`804,777` mism) | `1.526e-05` (**fails `(1+eps)²` test!**) |
| **3. `WarpOwner_FloatFloat_FP64Global` (`two_prod` + `two_sum`)** | 32 | 6.146 / 6.584 ms | — | 0.369 ms | `3.587e-43` (`7,931` subnormal mism) | `1.526e-05` (`0` ulp in `f32`) |
| **4. `WarpOwner_FP64Local_FP64Global` (`__match_any_sync` `f64`)** | 40 | 9.891 / 10.793 ms | 4.780 ms | **0.249 ms** | **`0.000e+00` (`0` mism)** | **`1.526e-05` (`0` ulp in `f32`)** |
| *(Diagnostic: `Direct_FP32_Global`)* | 30 | *(4.711 / 4.730 ms)* | — | *(1.842 ms)* | `5.364e-05` (`1,668,801` mism) | **`1.564e-02` (`1024×` worse!)** |
| *(Diagnostic: `WarpOwner_FP32Local_FP32Global`)* | 36 | *(5.260 / 5.279 ms)* | — | — | `1.144e-05` (`1,554,630` mism) | — |

**This is one of R6's most important empirical challenges to prior intuition **[M, I]**:**
- R4 §6.2 projected that warp-coalescing `simplex_moments` would speed up Op 10 by cutting `84.0M`
  atomics down to `39.0M` (or `6.5M` inside a K3 row-parallel fused pass). On a **sample-parallel**
  standalone Op 10 (`181 × 217 × 181` grid, mean group size `2.1519` **[M]**) running on a **1:64
  consumer Blackwell GPU with `32 MiB` L2 cache**, `Direct_FP64_Global` (`4.913 ms`) is **`2.01×`
  faster** than `WarpOwner_FP64Local_FP64Global` (`9.891 ms`) and **`1.13×` faster** than
  `WarpOwner_FP32Local_FP64Global` (`5.537 ms`), while being only **`0.20 ms` (4.3%) slower** than
  unsafe `Direct_FP32_Global` (`4.711 ms`) and matching CPU `simplex_moments` **bit for bit (`0`
  mismatches across all `4,067,916` outputs)** **[M]**!
- **Why?** The `31.04 MiB` `double` moment array fits in `sm_120`'s `32 MiB` L2 cache.
  At most `83,980,800` updates are needed before skips. The §2.1 microbenchmark does
  not bound this kernel's runtime or explain the measured `4.91 ms`. When warp
  lanes instead shuffle and add `12` `double`s on the SM (`WarpOwner_FP64Local`), they pay `24+` 32-bit
  shuffles plus serial/tree `DADD`s on the 1:64 SM FP64 pipe for a mere `2.15×` atomic reduction
  (`54.1%` of groups are singletons!) **[M, I]**.
- **When does `WarpOwner` win?** Under extreme single-simplex hotspot contention (`131,072` samples
  all hitting simplex `0`, or coarse 6-tet Kuhn grids where all 32 lanes in every warp hit the same
  tet!), L2 single-address atomic serialization dominates and `WarpOwner_FP64Local_FP64Global` runs
  **`5.84×` faster** (`0.249 ms` vs `1.455 ms`) **[M]**. Wait: notice why `WarpOwner_FP64Local` took
  `4.780 ms` on `Unordered Gather` (where `99.7%` of groups hit our singleton fast-path `(subMask &
  (subMask - 1u)) == 0u` and skipped all shuffles/SM `DADD`s!) vs `9.891 ms` on C-order (where small
  groups of size `2–4` paid warp divergence + 1:64 SM `DADD`s) **[M]**! If a warp-coalesced path is
  ever enabled, gating SM reduction to high-multiplicity warps (`__popc(subMask) >= 8`, e.g. coarse
  tets / outer scalp tets with `20,724` voxels!) avoids the small-group SM FP64 penalty while still
  protecting against `32-to-1` L2 hotspot stalls **[I, hypothesis]**!

**Ranked recommendations for Op 10:**
1. **Initial kernel (Phase 3C):** **1-thread-per-sample direct `double` atomic scatter
   (`Direct_FP64_Global`, `128` threads/block)** with `owner == -1 || zero_upstream(grad_bary, i, D)`
   early exit, `reconstruct_barycentrics<T, D>` in `T`, and `(D+1)·D` `atomicAdd(double*, ...)` calls
   into `Temporary<double>` (`out` directly for `float64`), followed by `double → float` cast.
   `34` registers, `0` shared memory, `4.91 ms` C-order / `4.70 ms` unordered, `0` bit mismatches.
2. **Alternative A (Phase 3D / R5 coarse-mesh profiling):** **Thresholded warp-owner `double`
   coalescing (`__popc(subMask) >= 8`)**, activating SM tree reduction only when $\ge 8$ lanes in a
   warp collide on the same large simplex (`6`-tet / `48`-tet coarse Kuhn benchmarks from
   `k3_launchers.cu:85-90`).
3. **Alternative B:** `WarpOwner_FloatFloat_FP64Global` (`6.15 ms` **[M]**) — clever pure-FP32 SM
   math (`~48`-bit precision via `fmaf` two-prod + Knuth two-sum), slower than `Direct_FP64_Global`
   on `32 MiB` L2 (`6.15` vs `4.91 ms`), but useful if future GPUs with tiny L2 caches spill the
   `31.04 MiB` moment buffer to DRAM.

---

#### 2.6 Stage 3C — Op 11 (`vertex_grad`)

**Comparison of simplex-parallel scatter vs vertex-parallel CSR gather:** `warp` FEM builds a static
node-to-element CSR via `compress_node_indices` (`warp/_src/fem/utils.py:66-153`: radix sort + RLE +
prefix scan) so node assembly gathers deterministically without atomics **[V]** [2]. In `tetvox`,
`vertex_grad` is stateless (`tetvox::cuda::vertex_grad(setup, connectivity, moments, grad_positions,
stream)` — no cached topology object exists in `SimplexSetup` or `ConnectivityView`, `ADR 0009`,
`ADR 0015`) **[V]**, and on the adult atlas `S = 338,993`, `N = 54,598`, mean vertex degree `24.84`
(`max = 76`) **[M]**.

**Measured timings and accuracy (`S = 338,993`, `N = 54,598`, `D = 3`) **[M]**:**

| Kernel variant (`Op 11`, `f32` inputs) | Regs | Dense moments (`100%` active) | Sparse moments (`5%` active) | Persistent/temp storage | `max_abs` vs CPU (`bit_mism / 163.8k`) |
|---|---:|---:|---:|---|---:|
| **1. `SimplexScatter_ZeroSkip_FP64`** | 48 | **0.418 ms** | **0.333 ms** | `1.25 MiB` `Temporary<double>` | **`0.000e+00` (`0` mism)** |
| **2. `SimplexScatter_Eager_FP64` (corner skip only)** | 48 | **0.379 ms** | 0.376 ms | `1.25 MiB` `Temporary<double>` | **`0.000e+00` (`0` mism)** |
| **3. `VertexGather_CSR_FP64` (gather kernel only)** | 40 | 1.208 ms *(+ `0.185 ms` CSR build)* | — | `5.38 MiB` CSR + `10.50 MiB` sort temp | **`0.000e+00` (`0` mism)** |
| *(Diagnostic: `SimplexScatter_ZeroSkip_FP32Global`)* | 48 | *(0.406 ms)* | — | `0` scratch | `7.629e-06` (`106,138` mism; **fails `(1+eps)²`!**) |

**Why simplex-parallel scatter (`0.38–0.42 ms`) beats CSR vertex gather (`1.21 ms` even with a free
cached CSR!) by `2.9×–3.2×` **[M, I]**:**
1. In `SimplexScatter`, each `ok` simplex computes `simplex_inverse` ($D^2 = 9$ `double` multiplies
   from `normals` and `bary_scale`) **once** and reuses $A^{-1}$ across all $D + 1 = 4$ corners,
   issuing at most `12` `double` atomics into a **`1.25 MiB`** buffer (`N · 3 · 8 B`).
   The buffer fits in L2. Applying the §2.1 rate to the full `4.07M` potential updates
   gives `1.12 ms`. Actual update counts depend on skips **[I, analytical]**.
2. In `VertexGather_CSR`, each vertex gathers over its `24.84` average (`76` max, causing severe
   intra-warp loop-length divergence!) incident `(simplex, corner)` entries and either **recomputes
   `simplex_inverse` `4×` (`1.36M` times instead of `339k`)** with random gathers from `53.3 MiB` of
   `normals`/`moments`, or requires an extra pre-pass storing `S · (D+1) · D` pre-multiplied corner
   gradients (`10.35 MiB` `f32` / `20.69 MiB` `f64`) before gathering **[M, I]**.
3. Even at `0.42 ms`, `Op 11` accounts for **`< 0.6%`** of a moving-mesh adult-atlas GPU step
   (`~82 ms` total for `setup + rasterize + interpolate + vjp_bary + moments + vertex_grad` **[I,
   analytical sum of measured kernels]**), so adding a stateful CSR cache to the public API is
   completely unjustified **[I]**.

**Ranked recommendations for Op 11:**
1. **Initial kernel (Phase 3C):** **1-thread-per-simplex scatter (`128` threads/block)** checking
   `setup.status[s] == SimplexStatus::ok`, checking per-corner `zero_upstream(moment, D)` (with an
   upfront whole-simplex zero check so sparse gather workloads skip loading `normals`/`bary_scale`),
   computing `simplex_inverse` and `corner_position_grad` in `double`, and scattering via `atomicAdd`
   into `Temporary<double>(N · D)` (`out` for `float64`) + `double → float` cast.
2. **Alternative A (Phase 5 / R5 deterministic mode):** Two-pass corner evaluation + cached CSR
   vertex gather *only* if bitwise run-to-run determinism under arbitrary concurrency is ever
   requested as an opt-in feature.

#### 2.7 Coverage across dimensions, dtypes, layouts, channel counts, and edge inputs

All five recommended initial kernels handle the full Phase 3 input matrix without code duplication:
- **Dimensions `D ∈ {1, 2, 3}` and dtypes `T ∈ {float, double}`:** Explicitly instantiated via the
  existing 6-way `(T, D)` macro (`TETVOX_INSTANTIATE_INTERPOLATE_CUDA(T, D)` mirroring `cuda.cu:214-230`
  and `interpolation_cpu.cpp:280-297`) **[V]**. Register arrays (`weights.pi[D+1]`, `inverse[D][D]`,
  `sums[D]`) are compile-time bounded (`D ≤ 3`), using `26–56` registers and `0` bytes of local stack
  frame **[M]**.
- **Layouts and vertex storage:** `ChannelStrides` (`{C, 1}` for `ChannelLayout::last`, `{1, M}` for
  `ChannelLayout::first`, and fixed `{C, 1}` for `(N, C)` `values`/`grad_values`) works identically on
  device and host (`interpolation_cpu.cpp:44-49, 70-71`) **[V]**. No `float2`/`float4` alignment
  restriction is imposed (unlike `nvdiffrast` `torch_interpolate.cpp:108-112`, which aborts on
  unaligned pointers and assumes specific widths **[V]** [5]), so prime/odd channel counts (`C ∈ {1, 3,
  41}`) and sub-tensor offsets work natively without remainder peel bugs **[I]**.
- **Zero and large channel counts (`C ∈ {0, 1, 2, 3, 8, 16, 41, 44, 8192}`):** `C == 0` short-circuits
  on the host after device index validation (`Op 7`, `Op 8` return; `Op 9` zeroes `(*G, D)` via
  `fill_bytes`) **[V, I]**. Arbitrary runtime `C` (`int64_t`) uses zero per-channel registers or
  shared memory, avoiding `gsplat`'s `GSPLAT_NUM_CHANNELS` rebuild trap and register spills **[V]** [1].
- **Empty inputs, slices, and arbitrary gathers:** `sample_count<D>` (`module.cpp:352-368`) flattens
  any C-contiguous sample shape `(*G,)` of rank `1..D` (full grids, contiguous slices, 1D gathered
  vectors with repeated or unordered owners, and zero-extent shapes like `(2^31, 2^32, 0)` without
  overflow) into `int64_t num_samples` **[V]**.

---

### 3. Parallel reductions, numerical precision, and consumer GPU FP64 cost (Sub-question 2)

#### 3.1 Stage-by-stage arithmetic separation

Following `ADR 0015` (`csrc/include/tetvox/interpolation.hpp` and `csrc/src/interpolation_cpu.cpp`),
floating-point precision across ops 7–11 separates cleanly into five distinct stages **[V, I]**:

1. **$\pi_0$ reconstruction in input dtype `T` (`interpolation.hpp:12-21`):**
   $\pi_0 = T(1) - \sum_{j=1}^D \pi_j$ accumulated strictly in storage precision `T` in increasing
   index order `j = 1 .. D`, **without clamping** (preserving tiny negative $\pi_0$ down to $-\varepsilon$
   caused by stored-weight rounding, verified by `test_interpolation_vjp_cpu.py:190-195` and
   `test_interpolation_geometry_cpu.py:190-194`) **[V]**. Widening $\pi_1 \dots \pi_D$ to `double`
   *before* subtracting from `1.0` would change $\pi_0$ by up to $D \cdot \frac{1}{2}\text{ulp}_{32}$
   and break forward/adjoint consistency with `interpolate` **[I, analytical]**.
2. **Product and vertex-difference precision:**
   - Widening operands to `double` *before* multiplying ($\text{double}(\pi_j) \cdot \text{double}(u)$
     in Ops 7, 8, 10) is **exact** for `float32` inputs because the product of two 24-bit significands
     has at most 48 bits, fitting with 5 bits to spare inside IEEE-754 `float64` (53-bit significand)
     **[I, analytical]**.
   - **Algebraic proof of `DFMA` bit-identity for widened `float32`:** Because $p = \text{double}(a)
     \cdot \text{double}(b)$ has zero rounding error in `float64`, $\text{fma}(a, b, s) =
     \text{rn}(a \cdot b + s) = \text{rn}(\text{rn}(a \cdot b) + s) = \text{dadd\_rn}(\text{dmul\_rn}(a,
     b), s)$! Thus `nvcc`'s default `--fmad=true` contraction produces **bit-identical** results to
     x86 SSE/AVX `mulsd + addsd` for `float32` `interpolate` (`0` bit mismatches across `312,802,028`
     adult-atlas elements **[M]**). For `float64` `interpolate`, `DFMA` differs by $\le 1.5\text{ ulp}_{64}$
     (`max_abs = 3.331e-16` on `312.8M` elements **[M]`, inside `FORMULA_ATOL = 1e-12`), while explicit
     `__dmul_rn` / `__dadd_rn` yields `0` bit mismatches (`[M]`) if strict IEEE-754 non-contracted
     parity with `-mno-fma` x86 builds is desired (note that `-O3 -march=native` host compilers may
     themselves contract `double` FMAs!).
   - Widening vertex differences $\text{double}(F_{v_m,c}) - \text{double}(F_{v_0,c})$ in Op 9 is
     likewise exact whenever the two `float32` exponents differ by $\le 29$, preserving unit
     differences across $2^{24}$ (`(2^24 - (-1)) - 2^24 == 1`, `test_interpolation_vjp_cpu.py:206-209`)
     that vanish in `float32` **[V, I]**.
3. **Local and cross-block accumulation:**
   - **Conflict between accepted ADRs (flagged for owner decision D1):**
     - **ADR 0005** ("Reproducibility") and **ADR 0010 D3** specify *"float32 inside a block,
       float64 across blocks"* for `float32` scatters **[V]**.
     - **ADR 0015** ("Arithmetic and validity") specifies *"widen operands to double before products,
       differences, normal scaling and sums"* and ships Phase 2B/2C tests (`test_interpolation_vjp_cpu.py:197-205`,
       `test_interpolation_geometry_cpu.py:196-205`) asserting `(1 + eps)*(1 + eps) - (1 + 2*eps) ==
       eps*eps` ($2^{-46}$) **[V]**.
     - If two samples in the **same warp** hit the same simplex/vertex (`ids = [0, 0]`, lanes 0 and 1!)
       and sum in `float32` inside the warp (`WarpOwner_FP32Local_FP64Global`), `(1 + eps)^2` rounds
       to `1 + 2*eps` in `float32` **before** leaving lane 0, yielding **`0.0` instead of `eps*eps`**
       (`100%` relative error on the survived remainder!) **[I, analytical]**. Furthermore, on
       `sm_120`, `Direct_FP64_Global` is **faster** than `WarpOwner_FP32Local_FP64Global` on both Op 8
       (`34.63` vs `95.58 ms`) and Op 10 (`4.91` vs `5.54 ms`) **[M]**!
4. **Intermediate rounding at op boundaries vs fused composition:**
   Because Ops 9, 10, and 11 are independently callable in `T`, calling them sequentially in `float32`
   rounds `grad_bary` (`(*G, D)`) to `float32` after Op 9 and `moments` (`(S, D+1, D)`) to `float32`
   after Op 10 — matching the CPU contract (`ADR 0015`, `test_interpolation_geometry_cpu.py:38-44`,
   where the `float64` reference for Op 10 takes the `float32` `grad_bary` widened to `float64`, and
   Op 11 takes the `float32` `moments` widened to `float64`) **[V]**.
5. **Final cast:** `Temporary<double>` accumulators are cast once to `float32` at the end of Ops 8,
   10, and 11 (`static_cast<float>(sums[k])`, round-to-nearest-even), writing every output element
   exactly once **[V, I]**.

#### 3.2 Per-op error bounds and proposed accuracy checks

Let $u_{64} = 2^{-53} \approx 1.11 \times 10^{-16}$, $u_{32} = 2^{-24} \approx 5.96 \times 10^{-8}$,
and $\gamma_k^{(64)} = \frac{k u_{64}}{1 - k u_{64}}$ (Higham [9]). For an output entry accumulating
$n$ widened terms $x_1, \dots, x_n \in \mathbb{R}$ in arbitrary atomic order in `double` before a
final cast $\text{fl}_{32}(\hat{S})$ (or identity in `float64`), the worst-case deterministic bound on
the `double` sum $\hat{S}$ relative to the exact real sum $S = \sum_{r=1}^n x_r$ (where each $x_r$ has
individual rounding error $|\delta_r| \le c_r u_{64} |x_r|$, with $c_r = 0$ for widened `float32`
products in Ops 8 and 10!) is **[I, analytical]**:
$$|\hat{S} - S| \le \gamma_{n - 1 + c}^{(64)} \sum_{r=1}^n |x_r|.$$

Even at the adult atlas's worst-case vertex fan-in ($n \approx 80,000$), $\gamma_{80,000}^{(64)}
\approx 8.88 \times 10^{-12} \ll u_{32} = 5.96 \times 10^{-8}$ **[I, analytical]**. Consequently:

| Category | Operations | Proposed Phase 3 check (leave final numeric thresholds for owner approval, D5) |
|---|---|---|
| **1. Exact bitwise invariants (`0` ulp)** | All ops 7–11 (`f32` & `f64`) | Unowned samples (`owner == -1`) → `+0.0`; empty sample/simplex scatter outputs → `+0.0`; unused vertices → `+0.0`; skipped simplices (even with poisoned `INT64_MAX` `normals` and `NaN` `bary_scale`/`moments`) → `+0.0`; entirely zero upstream vector (`[0.0, -0.0]`) masks `NaN`/`Inf` in `bary`/`values`/`inverse` → `+0.0`; mixed zero/nonzero upstream (`[0.0, 1.0]`) with `Inf`/`NaN` data → `NaN`; power-of-two & `(1+eps)^2` widening cases (`eps*eps`, `2^24 + 1 - 2^24 == 1`); failed calls leave poisoned `out=` untouched **[V, I]**. |
| **2. Deterministic per-sample ops** | Op 7 (`interpolate`), Op 9 (`interpolate_vjp_bary`) | **`0` ulp run-to-run spread** across repeated GPU launches (including `SubWarpCoop` fixed power-of-two trees). **`f32` Op 7:** exact `assert_array_equal` against CPU `tetvox.interpolate` (`0` mismatches verified on `312.8M` atlas values **[M]**). **`f32` Op 9:** $\le 1\text{ ulp}_{32}$ vs CPU (`0` mismatches on `21.3M` atlas outputs **[M]**). **`f64` Op 7 & Op 9:** $|y_{\text{cuda}} - y_{\text{ref}}| \le \gamma_{D+2}^{(64)} \sum |t_j|$ (or `FORMULA_ATOL = 1e-12` + `rtol = 1e-13`; `0` mismatches if `__dmul_rn`/`__dadd_rn` used in Op 7) **[M, I]**. |
| **3. Atomic `double`-accumulated scatters** | Op 8 (`vjp_values`), Op 10 (`moments`), Op 11 (`vertex_grad`) | **Elementwise Higham magnitude bound** against widened `float64` reference $S$ with non-negative absolute sum $A = \sum |x_r|$: for `f64`, $|\hat{S} - S| \le \max(\text{atol}_{64},\, k \cdot n u_{64} A)$; for `f32`, $|\text{fl}_{32}(\hat{S}) - \text{fl}_{32}(S)| \le \frac{1}{2}\text{ulp}_{32}(S) + \text{ulp}_{32}(S + k \cdot n u_{64} A)$ (catches single-ulp midpoint straddling under $10^4\times$ cancellation while requiring exact `0–1 ulp` agreement on uncancelled entries) **[I, analytical]**. |
| **4. Aggregate vector & sparsity guards (`gsplat`)** | Ops 8, 9, 10, 11 | Upfront `isfinite` assertion on finite tests; `assert_grad_sparsity` per-row $L_1$ ratio ($\min(\|g\|_1, \|g_{\text{ref}}\|_1) / \max(\|g\|_1, \|g_{\text{ref}}\|_1) \ge 1 - 10^{-5}$ above noise floor, catching dropped atomics near zero that hide inside `atol`!); `rel_l2`, `cosine`, and `signed_bias` (`gsplat/_helper.py:348-596`) **[V, I]** [1]. |
| **5. Run-to-run concurrency spread** | Ops 8, 10, 11 | Launch 20 repetitions on identical inputs (including `FAN_IN = 8,192` cancellation); record `max_spread = max_r y^(r) - min_r y^(r)`: verify `0` spread on Ops 7 & 9 and `max_spread` within $\le 2 \gamma_n^{(64)} A$ (in `f64`) or $\le 1\text{ ulp}_{32}$ (on uncancelled `f32` atlas gradients) **[I]**. |

---

### 4. CUDA execution path, validation, stream safety, and Phase 4 boundary (Sub-question 3)

#### 4.1 End-to-end trace through C++, nanobind, and Python

To match `ADR 0007`, `ADR 0008`, `ADR 0012`, `ADR 0014`, and `ADR 0015` without duplicating host/device
logic:

1. **Public C++ API (`csrc/include/tetvox/cuda.hpp`) and implementation (`csrc/src/interpolation_cuda.cu`):**
   - Add the five declarations (`interpolate`, `interpolate_vjp_values`, `interpolate_vjp_bary`,
     `simplex_moments`, `vertex_grad`) to `namespace tetvox::cuda` in `csrc/include/tetvox/cuda.hpp`,
     mirroring `csrc/include/tetvox/cpu.hpp:51-91` parameter-for-parameter with `, cudaStream_t stream = 0`
     appended **[V, I]**.
   - Move the backend-neutral host checks `check_size<V>(rows, cols)`, `ChannelStrides`, and
     `check_interpolation_counts` out of `interpolation_cpu.cpp`'s anonymous namespace into
     `csrc/src/common.hpp` so CPU and CUDA throw identical `std::invalid_argument` messages on negative
     counts, invalid `ChannelLayout`, `num_simplices ∉ [0, 2^31 - 1]`, `setup.num_simplices !=
     connectivity.num_simplices`, and `PTRDIFF_MAX` byte-size overflows (including `check_size<double>(N, C)`
     in Op 8, `check_size<double>(S, (D+1)*D)` in Op 10, and `check_size<double>(N, D)` in Op 11!) **[V, I]**.
   - Factor `any_invalid` and `ValidVertexIndex` from `cuda.cu:22-56` into `csrc/src/cuda_common.cuh`
     and add a fused two-predicate helper `check_two_ranges(n0, pred0, msg0, n1, pred1, msg1, stream)`:
     allocate **one** `Temporary<int>(2, stream)`, `fill_bytes` 8 bytes to `0`, queue `FlagInvalid` for
     `pred0` (`&flags[0]`, if `n0 > 0`) and `pred1` (`&flags[1]`, if `n1 > 0`) back-to-back on `stream`,
     and perform **one** `read_back` (`8` bytes + `cudaStreamSynchronize(stream)`), checking `flags[0]`
     (`bad_simplex_index_message`) before `flags[1]` (`bad_owner_message`) **[I]**. If `n0 == 0 &&
     n1 == 0`, return immediately with **zero** allocations or stream syncs **[I]**.
2. **Synchronisation and CUDA graph capture contract across all five ops:**
   - Because `simplices`, `simplex_id`, and `setup.status` live in **device memory**, checking them
     before writing `out` **requires synchronising `stream`** whenever the checked array is non-empty:
     - **Op 7 (`interpolate`), Op 8 (`interpolate_vjp_values`), Op 9 (`interpolate_vjp_bary`):**
       synchronise `stream` once whenever `S > 0 || M > 0` (`ValidVertexIndex` on `S*(D+1)`,
       `ValidOwner` `owner ∈ [-1, S)` on `M`; measured `~0.24 ms` on `M = 7.11M` **[M]**).
     - **Op 10 (`simplex_moments`):** synchronise `stream` once whenever `M > 0`
       (`ValidOwnerAndStatus`: `owner ∈ [-1, S)` and `owner == -1 || status[owner] == ok`, rejecting
       skipped owners even when `grad_bary == 0`; measured `0.267 ms` **[M]**). Asynchronous when `M == 0`!
     - **Op 11 (`vertex_grad`):** synchronise `stream` once whenever `S > 0` (`ValidVertexIndex` on
       `S*(D+1)` across **all** rows including skipped rows, matching `test_interpolation_geometry_cpu.py:227-231`
       **[V]**; `< 0.15 ms` **[M]**). Asynchronous when `S == 0`!
   - **CUDA graph capture consequence:** Just as `ADR 0012` documents for `setup_simplices`,
     `count_skipped`, and `barycentrics` (`ADR 0012:80-89`), `cudaMemcpyAsync` + `cudaStreamSynchronize`
     (and `cudaMallocAsync` under certain capture modes; note also PyTorch 2.12 rejects graph capture on
     blocking default streams, `warp/tests/interop/test_torch.py:1199-1203` **[V]** [2]) **cannot be
     captured inside a CUDA graph** when `S > 0` or `M > 0` **[V, I]**. Factoring each op in
     `interpolation_cuda.cu` into `(a)` host + device validation and `(b)` an internal
     `detail::*_unchecked(...)` launcher keeps public validation 100% airtight today while making a
     future pre-validated / graph-capturable fast path (`R5 B`) a one-line wrapper **[I]**.
3. **Zeroing, empty/`C = 0` short-circuits, scratch lifetime, and `max_blocks`:**
   - **Validate first, then short-circuit before allocating scratch:** On `C == 0` or `N == 0` or
     `M == 0` or `S == 0`, all host checks and non-empty device index checks run **first** (so invalid
     `simplices` with `M = 0` or `C = 0` still throws before zeroing `out`, `test_interpolation_vjp_cpu.py:164-170, 244-260` **[V]**). Only after validation passes:
     - `Op 7`: if `M == 0 || C == 0`, return.
     - `Op 8`: if `N * C == 0`, return; if `M == 0`, `fill_bytes(grad_values, N * C, zero_byte, stream)` and return (no `Temporary<double>` allocated!).
     - `Op 9`: if `M == 0`, return; if `C == 0`, `fill_bytes(grad_bary, M * D, zero_byte, stream)` and return.
     - `Op 10`: if `S == 0`, return; if `M == 0`, `fill_bytes(moments, S * (D+1) * D, zero_byte, stream)` and return (no `Temporary<double>` allocated!).
     - `Op 11`: if `N == 0`, return; if `S == 0`, `fill_bytes(grad_positions, N * D, zero_byte, stream)` and return (no `Temporary<double>` allocated!).
   - **`Temporary<double>` lifetime and pool threshold (`ADR 0012`):** For `float32` scatters (Ops 8,
     10, 11) with non-empty inputs and outputs, `Temporary<double> sums(size, stream)` allocates via
     `cudaMallocAsync`, zeroes via `fill_bytes`, runs the scatter kernel, runs the `double → float`
     cast kernel into `out`, and queues `cudaFreeAsync(data_, stream)` in its destructor — all strictly
     ordered on `stream` before returning to the caller **[V]**. Because the preceding validation
     pre-pass synchronised `stream`, a default CUDA memory pool with `releaseThreshold == 0` releases
     physical backing pages at that sync, adding **`~0.099 ms`** host remap time to the `32.54 MiB`
     `cudaMallocAsync` vs **`0.005 ms`** when `releaseThreshold > 0` **[M]** (consistent with
     `rasteriser-cuda.md:107-115` **[V]**). Per `ADR 0012`, `tetvox` must **not** mutate process-global
     pool attributes (`cudaMemPoolAttrReleaseThreshold`) behind the caller's back **[V]**; document the
     `0.10 ms` host cost and let benchmark/application callers configure pool thresholds if desired.
   - **1D launch grid limit (`max_blocks = 2^31 - 1`):** `detail::for_each` (`cuda_common.cuh:53-63`)
     launches `1 + (n - 1) / 128` blocks (`≤ 2.748 × 10^{11}` items) **[V]**. Even for `Op 8`'s
     `(sample, channel)` indexing (`n = M * C`), `2.748 × 10^{11}` `float32` elements equals `1.10 TB`
     (`> 130×` GPU VRAM); using a 1D grid-stride loop `blocks = min(max_blocks, 1 + (n - 1) / 128)`
     inside `Op 8` removes even that theoretical ceiling at zero cost **[I]**.
   - **Disjoint output aliasing:** Like `cpu.hpp:54, 61, 79` and `cuda.hpp`, `out` must be disjoint
     from all inputs **[V]**. Because `Op 8` (`float64`), `Op 10` (`float64`), and `Op 11` (`float64`)
     zero `out` via `cudaMemsetAsync` *before* reading inputs, passing an input buffer (or overlapping
     slice) as `out` would zero the input before reading it! We recommend adding a cheap `O(1)` host
     half-open byte-interval overlap check `[out_bytes_begin, out_bytes_end)` against each input pointer
     in C++ (`check_disjoint`) when `out_size > 0 && in_size > 0`, throwing `std::invalid_argument("out
     aliases an input")` on both CPU and CUDA (see Decision D4) **[I]**.
4. **Bindings (`csrc/bindings/module.cpp`) and Python wrappers (`src/tetvox/interpolation.py`):**
   - In `module.cpp:397-524, 552-557`, refactor `bind_interpolation<T>` into `bind_interpolation<T,
     Backend>` invoked inside `bind_backend<Cpu>(m)` and `bind_backend<Cuda>(m)` **[V, I]**. Wrap every
     op body in `typename Backend::Scope scope(...all array args including out...); ... scope.restore();`
     so multi-GPU mismatches throw `ValueError("the arrays are on different CUDA devices")` and
     `DeviceScope` sets and restores the active CUDA device without creating a primary context on unused
     GPUs (`ADR 0012`) **[V]**.
   - In `src/tetvox/interpolation.py:38-48, 84-97, 135-156, 193-208, 264-276, 310-325`:
     1. Replace `_require_cpu(op, *inputs)` with `_check_same_device(*inputs)` inspecting
        `__dlpack_device__()` / `tensor.device` without exporting DLPack capsules — rejecting mixed
        CPU/CUDA or `cuda:0`/`cuda:1` inputs **before** `_empty(...)` allocates a `1.165–2.331 GiB`
        dense field **[I]**.
     2. Call `_prepare_outputs(stream, out)` immediately after `out = _empty(...)` whenever `out is
        None` (matching `src/tetvox/raster.py:244, 275, 299, 328, 350` **[V]**), ordering writes on an
        explicit `stream` after PyTorch's `allocation_stream` (`wait_stream`) and protecting `out` from
        premature caching-allocator recycling (`out.record_stream(writer)`) **[V]**.

---

#### 4.2 Phase 4 PyTorch autograd constraints that affect Phase 3 design now

Keeping C++ and `tetvox._core` 100% independent of `libtorch` (`ADR 0001`, `ADR 0012`), six PyTorch
constraints directly inform Phase 3A–3D (deferring `autograd.Function` vs `torch.library.custom_op`,
`torch.compile`, `gradcheck`, `vmap`, and higher-order derivatives to Phase 4):

1. **Detached DLPack boundary (`_reject_grad` stays untouched in Phase 3):** Low-level `tetvox.*` ops
   must continue calling `_reject_grad` on all inputs and `out=` (`raster.py:188-197`) **[V]**. Phase 4
   autograd wrappers will `.detach()` saved and incoming tensors at the Python autograd layer before
   calling `tetvox.*` (matching `warp/_src/torch.py:265-285` **[V]** [2]).
2. **Selective gradient computation (`ctx.needs_input_grad` / `output_mask`):** Both `pytorch`
   (`GridSampler.cpp:332-339`, `GridSampler.cu:1131-1137`) and `gsplat` (`test_torchutils.cpp:224-260`,
   `set_materialize_grads(false)`) skip allocating and scattering unused input gradients **[V]** [1, 4].
   Keeping Ops 8, 9, 10, and 11 **independently callable** in Phase 3 means Phase 4 backward naturally
   skips Op 8 (`34.6 ms` + `18.3 MiB` scratch) during moving-mesh registration (`values.requires_grad
   == False`), and skips Ops 9–11 (`41.4 ms` + `81.4 MiB` `grad_bary` + `15.5 MiB` `moments` + `31.0 MiB`
   scratch) during fixed-mesh value fitting (`positions.requires_grad == False`) **[I]**.
3. **Saved-tensor VRAM footprint and mutation detection on an 8 GiB GPU:** Forward differentiable
   interpolation needs to save `(simplex_id, bary, simplices, values, setup)` — **only `192.4 MiB` in
   `float32` (`346.6 MiB` in `float64`)** on the adult atlas — and **never** needs to save the
   `1.165 GiB` (`f32`) / `2.331 GiB` (`f64`) output `field` **[I, analytical]**! Phase 3 ops must never
   mutate their inputs in-place, and Phase 4 wrappers should save tensors via PyTorch's saved-tensor
   mechanism (`_version` counter checks, tested in `warp/tests/interop/test_torch.py:526-590` **[V]** [2])
   so in-place caller mutation between forward and backward raises cleanly instead of silently reading
   corrupted geometry.
4. **Strided upstream gradients vs C-contiguous native inputs:** PyTorch autograd frequently delivers
   non-contiguous `grad_output` views (e.g. `.transpose`, `.expand` zero-stride broadcasts from scalar
   `.sum()`, sliced channels, or `set_materialize_grads(False)`; `nvdiffrast` calls `dy.contiguous()`
   at `torch_interpolate.cpp:197` **[V]** [5], and `warp` tests non-contiguous/zero-stride Torch views
   at `test_torch.py:592-630` **[V]** [2]). Phase 3 C++ and nanobind bindings should **keep
   strict `nb::c_contig` + `noconvert()`** (`ADR 0008`, `ADR 0012`), leaving `.contiguous()` materialisation
   of strided upstream `grad_output` strictly to the Phase 4 PyTorch autograd wrapper **[I]**.
5. **Stream ordering and caching-allocator lifetime on non-default streams:** When a Phase 4 backward
   pass executes on PyTorch's current backward stream (which may differ from forward if user streams are
   active), every input tensor read asynchronously by a Phase 3 CUDA kernel must either run on
   `torch.cuda.current_stream(device)` (the default of `_stream(like, None)`, `raster.py:152-161` **[V]**)
   or have `tensor.record_stream(stream)` called by the caller/autograd wrapper so PyTorch's caching
   allocator does not recycle `grad_field` or saved tensors before the kernel finishes **[V, I]**.
6. **CUDA graph capture awareness:** Because Phase 3 public ops synchronise `stream` for device index
   validation (§4.1), a Phase 4 autograd op calling the validating public API will raise
   `cudaErrorStreamCaptureUnsupported` under `torch.cuda.CUDAGraph` capture (just as `setup_simplices`
   does today). Factoring `detail::*_unchecked` in Phase 3 avoids any kernel rewrite if Phase 4/5 adds
   an opt-in graph-safe mode **[I]**.

---

### 5. Phase 3D verification, analytical memory/traffic models, and profiling plan (Sub-question 4)

#### 5.1 Verification matrix: closing gaps in current `tetvox` tests using `gsplat` and `warp`

Inspecting `gsplat/_helper.py:348-853`, `gsplat/tests/cpp/{test_raster_eval3d,test_torchutils}.cpp` [1],
and `warp/tests/interop/test_torch.py:526-1300` [2] against `tests/test_interpolation_*_cpu.py` and
`tests/test_raster_cuda.py` identifies eight concrete test additions for Phase 3A–3D **[V, I]**:

1. **Per-row sparsity guard (`gsplat/_helper.py:348-431`, `assert_grad_sparsity`):** Scalar `allclose`
   with `atol = 1e-6` (`FLOAT32_ATOL` in `test_interpolation_vjp_cpu.py:21` **[V]**) cannot detect a
   dropped atomic or skipped boundary vertex whose true gradient magnitude is `5e-7`! Comparing per-row
   $L_1$ norms (`grad_values[v]`, `moments[s]`, `grad_positions[v]`) with `min(a, e) / max(a, e) >=
   min_ratio` above a tiny `zero_floor` (`1e-12` in `f32`, `1e-24` in `f64`) immediately catches
   missing corner/channel updates **[V, I]**.
2. **Aggregate vector error guards + upfront `isfinite` (`gsplat/_helper.py:439-596`):** Complement
   elementwise Higham bounds with `rel_l2`, `cosine`, and `signed_bias` ($\sum (g - g_{\text{ref}}) /
   \sum |g_{\text{ref}}|$) computed in `float64` after `np.all(np.isfinite(got))`. Signed bias catches
   systematic truncation or asymmetric rounding drift across millions of samples that cancels out in
   local checks **[V, I]**.
3. **Interior vs boundary-flip band separation for finite-difference moving-mesh checks
   (`gsplat/_helper.py:604-853`, `assert_close_with_boundary_band`):** Finite differences of a rasterised
   loss with respect to vertex `positions` fail at step sizes $\delta$ where voxel ownership flips across
   simplex faces (and under `snap_bits` quantisation!). Testing fixed-ownership continuous derivatives
   on interior samples or step sizes smaller than the face-to-voxel distance (at `snap_bits = 24` or
   float64 unsnapped reference) while tracking ownership-flip counts separately (as in Phase 2D) avoids
   brittle finite-difference false positives **[V, I]**.
4. **C++ direct buffer-padding / early-exit / poison tests (`gsplat/tests/cpp/test_raster_eval3d.cpp`):**
   Pre-fill `out=` with `0x5A` or `NaN` (`k3_launchers.cu:68` **[V]**) on both passing calls (verifying
   every unowned sample, unused vertex, and skipped simplex is overwritten with `+0.0`) and **failing**
   calls (`bad_owner ∈ {-2, S}`, `skipped_owner` in Op 10 even with `grad_bary == 0`, `bad_vertex ∈
   {-1, N}` even on a skipped simplex row or with `M = 0` or `C = 0`), asserting `out=` retains its
   exact sentinel bytes **[V, I]**.
5. **High fan-in (`131,072 → 1`), cancellation (`CANCELLATION_SCALE = 1e4`), and 20-launch spread:**
   Port `test_cancellation_and_high_fan_in` (`M = 8,192 → 1` and `M = 1, C = 8,192`) plus a multi-block
   `131,072 → 1` simplex/vertex test to CUDA, and run 20 back-to-back launches checking run-to-run
   `max_spread` (`== 0` for Ops 7 & 9; bounded for Ops 8, 10, 11) **[I]**.
6. **Non-finite masking and poisoned skipped records on CUDA:** Port `test_nonfinite_masking`
   (`test_interpolation_vjp_cpu.py:214-231`), `test_geometry_nonfinite_masking` (`:235-250`), and
   `test_poisoned_skipped_records` (`:209-232`) verbatim to CUDA — specifically testing `bary = [inf]`
   with `u = [0, 1]` vs `u = [0, -0.0]` so the `SampleChannel_FP64` `u == 0 && !isfinite(pi_0)` path is
   exercised on device **[V, I]**.
7. **Non-default stream ordering, cross-stream `out=` reuse, multi-GPU (`DeviceScope`), and Compute
   Sanitizer stream-race checks (`warp/tests/interop/test_torch.py:920-1062`):**
   - Execute Ops 7–11 on an explicit non-default `torch.cuda.Stream()` while `current_stream` holds
     pending allocator traffic (exercising `_prepare_outputs` and `Temporary<double>` stream-ordered
     `cudaMallocAsync`/`cudaFreeAsync`) **[V, I]**.
   - Run `compute-sanitizer --tool racecheck` and `--tool synccheck` (and `memcheck --track-stream-ordered-races
     all`, `warp` `:1025` **[V]** [2]) on the Phase 3 CUDA test binary/pytest subset.
   - When `tetvox.device_count() >= 2`, verify cross-device array rejection (`ValueError` before
     output allocation!) and non-zero active-device restoration (`DeviceScope`, `test_raster_cuda.py`) **[V, I]**.
8. **End-to-end `SquaredError` and `SamsegDataTerm` gradient parity CPU vs CUDA:** Evaluate full
   forward + explicit backward chains (`interpolate → SquaredError / SamsegDataTerm → vjp_values` and
   `→ vjp_bary → simplex_moments → vertex_grad`) on both 2D jittered Kuhn meshes and the full
   `181 × 217 × 181 × 44` adult atlas in `float32` and `float64`, comparing CUDA gradients directly
   against CPU `tetvox` gradients **[V, I]**.

---

#### 5.2 Separate baselines and analytical per-op traffic, compute, atomic, and VRAM models

**Two separate baselines (do not conflate CPU pilot wall times with GPU kernel times) **[V]**:**
- **Baseline 1 — CUDA rasteriser timings on this exact `sm_120` GPU (`docs/knowledge/rasteriser-cuda.md:97-116`,
  `181 × 217 × 181` adult atlas, Python with `out=`, median CUDA event / host return):**
  `setup_simplices`: `0.541 ms` (`f32`) / `0.537 ms` (`f64`), host `0.154 ms` (waits for `ValidVertexIndex`);
  `count_skipped`: `0.100 ms`, host `0.105 ms`; `rasterize`: `5.279 ms` (`f32`) / `7.082 ms` (`f64`),
  host `0.143 ms`; combined `setup_simplices + rasterize`: `5.484 ms` (`f32`) / `8.287 ms` (`f64`) **[V]**.
- **Baseline 2 — Phase 2D 14-core CPU pilot at `a6a04a4` (`docs/knowledge/snapping-and-interpolation-error.md:107-170`,
  `181 × 217 × 181 × 44` `float32`, pre-allocated `out=`, median / p95 over 10 steps):**
  - *Fixed-mesh value step (`1764–2160 ms`, `2.52 GiB` buffers, `2.59 GiB` peak RSS):*
    `interpolate` `76.1–76.5 ms`, `SquaredError` `377–585 ms`, **`interpolate_vjp_values`
    `1303–1476 ms` (72% of step!)**, `GD update` `2.3–3.5 ms` **[V]**.
  - *Moving-mesh position step (`525–757 ms`, `2.61 GiB` buffers, `2.68 GiB` peak RSS):*
    `setup_simplices` `4.2–8.5 ms`, `count_skipped` `0.3–0.5 ms`, `rasterize` `21.7–24.5 ms`,
    `interpolate` `52.6–57.0 ms`, **`SquaredError` `334–458 ms` (62% of step!)**,
    `interpolate_vjp_bary` `54.8–98.5 ms`, `simplex_moments` `45.2–90.8 ms`, `vertex_grad` `6.1–8.7 ms`,
    `GD update` `0.3–0.4 ms` **[V]**.

**Analytical per-op model on `181 × 217 × 181` adult atlas (`M = 7,109,137`, `M_own = 6,998,400`,
`N = 54,598`, `T = 338,993`, `D = 3`) **[I, analytical estimate]**:**

Assumptions: *Logical min read (`minR`)* assumes `simplices` (`5.17 MiB`) and `values` (`1.67–18.33 MiB`)
are read once from DRAM and served from the `32 MiB` L2 cache across reuse; *Uncached gather read
(`maxR`)* assumes zero cross-sample cache reuse on `simplices` and `values` (every owned sample pulls
`4` indices and `4·C` values); *Validation pre-pass* reads `simplices` (`5.17 MiB`) and/or `ids`
(`27.12 MiB`, + `status` `0.32 MiB` in Op 10) once before the main kernel. Measured DRAM traffic via
Nsight Compute (`dram__bytes_read.sum`, `dram__bytes_write.sum`) will lie between `minR` and `maxR`
and includes L2 evictions of `Temporary<double>` RMW traffic **[I, analytical estimate]**:

| Dtype & `C` | Op | Logical `minR` → `maxR` (MiB) | Logical write `W` (MiB) | `Temporary<double>` scratch (MiB) | Arithmetic FLOPs | Global `double` atomics (direct / warp-owner) | R6 isolated kernel `[M]` (`C-order`, no val pre-pass) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`f32`, `C = 8`** | 7. `interpolate` | 114.0 → 1,068.3 | 217.0 | 0 | 0.413 G (`0.39G f64`) | 0 | `5.78 ms` |
| *(field = `0.212 GiB`)* | 8. `vjp_values` | 329.3 → 431.0 | 1.67 | 3.33 | 0.469 G (`0.45G f64`) | 223.9M / 104.1M | `6.78 ms` |
| | 9. `vjp_bary` | 250.9 → 1,205.2 | 81.36 | 0 | 0.504 G (`0.50G f64`) | 0 | `6.72 ms` |
| | 10. `moments` | 187.3 | 15.52 | 31.04 | 0.189 G (`0.17G f64`) | 83.98M / 39.03M | `4.91 ms` |
| | 11. `vertex_grad` | 53.34 | 0.62 | 1.25 | 27.46 M (`27.5M f64`) | 4.07M | `0.42 ms` |
| **`f32`, `C = 16`** | 7. `interpolate` | 115.7 → 1,922.6 | 433.9 | 0 | 0.805 G (`0.78G f64`) | 0 | `12.20 ms` |
| *(field = `0.424 GiB`)* | 8. `vjp_values` | 546.3 → 647.9 | 3.33 | 6.66 | 0.917 G (`0.90G f64`) | 447.9M / 208.1M | `14.52 ms` |
| | 9. `vjp_bary` | 469.5 → 2,276.4 | 81.36 | 0 | 1.008 G (`1.01G f64`) | 0 | `13.01 ms` |
| | 10–11. *(independent of `C`)* | 240.6 | 16.14 | max 31.04 | 0.216 G | 88.05M | `5.33 ms` |
| **`f32`, `C = 44`** | 7. `interpolate` | 121.5 → 4,912.6 | 1,193.2 | 0 | 2.177 G (`2.16G f64`) | 0 | `31.59–33.32 ms` |
| *(field = `1.165 GiB`)* | 8. `vjp_values` | 1,305.6 → 1,407.2 | 9.16 | 18.33 | 2.484 G (`2.46G f64`) | 1,231.7M / 572.4M | `34.63 ms` |
| | 9. `vjp_bary` | 1,234.7 → 6,025.8 | 81.36 | 0 | 2.771 G (`2.77G f64`) | 0 | `36.02 ms` |
| | 10. `moments` | 187.3 | 15.52 | 31.04 | 0.189 G (`0.17G f64`) | 83.98M / 39.03M | `4.91 ms` |
| | 11. `vertex_grad` | 53.34 | 0.62 | 1.25 | 27.46 M (`27.5M f64`) | 4.07M | `0.42 ms` |
| **`f64`, `C = 44`** | 7. `interpolate` | 210.8 → 9,691.4 | 2,386.5 | 0 | 2.177 G | 0 | `20.95 ms` |
| *(field = `2.331 GiB`)* | 8. `vjp_values` | 2,579.0 → 2,680.6 | 18.33 | 0 | 2.484 G | 1,231.7M / 572.4M | *(no cast/scratch)* |
| | 9. `vjp_bary` | 2,437.1 → 11,917.7 | 162.72 | 0 | 2.771 G | 0 | — |
| | 10–11. *(moments + vgrad)* | 417.7 | 32.29 | 0 | 0.216 G | 88.05M | — |

**Peak live VRAM budgets on the `8,080 MiB` (`7.89 GiB`) laptop GPU **[I, analytical estimate]**:**

| Workflow (`181×217×181`, pre-allocated `out=` + peak `Temporary<double>`) | `f32, C=8` | `f32, C=16` | `f32, C=44` | `f64, C=8` | `f64, C=16` | `f64, C=44` |
|---|---:|---:|---:|---:|---:|---:|
| **Fixed-mesh value fitting** (broadcast target / + dense `C`-ch target) | `0.604` / `0.816 GiB` | `1.034` / `1.458 GiB` | **`2.540` / `3.705 GiB`** | `1.114` / `1.538 GiB` | `1.968` / `2.816 GiB` | **`4.957` / `7.288 GiB`** |
| **Moving-mesh position fitting** (broadcast target / + dense `C`-ch target) | `0.725` / `0.937 GiB` | `1.150` / `1.574 GiB` | **`2.639` / `3.804 GiB`** | `1.301` / `1.725 GiB` | `2.152` / `3.000 GiB` | **`5.130` / `7.460 GiB`** |
| **Joint value + position fitting** (broadcast target) | `0.726 GiB` | `1.153 GiB` | **`2.648 GiB`** | `1.305 GiB` | `2.159 GiB` | **`5.148 GiB`** |

**Structural separation of fixed-mesh scatter vs moving-mesh field + cost (and implications for sparse
values, compaction, and Phase 5/6 fusion) **[M, I]**:**
1. **Fixed-mesh value scatter (`Op 8`):** Dominated on CPU (`1303–1476 ms`) by OpenMP `double` atomic
   contention across 14 cores. The GPU run (`34.63 ms` at `C = 44`) has up to **1.232 billion
   FP64 atomic updates** before skips (§2.3) and a `1.165 GiB` `grad_field`
   **[M, I]**. Notice that in SAMSEG, each tetrahedron has only a small subset of non-zero tissue
   priors (`~4–8` non-zero classes out of `44`, `docs/knowledge/atlas-format.md`)! Both sparse class
   tables and class compaction (`C = 44 → 8..16`, reducing `Op 8` from `34.63 ms` to `6.78–14.52 ms`
   and cutting field VRAM from `1.165 GiB` to `0.21–0.42 GiB` **[M, I]**) shrink `Op 8` linearly in `C`.
2. **Moving-mesh field + cost + geometry (`Ops 7, Cost, 9, 10, 11`):**
   - Geometry-only backward (`Op 10 + Op 11`) is **independent of `C`** and already tiny (`4.91 + 0.42 =
     5.33 ms`, comparable to `setup_simplices + rasterize` at `5.48 ms`!) **[M, V]**.
   - What scales with `C` in moving-mesh registration is **materialising the `1.165 GiB` dense `field`
     (`Op 7`, `31.6 ms`), evaluating the voxelwise cost + `1.165 GiB` `grad_field` (`~8–15 ms` for
     elementwise GPU Torch ops moving `2.33–3.50 GiB` at `325 GB/s` **[I, analytical estimate]**), and
     reducing `grad_field` back down to `81.4 MiB` `grad_bary` (`Op 9`, `36.0 ms`)**!
   - Thus **`Op 7 + Cost + Op 9` accounts for `> 80%` of a moving-mesh `C = 44` GPU step and `2.33 GiB`
     of transient dense tensors** (`field` + `grad_field`), even though real SAMSEG observations are a
     1-to-3-channel MRI volume (`27–81 MiB`) **[M, I]**! That confirms `R2` and `R5`'s core hypothesis:
     future Phase 6 / R5 fusion of `interpolate + SamsegDataTerm + vjp_bary` per voxel eliminates
     **both `1.165 GiB` dense buffers (`2.33 GiB` saved!)** while keeping Phase 3's modular 5-op CUDA
     baseline clean and general today **[I, hypothesis]**.
   - Note also on the 8 GiB development GPU: in `float64` at `C = 44`, `Fixed`/`Moving` with a
     **dense 44-channel observation** (`7.29–7.46 GiB`) leaves `< 0.5 GiB` headroom for CUDA context +
     PyTorch allocator blocks **[I, analytical]**. Phase 3D `C = 44` benchmarks should therefore use
     pre-allocated `out=` buffers, a broadcast or 1-channel target (or `float32` for dense 44-channel
     targets, testing `float64` full-atlas steps with broadcast targets or `C ∈ {8, 16}` dense targets)
     and reuse `field` storage for `upstream` in explicit-gradient loops if needed **[I]**.

---

#### 5.3 Phase 3D synthetic & atlas experimental and Nsight Compute profiling protocol

1. **Synthetic 2D registration parity check (`64 × 64` grid, `8 × 8` jittered Kuhn triangles, `C = 2`):**
   - Replicate `scratch/phase2d_optim_pilot.py:49-134` on CUDA using detached Torch CUDA tensors (`out=`
     pre-allocated) across all 8 combinations: `{SquaredError, SamsegDataTerm} × {GD, Adam} × {κ = 0.0,
     0.5}` for 100 steps (`float64` and `float32`) **[V, I]**.
   - Assert identical rejected-trial counts, halving counts, stationary-snap step counts, ownership
     flips, and final losses against CPU (`float64` to `< 1e-12`, `float32` tracked step-by-step) **[I]**.
2. **3D adult-atlas optimisation & timing suite (`181 × 217 × 181`, `N = 54,598`, `T = 338,993`):**
   - Run **fixed-mesh value GD** and **moving-mesh interior-vertex GD** separately for `C ∈ {8, 16, 44}`
     in `float32` (and `C ∈ {8, 16, 44}` with broadcast target in `float64`) using explicit gradients
     and pre-allocated `out=` buffers **[I]**.
   - **Warm-up and clock discipline (`benchmarks/k3_launchers.cu:53-58`):** Run untimed warm-up
     iterations for **at least `1,000 ms`** (`min_warm_up_ms = 1000.0`) and $\ge 3$ full steps before
     recording timings so CUDA module loading completes, `sm_120` exits `180 MHz` (`P8`) idle state to
     sustained boost clock, and PyTorch / default-pool blocks are warmed **[V, I]**.
   - **Per-phase timing breakdown (`median` and `p95` over $\ge 20$ timed steps):** Record **both**
     stream-ordered `cudaEventElapsedTime` and `perf_counter_ns` host wall time separately for:
     `(a)` `setup_simplices`, `(b)` `count_skipped` (synchronising), `(c)` `rasterize`,
     `(d)` `interpolate` (separating validation pre-pass sync time vs kernel time via an internal C++
     benchmark or two events!), `(e)` cost + upstream gradient (`SquaredError` / `SamsegDataTerm`),
     `(f)` `interpolate_vjp_values` (fixed) or `interpolate_vjp_bary` + `simplex_moments` +
     `vertex_grad` (moving), and `(g)` parameter update **[I]**.
   - **Memory metrics:** Record caller static buffer bytes, theoretical `Temporary<double>` peak bytes,
     `torch.cuda.max_memory_allocated()`, `torch.cuda.max_memory_reserved()`, and default pool
     `cudaMemPoolAttrUsedMemHigh` (`cudaMemPoolGetAttribute`) **[I]**.
   - **Nsight Compute (`ncu`) single-pass kernel counters (1–3 captured steps on `C = 44` `float32`):**
     Collect for each of kernels 7–11:
     - DRAM vs L2 traffic: `dram__bytes_read.sum`, `dram__bytes_write.sum`, `lts__t_sectors.sum`,
       `lts__t_sector_hit_rate.pct` (verifying L2 residency of `values`, `simplices`, and
       `Temporary<double>` scatter buffers vs logical `minR`/`maxR`!) **[I]**;
     - Instruction mix & consumer FP64 pipe utilisation:
       `smsp__sass_thread_inst_executed_op_fp32_pred_on.sum`,
       `smsp__sass_thread_inst_executed_op_fp64_pred_on.sum`,
       `smsp__sass_thread_inst_executed_op_conversion_pred_on.sum`,
       `smsp__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_active` (directly confirming the `F2F` +
       `DFMA` bottleneck in Ops 7 and 9!) **[I]**;
     - Atomic & coalescing efficiency: `l1tex__t_set_accesses_pipe_lsu_mem_global_op_atom.sum`,
       `lts__t_sectors_op_atom.sum`, `smsp__thread_inst_executed_per_inst_executed.ratio`, and register /
       spill counts (`launch__registers_per_thread`, `local_load/store == 0`) **[I]**.

---

### 6. Microbenchmark method

All **[M]** numbers in this report were collected on 2026-12-16 on the development machine (`NVIDIA RTX
PRO 1000 Blackwell Generation Laptop GPU`, Compute Capability `12.0` / `sm_120`, 20 SMs, `32 MiB` L2,
driver `580.196.11`, `nvcc` `13.5` with `-arch=native -O3 -std=c++20 -Xptxas -v`) in isolated throwaway
harnesses under `/tmp/r6_bench/` (removed after verification; repository tree untouched):

1. `export_atlas.py` (run in `tetvox-dev`, Python 3.12, NumPy, `tetvox` at `a6a04a4`) loaded
   `atlases/adult_template/atlas_adult.npz` (`N = 54,598`, `T = 338,993`, `C = 44`), ran CPU
   `setup_simplices` and `rasterize` on `(181, 217, 181)` (`M = 7,109,137`, `M_own = 6,998,400`),
   computed exact CPU `tetvox` reference outputs for ops 7–11 in `float32` and `float64` using the
   Phase 2D uniform-target `SquaredError` upstream gradient, generated a seeded (`20261216`) random
   sample permutation `(perm_ids, perm_bary, perm_upstream)` and `2×2×2` strided slice, and computed
   exact warp (`32`) and block (`128`) unique-owner and unique-vertex group counts.
2. `r6_bench.cu` and `r6_bench2.cu` pre-warmed the GPU continuously for `≥ 1,200 ms` before timing so
   the laptop GPU reached working clock, verified `0` stack frame and `0` register spill bytes via
   `ptxas -v` on every kernel, timed `15–40` repetitions after `5–10` per-kernel warm-ups using
   stream-ordered `cudaEventRecord` / `cudaEventElapsedTime` (reporting median and p95), and compared
   downloaded device outputs element-by-element in `double` against CPU `tetvox` references (exact
   bitwise mismatch count, `max_abs`, `rel_l2`, `cosine`, `signed_bias`). Scatter timings for Ops 8,
   10, and 11 include `cudaMemsetAsync` zeroing and the `double → float` cast kernel.

---

## Options compared

| Operation / Area | Option | Pros | Cons | Fit for `tetvox` Phase 3 |
|---|---|---|---|---|
| **Op 7 (`interpolate`)** | **1-thread-per-sample (`f64`-widened)** | Fastest on C-order grids across `C=1..44` (`1.19–31.59 ms`), both layouts, `0` bit mismatches vs CPU, `0` smem, `56` regs **[M]**. | Strided writes degrade on random `C=44` gathers (`56.1 ms`); under-occupies GPU if `M < 2,560` at huge `C` **[M, I]**. | **Ship in Phase 3A.** |
| | Sub-warp cooperative (`K=16` lanes/sample) | Coalesced reads/writes on `last`; `1.45×` faster on unordered `C=44` gathers (`38.8 ms`) **[M]**. | `Last`-layout only; dead-lane padding overhead at `C < K` (`15.1 ms` at `C=1`) **[M]**. | **Rank #2 (Phase 5 / R5).** |
| | 1-thread-per-`(sample, channel)` | Coalesced `last` writes, low regs (`26`). | Reconstructs $\pi_0$ & divides `idx / C` `C×`; slower at all `C` (`42.3 ms` `last`, `58.3 ms` `first`) **[M]**. | Reject for Op 7. |
| **Op 8 (`vjp_values`)** | **1-thread-per-`(sample, channel)` + `Temporary<double>`** | Coalesced `grad_field` reads + zero intra-warp atomic collisions (`last`, `C≥32`); **`34.63 ms` C-order / `39.11 ms` unordered**; `0` bit mismatches vs CPU **[M]**. | `2.35×` slower on `ChannelLayout::first` (`81.5 ms`) due to same-`c` warp atomic collisions **[M]**. | **Ship in Phase 3B** (with `u==0 && isfinite(pi_0)` guard). |
| | 1-thread-per-sample (`Temporary<double>`) | Reconstructs $\pi_0$ once per sample. | Stride-`C` `grad_field` loads & atomics (`65.4 ms`, `1.89×` slower) **[M]**. | Reject as default (use only at `C=1` where tied at `2.05 ms`). |
| | Warp-owner `__match_any_sync` (`double` or `float` local) | Cuts atomics `2.15×` on C-order grids. | Moves `DADD` onto 1:64 SM FP64 pipe (`136.8 ms`), or loses `(1+eps)^2` precision in `f32` (`95.6 ms`) **[M]**. | Reject for Op 8. |
| | CUB RadixSort + CSR gather (`FloatFloat`/`double`) | Deterministic, atomic-free (`1.16 ms` sort) **[M]**. | `109–440 MiB` sort scratch; rebuilds every step when mesh moves **[M, I]**. | Defer to R5 fixed-mesh multi-step study. |
| **Op 9 (`vjp_bary`)** | **1-thread-per-sample (`double` diffs/sums) + small-`M` `Coop32` fallback** | `36.02 ms` on `7.11M × 44` (both layouts), `0` bit mismatches, deterministic; `Coop32` gives `2.41×` speedup at `M=1024, C=8192` (`1.12 ms`) **[M]**. | Compute-bound on 1:64 SM FP64 pipe on consumer GPUs **[M]**. | **Ship in Phase 3B.** |
| **Op 10 (`moments`)** | **1-thread-per-sample direct `Temporary<double>` atomic** | **`4.91 ms` C-order / `4.70 ms` unordered**, `0` bit mismatches, `34` regs, `0` smem **[M]**. | Serialises at L2 slice under extreme `131k → 1` single-tet contention (`1.46 ms` vs `0.25 ms`) **[M]**. | **Ship in Phase 3C.** |
| | Warp-owner `__match_any_sync` (`f32` local / `f64` global, ADR 0010 D3) | `5.8×` faster on `131k → 1` hotspot (`0.24 ms`) **[M]**. | Breaks ADR 0015 `(1+eps)^2` invariant; slower on atlas (`5.54 ms`); useless unordered (`1.003×`) **[M]**. | Supersede `f32`-local rule; keep `f64`-local (`popc >= 8`) for R5 coarse meshes. |
| | 128-thread block shared-memory reduction | Cross-warp merging. | Cuts atomics by only **`2.8%`** (`2.21×` vs `2.15×`) while adding `12+ KiB` smem & barriers **[M]**. | Reject. |
| **Op 11 (`vertex_grad`)** | **1-thread-per-simplex scatter (`Temporary<double>`, zero-skip)** | **`0.33–0.42 ms`**, computes $A^{-1}$ once/tet, `1.25 MiB` scratch, `0` bit mismatches, stateless **[M]**. | Non-deterministic atomic addition order across tets ($\le \gamma_{76}^{(64)}$) **[I]**. | **Ship in Phase 3C.** |
| | Vertex-parallel CSR gather (`warp` FEM style) | Bitwise deterministic without atomics **[V, M]**. | `2.9×` slower gather (`1.21 ms` + `0.19 ms` build), `4×` redundant $A^{-1}$, `15.9 MiB` extra memory **[M]**. | Reject for stateless Op 11. |
| **Arithmetic policy (`f32` calls)** | **Full ADR 0015 `double` widening + L2 `double` scatter** | Preserves all CPU precision tests & exact cancellation; `0` mismatches on atlas **[M]**. | Ops 7 & 9 pay `2.6×–3.0×` consumer-GPU 1:64 FP64 widening cost (`31.6` & `36.0 ms`) **[M]**. | **Recommended default for Phase 3 (Decision D1).** |
| | Direct `float32` arithmetic & atomics (`kaolin` / ATen `GridSampler`) | `11.0 ms` Op 7 (`Coop16`), `13.9 ms` Op 9, `21.8 ms` Op 8 **[M]**. | **Catastrophic `max_abs = 1.759` error in Op 8** & `1.56e-2` in Op 10; breaks ADR 0015 **[M]**. | Reject direct `f32` atomics; defer opt-in `f32` Op 7/9 math to Phase 5 / R5. |

---

## Open questions

1. **Coarse-mesh (`6`-tet and `48`-tet on `256³`) hotspot behaviour of `Direct_FP64_Global` in Op 10
   (settle by Phase 3C/3D benchmark):** On the `338,993`-tet adult atlas (even with one `20,724`-voxel
   outer tet), `Direct_FP64_Global` runs in `4.91 ms` **[M]**. On `k3_launchers.cu`'s pathological
   `6`-tet `256³` Kuhn cube (`2.8M` voxels per tet!), L2 single-address atomic contention will resemble
   our `131k → 1` probe (`1.46 ms` direct vs `0.25 ms` warp-coalesced **[M]**). *How to settle:* Time
   `Direct_FP64_Global` vs thresholded `__popc(subMask) >= 8` `WarpOwner_FP64` on the `6`-tet `256³`
   case during Phase 3C/3D.
2. **Datacenter GPU (`1:2` FP64, e.g. A100/H100) vs consumer GPU (`1:64` FP64, e.g. RTX / `sm_120`)
   crossover for `Op 7` and `Op 9` cooperative kernels (settle in R5):** On a `1:2` FP64 datacenter
   GPU, `Op 7` and `Op 9` (`f64`-widened) cease to be FP64-compute-bound and become memory-coalescing
   bound — the exact regime shown by our pure-FP32 diagnostic where `SubWarpCoop16` beat `SampleThread`
   by `1.69×` (`11.00` vs `18.59 ms` **[M]**) **[I, hypothesis]**. *How to settle:* Profile `SampleThread`
   vs `SubWarpCoop16` in R5 if datacenter GPUs are targeted alongside workstation/laptop RTX cards.
3. **L2 spill behaviour when `N · C · 8 B > 32 MiB` or `S · 12 · 8 B > 32 MiB` (settle in R5):** On the
   adult atlas, `Temporary<double>` is `18.33 MiB` (Op 8, `C = 44`) and `31.04 MiB` (Op 10), both inside
   `sm_120`'s `32 MiB` L2 cache **[I, analytical]**. On a `4×` refined mesh (`S > 1.3M`, `> 120 MiB`
   moments) or `N = 54,598, C = 256` (`111.8 MiB` `grad_values`), `atomicAdd(double*, ...)` will miss
   L2 into DRAM **[I, hypothesis]**. *How to settle:* Include one `> 64 MiB` scatter stress case in R5
   with Nsight Compute `lts__t_sector_hit_rate.pct`.
4. **End-to-end GPU `SamsegDataTerm` vs `SquaredError` cost-function share in Python/Torch (settle in
   Phase 3D):** On CPU (Phase 2D), NumPy `SquaredError` took `334–585 ms` (`62%` of moving-mesh step)
   **[V]**. On GPU with Torch CUDA tensors (`2–3 × 1.165 GiB` passes at `325 GB/s`), `SquaredError`
   should take `~12–20 ms`, whereas `SamsegDataTerm` (`log` over `C` mixture components) may take longer
   unless fused **[I, hypothesis]**. *How to settle:* Measure both costs explicitly in Phase 3D (§5.3).

---

## Impact on design

### Concrete consequences for Phase 3A–3D implementation

- **Files to add / update across Phase 3A–3C (no changes made in R6):**
  - `csrc/include/tetvox/cuda.hpp`: declare `interpolate`, `interpolate_vjp_values`,
    `interpolate_vjp_bary`, `simplex_moments`, `vertex_grad` in `namespace tetvox::cuda` with
    `cudaStream_t stream = 0`.
  - `csrc/include/tetvox/interpolation.hpp`: unchanged (`reconstruct_barycentrics`,
    `interpolate_channel`, `simplex_inverse`, `corner_position_grad` are already `TETVOX_HD`!).
  - `csrc/src/common.hpp`: share `check_size<V>`, `ChannelStrides`, `check_interpolation_counts`, and
    optional `check_disjoint` between `interpolation_cpu.cpp` and `interpolation_cuda.cu`.
  - `csrc/src/cuda_common.cuh`: share `any_invalid`, `ValidVertexIndex`, and fused single-sync
    `check_two_ranges` across `cuda.cu` and `interpolation_cuda.cu`.
  - `csrc/src/interpolation_cuda.cu`: implement public validating ops 7–11 + internal
    `detail::*_unchecked` launchers, explicitly instantiated for `(float, double) × (1, 2, 3)`; add to
    `tetvox_core` under `if(TETVOX_CUDA_ENABLED)` in `CMakeLists.txt`.
  - `csrc/bindings/module.cpp`: template `bind_interpolation<T, Backend>` on `Cpu` and `Cuda` with
    `Backend::Scope` (`DeviceScope`) and `stream` forwarding.
  - `src/tetvox/interpolation.py`: replace `_require_cpu` with pre-allocation `_check_same_device`, add
    `_prepare_outputs(stream, out)` after `_empty(...)`, and update docstrings for CPU + CUDA support.
  - `tests/`: add CUDA parity, sparsity/vector-metric, non-finite masking, poisoned skipped-record,
    failed-call output-preservation, high-fan-in/cancellation spread, multi-stream, and multi-GPU tests.

### Decision list

| ID | Decision | Options | Recommendation | Evidence & Trade-offs | ADR impact | Timing |
|---|---|---|---|---|---|---|
| **D1** | **Arithmetic & reduction precision policy for `float32` CUDA ops 7–11** | **(A)** Full `double` widening for products, vertex diffs, and L2 `Temporary<double>` scatters (matching CPU ADR 0015).<br>**(B)** ADR 0005 / ADR 0010 D3 two-level (`float32` inside warp/block, `float64` across blocks).<br>**(C)** Native `float32` arithmetic in Ops 7 & 9 + `Temporary<double>` scatters in Ops 8, 10, 11.<br>**(D)** Pure `float32` arithmetic & atomics (`kaolin` / ATen `GridSampler`). | **Option (A)** for Phase 3A–3C; revisit opt-in Option (C) flag in Phase 5 / R5 only if consumer-GPU forward/vjp_bary speed outweighs exact CPU parity. | **(A)** achieves `0` bit mismatches vs CPU across all 5 ops on adult atlas **[M]** and passes all `(1+eps)^2` and `2^24` tests **[V]**, while costing `31.6 ms` (Op 7) and `36.0 ms` (Op 9) on 1:64 consumer Blackwell GPUs **[M]**. **(B)** is *slower* than direct L2 `double` atomics (`5.54` vs `4.91 ms` in Op 10; `95.6` vs `34.6 ms` in Op 8 **[M]**) *and* breaks `(1+eps)^2`. **(D)** fails catastrophically on Op 8 (`max_abs = 1.759` **[M]**). | **Supersedes / amends** the *"float32 inside a block, float64 across blocks"* clause in **ADR 0005** and **ADR 0010 D3**; extends **ADR 0015** to CUDA. | **Requires owner approval before Phase 3A.** |
| **D2** | **`float64` FMA contraction in `interpolate` / backward ops** | **(A)** Allow standard `nvcc` `--fmad=true` `DFMA` contraction (default in `cuda.cu`).<br>**(B)** Force strict non-contracted `__dmul_rn` / `__dadd_rn` in `interpolation.hpp` on device. | **Option (A)** (allow `DFMA`). | For `float32` calls, `DFMA` and `DMUL+DADD` are **mathematically bit-identical** (`0` mismatches on `312.8M` values **[M, I]**). For `float64` calls, `DFMA` has lower rounding error (single rounding) and differs from `-mno-fma` x86 by $\le 3.33 \times 10^{-16}$ (`≤ 1.5 ulp`, inside `FORMULA_ATOL = 1e-12`) **[M]** — and host compilers with `-march=native` emit FMA on CPU too. | Consistent with **ADR 0012** / `rasteriser-cuda.md:122-127` (`barycentrics` uses `DFMA` on `f64`). | **Requires owner approval before Phase 3A.** |
| **D3** | **Device index validation & stream synchronisation contract for ops 7–11** | **(A)** Validate `simplices`, `simplex_id`, and (in Op 10) `status` via a single-sync fused device pre-pass before any output/scratch write; factor `detail::*_unchecked` internally.<br>**(B)** Skip device index checks on CUDA (or clamp silently like `nvdiffrast`) so ops 7–11 are async and CUDA-graph-capturable. | **Option (A)** for public ops 7–11 (defer opt-in unchecked / graph-capturable API to R5 B). | **(A)** costs `~0.15–0.27 ms` (`< 0.8%` of `C=44` step **[M]**), prevents illegal device memory accesses / UB on corrupt indices, and preserves `out=` sentinels on failure (`ADR 0008`, `ADR 0012`, `ADR 0015`) **[V]**. **(B)** breaks CPU/CUDA error parity. | Extends **ADR 0012**'s validation pre-pass list (`setup_simplices`, `barycentrics`) to list ops 7–11 (when `S > 0` or `M > 0`) as stream-synchronising and non-graph-capturable. | **Requires owner approval before Phase 3A.** |
| **D4** | **Disjoint output aliasing enforcement (`out=` overlapping an input)** | **(A)** Add an `O(1)` host pointer-range overlap check (`check_disjoint`) in C++ for ops 7–11 on both CPU and CUDA, throwing `std::invalid_argument`.<br>**(B)** Keep disjointness as an unchecked caller precondition (current CPU behaviour). | **Option (A)** (or confirm **(B)** explicitly). | Because CUDA `float64` scatters (Ops 8, 10, 11) `cudaMemsetAsync` `out` to `0` before launching, an aliased `out` silently zeroes an input rather than merely racing; checking 2–4 pointer intervals on host costs `< 10 ns` **[I]**. If **(A)** is chosen, apply to CPU too for `ADR 0007` parity. | Clarifies **ADR 0008 / ADR 0015** (`cpu.hpp:54`, `interpolation.py:69` already document `out` must be disjoint). | **Requires owner approval before Phase 3A.** |
| **D5** | **CUDA gradient accuracy tolerances & aggregate test guards** | **(A)** Exact `0 ulp` on invariants & `f32` Op 7; Higham magnitude bound + `gsplat`-style `isfinite`, per-row sparsity (`min_ratio = 1 - 1e-5`), `rel_l2`, `cosine`, and `signed_bias` guards on Ops 8–11.<br>**(B)** Reuse current CPU fixed scalar `FLOAT32_ATOL = 1e-6` / `FLOAT64_ATOL = 1e-12` `assert_allclose` alone. | **Option (A)**. | Scalar `atol = 1e-6` misses dropped atomics on small-gradient rows and fails or over-loosens under `10^4×` cancellation; **(A)** separates exact invariants, cancellation bounds, sparsity, and 20-launch spread (§3.2, §5.1) **[V, M, I]**. | New CUDA test tolerance policy (Phase 3A–3D); no existing ADR broken. | **Requires owner approval before Phase 3A/3B.** |
| **D6** | **Small-`M`, large-`C` warp-cooperative dispatch in Op 9 (`interpolate_vjp_bary`)** | **(A)** Start with pure 1-thread-per-sample only.<br>**(B)** Dispatch to 32-lane warp-per-sample when `layout == last && M < 65536 && C >= 64`. | **Option (B)** (or start with **(A)** in 3B and add **(B)** in 3D/R5). | `SampleThread` wins on dense grids (`36.02` vs `118.69 ms` at `7.11M × 44`), while `Coop32` is `2.41×` faster at `1,024 × 8,192` (`1.12` vs `2.70 ms`) and `~32×` at `1 × 8,192` **[M, I]**; both are deterministic. | Pure internal kernel scheduling (no API/ADR change). | **Can wait for Phase 3B / 3D profiling.** |
| **D7** | **Thresholded warp-owner coalescing (`__popc(subMask) >= 8`) in Op 10 (`simplex_moments`)** | **(A)** Pure `Direct_FP64_Global` only.<br>**(B)** Add `__match_any_sync` warp reduction gated on `__popc(subMask) >= 8`. | Start with **(A)** in Phase 3C; evaluate **(B)** on `6`-tet `256³` coarse Kuhn benchmark in Phase 3D / R5. | **(A)** is `4.91 ms` C-order / `4.70 ms` unordered with `0` mismatches **[M]**; **(B)** only matters when `≥ 8` lanes in a warp collide on huge coarse tets (`131k → 1`: `0.25` vs `1.46 ms` **[M]**). | Pure internal kernel tuning once D1 settles `double` precision. | **Can wait for Phase 3D / R5 profiling.** |
| **D8** | **Sub-warp cooperative Op 7 (`Coop16`) & `(C, *G)` tiling in Op 8** | **(A)** Ship `SampleThread` (Op 7) and `SampleChannel_FP64` (Op 8) for both layouts.<br>**(B)** Add `Coop16` dispatch for unordered Op 7 gathers and 2D tile transpose for `ChannelLayout::first` Op 8. | **Option (A)** in Phase 3A–3B; revisit **(B)** in R5 if unordered gathers (`38.8` vs `56.1 ms`) or `(C, *G)` layout (`81.5` vs `34.6 ms`) become real bottlenecks. | Keeps initial Phase 3A/3B TUs compact, maintainable, and fast on the primary C-order `(*G, C)` SAMSEG path **[M, I]**. | No API/ADR change. | **Can wait for Phase 3D / R5 profiling.** |

### Summary of constraints for Phase 4 (optional PyTorch autograd)

1. **Zero C++ / `_core` dependency on `libtorch`:** Phase 4 lives purely in Python (`import torch`
   lazy/optional), passing detached tensors and `torch.cuda.current_stream(device).cuda_stream` into
   Phase 3's `_core` entry points **[V, I]**.
2. **Saved state must exclude the `1.165–2.331 GiB` interpolated `field`:** Save only `(simplex_id,
   bary, simplices, values)` (`122.9 MiB` in `f32` on adult atlas) for `interpolate` backward and
   `(setup, simplex_id, bary, simplices)` (`177.3 MiB` in `f32`) for geometry backward, relying on
   PyTorch's saved-tensor version checks to reject in-place input mutation **[V, I]**.
3. **Selective backward execution via `needs_input_grad`:** Call Op 8 *only* when `values` requires
   grad; call `Op 9 → Op 10 → Op 11` *only* when `positions` (or `bary`) requires grad **[V, I]**.
4. **Contiguity materialisation at the Phase 4 boundary:** Call `.contiguous()` on strided/expanded
   upstream `grad_output` tensors inside the Phase 4 autograd wrapper before invoking Phase 3's
   `nb::c_contig` `noconvert()` bindings **[V, I]**.
5. **Stream & allocator safety:** Respect `torch.cuda.current_stream(device)` in backward and ensure
   any cross-stream tensor handoff records streams (`record_stream`) on both inputs and outputs **[V, I]**.
6. **Non-capturability of validating ops under `torch.cuda.CUDAGraph`:** Document in Phase 4 that
   autograd steps running device-validating ops (`setup_simplices`, `barycentrics`, ops 7–11) cannot be
   captured in a CUDA graph unless routed through a future pre-validated `R5 B` fast path **[V, I]**.

---

## References

[1] Nerfstudio Project & NVIDIA Corporation, *gsplat*, commit `512d366b67073d77ca099ede742683c165dfc23b`
(Apache-2.0). https://github.com/nerfstudio-project/gsplat/tree/512d366b67073d77ca099ede742683c165dfc23b
— inspected files: `LICENSE`, `gsplat/cuda/csrc/Config.h`,
`gsplat/cuda/csrc/RasterizeToPixels3DGSDevice.cuh`,
`gsplat/cuda/csrc/RasterizeToPixels3DGSSerialBatchFwd.cu`,
`gsplat/cuda/csrc/RasterizeToPixels3DGSSerialBatchBwd.cu`,
`gsplat/cuda/csrc/RasterizeToPixelsSparseBwd.cu`,
`gsplat/cuda/csrc/RasterizeToPixelsFromWorld3DGSParallelBatchBwd.cu`,
`gsplat/cuda/include/Utils.cuh`, `gsplat/rendering.py`, `gsplat/_helper.py`,
`tests/cpp/test_raster_eval3d.cpp`, `tests/cpp/test_torchutils.cpp`.

[2] NVIDIA Corporation, *NVIDIA Warp*, commit `705d5b4be39791847fcdd3e81f93c0d046fb151d` (Apache-2.0).
https://github.com/NVIDIA/warp/tree/705d5b4be39791847fcdd3e81f93c0d046fb151d — inspected files:
`LICENSE.md`, `warp/_src/fem/geometry/tetmesh.py`, `warp/_src/fem/utils.py`,
`warp/_src/fem/space/shape/tet_shape_function.py`, `warp/_src/fem/field/virtual.py`,
`warp/_src/fem/integrate.py`, `warp/_src/torch.py`, `warp/tests/interop/test_torch.py`.

[3] NVIDIA Corporation, *Kaolin*, commit `669c1c3417c804960ea4f6d96b19cbe959ac5b1d` (Apache-2.0
`LICENSE` and non-commercial `LICENSE.NSCL`).
https://github.com/NVIDIAGameWorks/kaolin/tree/669c1c3417c804960ea4f6d96b19cbe959ac5b1d — inspected
files: `LICENSE`, `LICENSE.NSCL`, `kaolin/csrc/render/mesh/rasterization_cuda.cu`,
`kaolin/csrc/render/mesh/deftet_cuda.cu`, `kaolin/csrc/ops/spc/point_utils.h`.

[4] PyTorch Contributors, *PyTorch ATen*, commit `d3c95b826330be0e72f45328fe9a9453166763c2`
(BSD-3-Clause). https://github.com/pytorch/pytorch/tree/d3c95b826330be0e72f45328fe9a9453166763c2 —
inspected files: `LICENSE`, `aten/src/ATen/OpMathType.h`, `aten/src/ATen/native/GridSampler.cpp`,
`aten/src/ATen/native/cuda/GridSampler.cuh`, `aten/src/ATen/native/cuda/GridSampler.cu`,
`aten/src/ATen/native/cuda/EmbeddingBackwardKernel.cu`.

[5] S. Laine, J. Hellsten, T. Karras, Y. Seol, J. Lehtinen, T. Aila, *Modular Primitives for
High-Performance Differentiable Rendering (nvdiffrast)*, ACM TOG 39(6), 2020; repository commit
`253ac4fcea7de5f396371124af597e6cc957bfae` (NVIDIA Source Code License, 1-Way Commercial).
https://github.com/NVlabs/nvdiffrast/tree/253ac4fcea7de5f396371124af597e6cc957bfae — inspected files:
`LICENSE`, `csrc/common/common.h`, `csrc/common/rasterize.cu`, `csrc/common/interpolate.cu`,
`csrc/torch/torch_interpolate.cpp`.

[6] W. Jakob et al., *Dr.Jit*, commit `f8dcb6238f7f823a4129a49d365ef55d4a43d2e7` (BSD-3-Clause).
https://github.com/mitsuba-renderer/drjit/tree/f8dcb6238f7f823a4129a49d365ef55d4a43d2e7 — inspected
files: `LICENSE`, `include/drjit/array_router.h`, `include/drjit/extra.h`, `docs/optim.rst`.

[7] W. Jakob et al., *Mitsuba 3*, commit `c174d23dd15e6761da0c4575788c1b90041301d0` (BSD-3-Clause).
https://github.com/mitsuba-renderer/mitsuba3/tree/c174d23dd15e6761da0c4575788c1b90041301d0 — inspected
files: `LICENSE`, `src/render/mesh.cpp`, `src/textures/mesh_attribute.cpp`.

[8] NVIDIA Corporation, *CUDA C++ Programming Guide & Cooperative Groups / CCCL (CUDA Toolkit 13.5)*,
local headers `/usr/local/cuda/include/cooperative_groups/details/{partitioning,reduce,coalesced_reduce,coalesced_scan}.h`
and `/usr/local/cuda/include/cccl/cub/device/device_radix_sort.cuh`.

[9] N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM, 2002, §3.1 & §4.2
(floating-point summation and inner-product error bounds $\gamma_n$).

[10] `tetvox` project documents and source at `a6a04a4` (branch `differentiable-interpolation`):
`docs/decisions/{0005,0008,0009,0010,0012,0013,0014,0015}-*.md`,
`docs/knowledge/{atlas-format,samseg-math,snapping-and-interpolation-error,rasteriser-cuda}.md`,
`docs/research/{R2-decoupling-cost-from-rasteriser,R4-nvdiffrast-lessons}.md`,
`docs/research/briefs/{R5-interpolation-efficiency,R6-external-differentiable-mesh-libs}.md`,
`csrc/include/tetvox/{types,interpolation,cpu,cuda}.hpp`,
`csrc/src/{common.hpp,cuda_common.cuh,cuda.cu,interpolation_cpu.cpp}`,
`csrc/bindings/{module.cpp,cuda_device_scope.hpp}`, `src/tetvox/{raster,interpolation}.py`,
`tests/test_interpolation_{cpu,vjp_cpu,geometry_cpu}.py`, `benchmarks/k3_launchers.cu`,
`scratch/phase2d_optim_pilot.py`.
