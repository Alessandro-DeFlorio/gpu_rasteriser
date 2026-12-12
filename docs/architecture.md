# Architecture

Status: prototype. Built: the build chain (C++ package plus optional Python module, with or
without CUDA), the atlas loader, the shared header of per-element procedures and the CPU backend of
the rasterisation ops 1–6 of ADR 0009, for meshes of dimension D = 1, 2 and 3 (segments,
triangles, tetrahedra; ADR 0010), with bindings and Python wrappers. Decided but not built: the
CUDA backend, ops 7–12 (interpolation, gradients, fused accumulation; ADR 0005, R2 and its
addendum) and the deformation prior.

## Layers
1. **C++/CUDA library** (`csrc/`), a first-class interface on its own (ADR 0004). It is
   framework-agnostic: raw device pointers, a caller-provided `cudaStream_t`, caller-allocated
   outputs. Public input validation happens here, once.
   - `csrc/include/tetvox/`: header-only `__host__ __device__` procedures (ADR 0009, 0010: `snap`,
     `setup_simplex`, `plane_values`, `owns`, `barycentric`, `row_span`; later moment
     accumulation) and the fused-path templates (`accumulate<Cost>`), usable from kernels, from the
     CPU backend, and from users' own `.cu` files. Each procedure is written once for every D.
     `types.hpp` holds the view structs (`MeshView<T, D>`, `SimplexSetupView<T, D>`),
     `GridShape<D>`, `SimplexStatus`, the concepts `Real` and `SupportedDim`, `default_snap_bits`
     and the bit budget per D (`int64_budget_bits<D>`, `window_bits<D>`); `cpu.hpp` (and later
     `cuda.hpp`) declare the array ops.
   - `csrc/src/`: kernels and host launchers, compiled into `tetvox_core`, which is exported as the
     CMake target `tetvox::tetvox` (`find_package(tetvox)` or `add_subdirectory`). Consumers of a
     CUDA build enable CUDA and choose the cudart flavour themselves.
   - Two backends with one contract (ADR 0007): `tetvox::cpu::*` (C++, OpenMP if found) and
     `tetvox::cuda::*` (kernels, `cudaStream_t`). Both call the same shared header, so their outputs
     are bit-identical. Build option `TETVOX_ENABLE_CUDA` (default ON; OFF gives a CPU-only build),
     reported to consumers by the generated `tetvox/config.hpp` (`tetvox::cuda_enabled`). Ops are
     templates `<Real T, std::size_t D>` explicitly instantiated for float and double and for D = 1,
     2, 3; outputs follow the input dtype (ADR 0008–0010). The CUDA twin of each op adds only a
     trailing `cudaStream_t`. Both backends run the same per-row procedure (`row_span`, rows along
     the last axis D − 1): the CPU with OpenMP over simplices (built), the GPU with K3 (one row per
     work item; how rows reach threads is chosen by benchmark in the CUDA item, ADR 0010).
   - `examples/cpp/`: a stand-alone consumer of the installed package, built and run by
     `scripts/check.sh`; it rasterises a Kuhn cube in 1D, 2D and 3D.
   - `examples/python/` (ADR 0011): runnable Python examples with matplotlib figures, as `# %%`
     cell scripts, run headless by `scripts/check.sh`; helpers in `_common.py`, not part of the
     API.
2. **Bindings** (`csrc/bindings/module.cpp`), built only with `TETVOX_BUILD_PYTHON` (ON under
   scikit-build, OFF in a plain CMake build). Links cudart statically (ADR 0001). A
   nanobind module `tetvox._core` taking DLPack arrays (`nb::ndarray`), so numpy, torch, cupy and
   others work (ADR 0001). One binding per dtype (and later backend) reads D from the array shapes
   and calls the matching instantiation (ADR 0010).
3. **Python package** (`src/tetvox/`). Thin: one wrapper per C++ op with the same name, taking
   arrays (not `SimplexMesh`), with `out=` and allocation in the input's framework; dispatch on
   device, dtype and D happens in `_core` (ADR 0009, 0010). Plus the generic container
   `SimplexMesh[F]` (`mesh.py`), the 3D-only `SamsegAtlas[F]` and `load_atlas_npz(dtype=float32)`
   (`samseg.py`, holding a `SimplexMesh` plus samseg model data), and an optional torch autograd
   wrapper later.

## Data flow (ADR 0005, R2, ADR 0010)
- Inputs are in **voxel index space**. Voxel centres are the integer points of
  `[0,n_0)×…×[0,n_{D−1})`. Any affine is applied to the vertices by the caller. Axes are numbered
  0 … D−1: position column `d` is array axis `d` (C order, axis D−1 fastest), and the ownership
  tie-break puts axis 0 first (ADR 0007). "Voxel" means a grid sample in any D.
- Mesh (`SimplexMesh`) = positions `(N,D)`, simplices `(T,D+1)` i32, per-vertex values `(N,C)`;
  positions and values share one dtype `F`, float32 or float64 (ADR 0008/0009), where `C = 0` is
  allowed. Priors, stiffness and display metadata are not part of it; for samseg (3D only) they
  live in `SamsegAtlas`, which holds the mesh rather than subclassing it.

```
positions, simplices ──► setup_simplices ──► SimplexSetup (per simplex: n_j, c_j, f_j, 2ᵏ/D, box,
                              │                   │                         status)
                              │                   └──► count_skipped ──► {inverted, outside_window}
                              │                        (deformation prior: separate op, fold check)
                              ▼
          generic path:  rasterize (= barycentrics ∘ locate) ──► simplex_id (int32, −1 unowned),
                         │                                       π₁..π_D (input dtype)
                         ├──► interpolate(values) ──► user cost (any framework) ──► ∂L/∂f
                         │      interpolate_vjp_values ──► ∂L/∂values
                         │      interpolate_vjp_bary ─────────────► ḡ = ∂L/∂π
                         │    or a user kernel on simplex_id / π ─► ḡ
                         │                 simplex_moments ──► m (T,D+1,D) ──► vertex_grad ──► ∂L/∂v
          fused path:    └──► accumulate<Cost, Curvature> ──► cost, m (T,D+1,D) ──► vertex_grad ──► ∂L/∂v
          diagnostic:         count_claims ──► claims per voxel (exactly-once test)
```

- Contract between cost and geometry: per-voxel `∂L/∂π`, reduced to `ḡ` (D floats). Geometry is
  applied once per simplex by `vertex_grad`: `G_i = −A⁻ᵀ m_i` with `m_i = Σ_x π_i ḡ`, where the
  rows of `A⁻¹` come from the snapped record (`p_j = n_j · 2ᵏ/D`), so ownership, π and `∂π/∂v`
  share one geometry (ADR 0006).
- `snap_bits` (k, default 14) is an argument of `setup_simplices` only; every later op reads the
  record.
- The caller sums the data term and `κ·prior`, then applies the boundary condition to the gradient.
- Invalid meshes: `setup_simplices` marks each skipped simplex in `status` (`count_skipped` gives
  the counts) and the fused cost is `+inf`; the evaluation path does not raise.
