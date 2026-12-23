# Architecture

The prototype provides a C++ package and an optional Python module, each with a CPU-only or
CUDA build. It includes the atlas loader, shared per-element procedures and CPU and CUDA backends
for rasterisation ops 1–6 (ADR 0009) in 1D, 2D and 3D (ADR 0010). The CUDA backend uses
persistent simplex batches (ADR 0012, 0013). Both builds provide native interpolation
and gradients of values and positions (ops 7–11) on CPU. The CUDA backend supports
all five operations through the same explicit interface. The tests keep an independent
NumPy reference. The [CUDA integration pilots](knowledge/cuda-interpolation-integration.md)
exercise both branches on detached tensors with explicit gradients.
Phase 4 will add optional Torch autograd
after CUDA cost and performance work in Phases 5/6.
The fused SAMSEG operation (op 12, [CPU](decisions/0016-cpu-accumulation.md) and
[CUDA](decisions/0018-cuda-samseg-cost.md)) returns the cost and the moments for the position
gradient in one call. The deformation prior remains separate work.

See the [MVP goals and optimisation examples](interpolation-mvp.md) for the intended
boundary between the library and user-defined parametrisations, and the
[roadmap](ROADMAP.md#next) for the next steps.

## Layers
1. **C++/CUDA library** (`csrc/`), a first-class interface on its own (ADR 0004). It is
   framework-agnostic: raw device pointers, a caller-provided `cudaStream_t`, caller-allocated
   outputs. Public input validation happens here, once.
   - `csrc/include/tetvox/`: header-only `__host__ __device__` procedures (ADR 0009, 0010: `snap`,
     `setup_simplex`, `plane_values`, `owns`, `barycentric`, `row_span` and the interpolation
     procedures below), usable from kernels, the CPU backend and users' own `.cu` files.
     Each procedure is written once for every D.
     `types.hpp` holds the view structs (`MeshView<T, D>`, `ConnectivityView<D>`,
     `SimplexSetupView<T, D>`), `ChannelLayout`,
     `GridShape<D>`, `SimplexStatus`, the concepts `Real` and `SupportedDim`, `default_snap_bits`
     and the bit budget per D (`int64_budget_bits<D>`, `window_bits<D>`); `cpu.hpp` and `cuda.hpp`
     declare the array ops. `cuda.hpp` includes `<cuda_runtime_api.h>`, is installed in every
     configuration and stops with `#error` in a CPU-only build (ADR 0012).
   - `csrc/src/`: kernels and host launchers, compiled into `tetvox_core`, which is exported as the
     CMake target `tetvox::tetvox` (`find_package(tetvox)` or `add_subdirectory`). Consumers of a
     CUDA build enable CUDA and choose the cudart flavour themselves. `cpu.cpp` and `cuda.cu` hold
     the two backends; the private header `common.hpp` (not installed) holds what both need beyond
     the public procedures: the argument checks and their messages, the per-simplex setup body,
     row indexing and the `simplex_id` validity test. The installed internal header
     `tetvox/detail/traversal.hpp` shares grid clipping, voxel indexing and box traversal
     with the public cost template. The private header `cuda_common.cuh` holds launch helpers,
     stream-ordered temporaries and `reduce_in_double`, the zeroed double sums of ops 8 and 10–12.
     `k3_launchers.cuh` defines the row procedure, the simplex batch kernel, the `Launcher` alias
     used by the library and benchmark, and `launch_batches`, which op 12 shares.
   - `interpolation_common.hpp` holds the host checks of ops 7–11 for both backends and
     the per-sample bodies of CPU ops 7 and 9. Both backends check counts, byte sizes,
     layout where applicable and output overlap on the host. This includes all seven setup
     arrays in ops 10–11. CUDA ops 7–11 trust owner and connectivity indices on the device.
     Op 10 also requires every nonnegative owner to name an ok record
     ([ADR 0017](decisions/0017-cuda-interpolation.md)). CPU uses double products and sums.
   - `interpolation_cuda.cu` dispatches the private bodies in `interpolation_kernels.cuh`.
     Ops 7 and 9 compute in the input dtype.
     Each takes the layout and the lanes per sample at compile time. A thread reconstructs
     weights (op 7) and finds the vertex rows once, then processes its channels. Channels
     first, and channels last below a measured channel count, one thread serves a sample.
     Above it, two or four adjacent threads share a sample and split its channels, so
     that a warp touches adjacent elements. Op 9 then adds the lanes' partial sums in a
     fixed tree and runs on whole warps (`for_each_thread` in `cuda_common.cuh`).
   - CUDA op 8 runs one thread per term in sample-major order in both layouts. It widens
     weight and gradient before multiplying and adds with `atomicAdd(double)` into the
     zeroed float64 output or, for float32, a zeroed stream-ordered double temporary
     that a second launch narrows. It tests both launch sizes before its memset
     (`check_launch_size` in `cuda_common.cuh`). See the
     [kernels](knowledge/rasteriser-cuda.md#interpolation-gradients) and the
     [thread mappings and their measurements](knowledge/rasteriser-cuda.md#kernel-tuning-of-ops-79).
   - CUDA [geometry gradients](knowledge/rasteriser-cuda.md#geometry-gradients) use
     `scatter_geometry` for the same two launch checks, stream-ordered zeroing and
     double accumulation as op 8. Op 10 runs one thread per sample, reconstructing
     weights in the input dtype and adding widened products to the owner's corner rows.
     Op 11 runs one thread per simplex, skipping non-ok records before geometry reads
     and sharing one double inverse across the nonzero corner rows. Both operations
     clear a nonempty output directly when there are no inputs to reduce.
   - CPU interpolation ([ADR 0015](decisions/0015-cpu-interpolation.md)) lives in
     `interpolation_cpu.cpp`. It shares the connectivity pre-pass in `cpu_common.hpp` with
     CPU setup. Before writing, it checks counts, layout, array byte sizes against
     `PTRDIFF_MAX`, all connectivity indices and every owner, even for zero channels.
     After validation it loops over samples for ops 7–10 and simplices for op 11
     with OpenMP when available. The vertex and field
     strides are independent. In `tetvox/interpolation.hpp`, `reconstruct_barycentrics`
     rebuilds the full weights from the stored ones and `interpolate_channel` computes
     a weighted sum in local vertex order. Both procedures are callable on host and device.
     `interpolate_vjp_values` scatters weighted field gradients to vertices.
     `interpolate_vjp_bary` takes no weights and computes D dot products per sample,
     widening vertex values before subtraction. Both operations skip unowned samples
     and entirely zero upstream vectors before gathering data.
   - CPU `simplex_moments` rejects owners naming skipped records even for zero gradients,
     then sums weighted barycentric gradients by simplex and corner. Unowned samples
     and entirely zero upstream vectors bypass weight reads. `vertex_grad` checks
     matching simplex counts and all connectivity, then skips non-ok records before
     reading geometry or moments. The shared host/device procedures `simplex_inverse`
     and `corner_position_grad` construct the double inverse once per valid simplex
     and apply `-m @ inverse` to each nonzero corner row. Ops 8, 10 and 11 share one
     CPU scatter loop with relaxed atomic additions to double outputs or an output-sized
     double buffer for float32. Zero inputs bypass scratch after validation and zero
     the output directly. See the [measurements](knowledge/snapping-and-interpolation-error.md#native-cpu-geometry-gradients-phase-2c).
   - CPU op 12 uses `tetvox/accumulate.hpp` for the custom cost and the inner voxel loop.
     `accumulate_cpu.cpp` handles validation, parallel scheduling and the built-in SAMSEG
     cost. Whole simplices own their moment rows. The mask is checked before computing
     barycentrics. The result feeds the existing `vertex_grad` directly.
   - CUDA op 12 ([ADR 0018](decisions/0018-cuda-samseg-cost.md)) has the built-in SAMSEG cost only.
     `accumulate_cuda.cu` holds the host checks, the launch and the read-back of the cost, the
     private `accumulate_kernels.cuh` the traversal. Persistent blocks take K3's batches of
     simplices and handle their rows in rounds of up to 16 per lane. Pass 1 solves the rows and
     counts their selected voxels. Pass 2 deals these voxels to the lanes in equal shares and
     evaluates the cost there. No raster is stored and nothing is written per voxel.
     Arithmetic per voxel is in the input dtype. A lane adds up the moments of its current
     simplex and its cost in double. It adds the moments to the shared double sums when it moves to
     another simplex, and its cost to one of 1,024 slots that the host reads and adds up. A skipped
     simplex or invalid evidence makes the cost `+inf`, and the host then clears the moments.
   - Two private headers belong to op 12. `accumulate_common.hpp` holds the host checks and the
     mixture formula of both backends. `fast_row_span.hpp` returns the spans of `row_span` without
     64-bit divisions. Only the CUDA kernel uses it. `locate` and `rasterize` keep `row_span`. See the
     [measurements](knowledge/samseg-data-term-benchmark.md#the-shipped-operation-phase-5b-measured-2026-12-23).
   - The two raster backends (ADR 0007), `tetvox::cpu::*` (C++, OpenMP if found) and `tetvox::cuda::*`
     (kernels, `cudaStream_t`), use the same header and give bit-identical results on inputs
     supported by both. CUDA ownership has an extra precondition (below).
     The generated `tetvox/config.hpp` exposes the build option `TETVOX_ENABLE_CUDA` (ON by
     default, OFF for CPU only) as `tetvox::cuda_enabled` to consumers. Ops are
     templates `<Real T, std::size_t D>` explicitly instantiated for float and double and for D = 1,
     2, 3; outputs follow the input dtype (ADR 0008–0010). The CUDA twin of each op adds only a
     trailing `cudaStream_t`. Both backends run the same per-row procedure (`row_span`, rows along
     the last axis D − 1): the CPU with OpenMP over simplices, the GPU with K3 (one row per work
     item). Persistent blocks take batches of up to 64 simplices via an atomic counter,
     scan box row counts in shared memory and distribute the rows across 128 threads. The block
     count comes from the kernel's occupancy. Batches shrink on small meshes to target at least
     16 batches per resident block (ADR 0013). K3 allocates only an 8-byte work counter.
   - CUDA ops run on the calling thread's current device and queue work on the caller's stream
     (ADR 0012, 0013, 0017, 0018). `locate`, `rasterize`, `count_claims`, `interpolate`,
     `interpolate_vjp_values`, `interpolate_vjp_bary`, `simplex_moments` and `vertex_grad`
     do not wait.
     `setup_simplices` and `barycentrics` wait for device validation before queuing writes.
     `count_skipped` and `accumulate_samseg` wait for their result. Failed argument checks throw
     `std::invalid_argument` before any output is written. Launch-size errors and
     CUDA failures throw `std::runtime_error`. Temporaries use `cudaMallocAsync` on the stream.
     Outside K3, `for_each_kernel<Body>` launches one thread per index, 128 threads per block.
   - `benchmarks/k3_launchers.cu` builds with `TETVOX_BUILD_BENCHMARKS=ON` (default OFF, requires
     CUDA and zlib). Its `check` mode compares both K3 batch sizes with CPU `rasterize` bit for
     bit. Its `time` mode measures the public CUDA ops on synthetic and local meshes.
     The same build produces the interpolation benchmark for the public CUDA ops
     [7](knowledge/rasteriser-cuda.md#forward-interpolation),
     [8–9](knowledge/rasteriser-cuda.md#gradient-measurements) and
     [10–11](knowledge/rasteriser-cuda.md#geometry-measurements).
     The geometry timings use the CUDA outputs of ops 9 and 10 as fixed inputs.
     The optional `--retain-pool` comparison changes the release threshold for the
     benchmark process. `interpolation_controls` compares wider op 9 reductions,
     op 10 gradient loads and warp grouping, and a whole-simplex zero test for op 11.
     It shares the private kernel bodies with the library.
     `accumulate check` compares `fast_row_span` with `row_span` on random rows, on the host and on
     the device (`row_solver_check.hpp`). `accumulate resources` prints the registers, shared
     memory and resident blocks of every op 12 kernel. The benchmarks share `benchmarks/measure.cuh`
     for reference rasters, storage and timing.
   - [The SAMSEG benchmark](knowledge/samseg-data-term-benchmark.md) compares the public CPU
     operations, experimental CPU and CUDA kernels and the prototype rasterisers on local data.
     `benchmarks/samseg_data_term/build.sh` builds the experiment libraries under the ignored
     `scratch/samseg_bench/`. The project checks cover source formatting. Timings run separately.
     `bench_accumulate.py` times complete evaluations with public CUDA `accumulate_samseg` against
     the prototype and, in 1D and 2D, the generic chain, compares the operation with the CPU and
     reports its pool memory. `cases.py` makes its workloads, at 1 mm and at half the voxel size.
     The Phase 5A and 5A.1 candidates were removed after the last comparison. Commit `49424b8` holds
     them.
   - The [C++ example](../examples/cpp/main.cpp) consumes the installed package in both
     builds. On 1D–3D Kuhn cubes it checks exactly-once ownership and CPU ops 7–11 using
     a two-channel affine field (`float`, channels last). It instantiates op 12 with a
     custom linear cost and compares the resulting moments. CUDA builds also compare all six
     raster ops against CPU results byte for byte, interpolate a channels-first
     coordinate field and compare CUDA ops 8–11 with the CPU results within the example's
     tolerance. `accumulate_samseg` is compared with a closed-form cost and slope on the CPU and,
     in CUDA builds, on the device. `scripts/check.sh` runs the example in
     both builds and both benchmark checks in the CUDA build.
   - `examples/python/` (ADR 0011): runnable Python examples with matplotlib figures, as `# %%`
     cell scripts, run headless by `scripts/check.sh`. Mesh and display helpers live in
     `_common.py` and the two example costs in `_costs.py`.
2. **Bindings** (`csrc/bindings/module.cpp`), built only with `TETVOX_BUILD_PYTHON` (ON under
   scikit-build, OFF in a plain CMake build). Links cudart statically (ADR 0001). A
   nanobind module `tetvox._core` taking DLPack arrays (`nb::ndarray`), so numpy, torch, cupy and
   others work (ADR 0001). One binding per backend and dtype reads D from the array shapes and
   calls the matching instantiation (ADR 0010); nanobind picks the overload from the arrays' device
   and dtype, so mixing CPU and CUDA arrays is a `TypeError`. Every binding ends with an integer
   `stream` (a raw `cudaStream_t`; the CPU overloads ignore it). The CUDA overloads, compiled only
   in a CUDA build, check that all arrays are on one device (`ValueError`) and run the op inside
   the device guard of `csrc/bindings/cuda_device_scope.hpp` (ADR 0012, amendment 2).
   The guard selects the arrays' device and restores the previous one only if it switched
   and that previous device has an active primary context. This avoids creating a context
   on an unused GPU. The guard reads the state through the runtime's driver entry points
   so `_core` can avoid linking the driver library. In `bind_interpolate`, `with_samples`
   and its callback check dimension, sample count, layout and shapes before constructing
   `Backend::Scope`. A malformed shape therefore cannot trigger a switch in the binding.
   `bind_interpolate` binds ops 7–9 and `bind_geometry` binds ops 10–11 for each backend.
   The geometry bindings check all shapes before including the seven setup arrays,
   remaining inputs and output in the device guard. `bind_cost` does the same for op 12. An absent
   mask has no device to check.
   Ops 7–9 infer D from
   the width of `simplices`. Ops 10–12 infer D from the seven setup arrays. Ops 11 and 12
   check the connectivity width. Op 12 takes its full D-dimensional grid from the likelihoods
   and checks any mask against it. Ops 7–10 check matching sample axes of rank 1
   through D and pass a flat sample count to C++. A zero extent makes the count zero before any
   multiplication. Sliced and gathered samples need no original grid coordinates.
3. **Python package** (`src/tetvox/`). Thin: one wrapper per C++ op with the same name, taking
   arrays (not `SimplexMesh`), with `out=` and, without it, allocation for numpy arrays and torch
   tensors (on the input's device; other frameworks pass `out=`); dispatch on device, dtype and D
   happens in `_core` (ADR 0009, 0010). Each op takes `stream: int | None = None`: `None` is
   torch's current stream of the device for torch CUDA tensors, else stream 0 (ADR 0012). With an
   explicit stream, wrappers still allocate torch CUDA outputs on the device's current stream.
   If the writer differs, it waits once on that stream for earlier uses of the storage. Each
   output records the writer (`Tensor.record_stream`) to prevent later reuse until its writes
   finish. Callers handle ordering and lifetime for inputs and `out=`. A torch tensor argument
   that requires grad raises `TypeError` (the ops record no graph). torch stays optional and
   tetvox never imports it. The package also provides the generic container
   `SimplexMesh[F]` (`mesh.py`), the 3D-only `SamsegAtlas[F]` and `load_atlas_npz(dtype=float32)`
   (`samseg.py`, holding a `SimplexMesh` plus samseg model data).
   The `interpolation.py` wrappers allocate the field like `values`,
   ops 8–9 like `grad_field`, op 10 like `grad_bary`, op 11 like `moments` and
   the moments from `accumulate_samseg` like `alphas`, or
   return the supplied `out`. Ops 8 and 11 require `num_vertices` even with caller
   storage. Both field layouts are C-contiguous.
   Before allocating, the wrappers check channel axes and device compatibility.
   They reject mixed devices and CUDA inputs in a CPU-only build, including all setup
   fields. New torch CUDA outputs go through `_prepare_outputs`. The binding enforces device
   and layout rules for direct calls and supplied outputs.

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
          fused path:    setup + grid ──► accumulate_samseg ─► cost, m (T,D+1,D) ──► vertex_grad ──► ∂L/∂v
                         (CPU and CUDA; accumulate<Cost> takes a custom cost on the CPU)
          diagnostic:         count_claims ──► claims per voxel (exactly-once test)
```

- Contract between cost and geometry: per-voxel `∂L/∂π`, reduced to `ḡ` (D floats). Geometry is
  applied once per simplex by `vertex_grad`: `G_i = −A⁻ᵀ m_i` with `m_i = Σ_x π_i ḡ`, where the
  rows of `A⁻¹` come from the snapped record (`p_j = n_j · 2ᵏ/D`), so ownership, π and `∂π/∂v`
  share one geometry (ADR 0006).
- `snap_bits` (k, default 14) is an argument of `setup_simplices` only; every later op reads the
  record.
- The caller sums the data term and `κ·prior`, then applies the boundary condition to the gradient.

### Executable reference for ops 7–11

The [disk example](../examples/python/differentiable_interpolation.py) runs the native CPU
path. It shares one raster and field between two costs. Each cost consumes the field and
active mask and returns a scalar and a field gradient. Op 8 produces the vertex value
gradient independently of ops 9–11, which produce the position gradient. The atlas and
deformation examples make strided slices of IDs and weights contiguous before calling op 7.

The [NumPy reference](../tests/interpolation_reference.py) implements ops 7–11 independently
of the native interpolation code. The [reference tests](../tests/test_interpolation.py) and
[native geometry tests](../tests/test_interpolation_geometry_cpu.py) check both paths against
linear solves, finite differences and the [SAMSEG derivation](knowledge/samseg-math.md#differentiable-interpolation).

The [CUDA chain tests](../tests/test_interpolation_chain_cuda.py) and
[step benchmark](../benchmarks/interpolation_steps.py) share detached Torch
[costs](../examples/python/_cuda_costs.py). The caller intersects ownership with its
mask and writes a field gradient in the chosen layout. The sampled atlas comparison
keeps weight reconstruction in the input dtype and widens the NumPy reference.
Graph replay starts with prepared raster inputs. Trial geometry checks and
the SAMSEG evidence validity check require host results and stay outside capture.

## CUDA ownership and invalid trials

After snapping and skipping, CUDA `locate` and `rasterize` require **at most one claim per voxel
centre**. The tie-break handles shared faces in a valid tiling. Holes are allowed. Multiple
claims race on K3's ordinary stores, so they are unsupported. No winner, ID/weight agreement or
CPU/GPU parity is guaranteed. This is stronger than the original unspecified-result wording of ADR 0008
and ADR 0012. The CPU keeps its relaxed atomic stores and existing semantics. See
[ADR 0014](decisions/0014-cuda-ownership.md).

`setup_simplices` marks nonpositive snapped determinants in `status` and `count_skipped`
reports them. Two identical positively oriented simplices can have zero skips and duplicate
claims. If overlap is possible, run `count_claims` on the setup before ownership rasterisation.

CUDA `accumulate_samseg` has the same precondition. It writes nothing per voxel, so a voxel with two
claims is not a race but counts twice in the cost. A trial with a skipped simplex returns `+inf` and
zero moments without raising, on both backends
([ADR 0005](decisions/0005-scope-and-contracts.md), [ADR 0018](decisions/0018-cuda-samseg-cost.md)).

The geometry ops return no energy. In the generic path, reject folded or collapsed trials
**before** launching ownership rasterisation
([R2 §A2](research/R2-decoupling-cost-from-rasteriser.md#a2-the-deformation-prior-is-a-separate-op)).
A later penalty cannot prevent a write race. The prior and the choice of snapped or original
geometry for its checks remain open.
