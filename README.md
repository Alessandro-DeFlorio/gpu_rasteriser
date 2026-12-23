# tetvox

Fast, watertight, differentiable CUDA voxeliser for simplicial meshes in 1D, 2D and 3D: segments,
triangles and tetrahedra (e.g. samseg probabilistic atlases). For a valid tiling, each voxel
centre in the domain has one owning simplex and a set of barycentric coordinates. This gives a
piecewise-linear interpolator whose output is differentiable with respect to vertex positions and
vertex values.

Native CPU and CUDA operations cover rasterisation, forward interpolation and its gradients
for vertex values, stored weights and vertex positions in 1D, 2D and 3D. The
[differentiable interpolation example](examples/python/differentiable_interpolation.py) uses
the native CPU operations in float64 to interpolate one field and compute position and value
gradients for both SAMSEG and half-squared error. A
[fused operation](#fit-positions-with-the-fused-samseg-cost) evaluates the SAMSEG cost and its position
moments in one pass over the voxels, on CPU or CUDA. The [CUDA pilot](benchmarks/interpolation_steps.py)
uses detached Torch tensors and explicit gradients. Run
`python benchmarks/interpolation_steps.py disk` from the checkout with CUDA Torch.
See the [derivation](docs/knowledge/samseg-math.md#differentiable-interpolation),
[measurements](docs/knowledge/cuda-interpolation-integration.md) and [roadmap](docs/ROADMAP.md).

## Install

The default Python build needs an NVIDIA GPU, **CUDA Toolkit ≥ 12.5** with `nvcc` on `PATH`,
CMake ≥ 3.26 and Python ≥ 3.10. For a CPU-only build without CUDA, use
`pip install . -Ccmake.define.TETVOX_ENABLE_CUDA=OFF`.

```bash
pip install .
```

By default the extension is compiled for the GPU(s) in the build machine. For a portable build, run:

```bash
pip install . -Ccmake.define.CMAKE_CUDA_ARCHITECTURES="75;80;86;89;90;120"
```

### From C++/CUDA

The library can be used without Python. A plain CMake build skips the Python module and its
CUDA Toolkit 12.5 minimum.

```bash
cmake -S . -B build/cpp -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpp
cmake --install build/cpp --component cpp --prefix <prefix>
```

```cmake
project(my_app LANGUAGES CXX CUDA)   # CUDA must be enabled
find_package(tetvox REQUIRED)        # with -DCMAKE_PREFIX_PATH=<prefix>
target_link_libraries(my_app PRIVATE tetvox::tetvox)
```

`add_subdirectory` works too. Your project chooses the CUDA runtime (`CMAKE_CUDA_RUNTIME_LIBRARY`).
Include `<tetvox/cuda.hpp>` for `tetvox::cuda::*`. Each op takes the same arguments as its
`tetvox::cpu` counterpart plus a trailing `cudaStream_t`. Select the device that owns the buffers
and stream before calling. See the [C++ example](examples/cpp/main.cpp).

`locate`, `rasterize`, `count_claims`, `interpolate` and all four interpolation gradients
queue work without waiting. `setup_simplices` and
`barycentrics` wait for validation before queuing writes. `count_skipped` and `accumulate_samseg`
wait for their result.
Use outputs on the same stream or synchronise first. After a synchronisation, the first temporary
allocation cost about 0.115 ms of host time on our GPU. tetvox leaves the default pool unchanged.

### From Python

```python
setup = tetvox.setup_simplices(positions, simplices)
simplex_id, bary = tetvox.rasterize(setup, shape)
```

The arrays select CPU or CUDA. Keep all arrays on one device. Outputs follow the input framework
and device for NumPy and torch. Pass `out=` to reuse buffers or use other DLPack arrays.
CUDA calls follow torch’s current stream for torch tensors and use stream 0 otherwise.
Pass `stream=s.cuda_stream` to select a torch stream explicitly. CPU calls ignore `stream=`.
For torch outputs allocated by tetvox, a different writer stream waits for earlier uses of the
storage on the current stream. Recording the writer prevents premature reuse if you drop the
outputs. Order access to inputs and `out=` buffers yourself and keep them alive through the call's
queued work. Wait for the writer before reading results on another stream.
The ops raise `TypeError` for tensors with `requires_grad=True`. Use `tensor.detach()` for a
computation outside autograd.

Writes to torch `out=` buffers bypass PyTorch's version counters. Keep any storage needed
for backward intact until backward finishes, even if the buffer itself requires no gradients.
Detached tensors still share storage with the original tensor.

For torch inputs and outputs, use tensors with `is_neg() == False`. The kernels access raw
storage and cannot apply a lazy negative flag. Use `tensor.resolve_neg()` for inputs and
pass a regular writable tensor for `out=`.

### Interpolate on CPU or CUDA

For fixed geometry, reuse the owner IDs and weights as the vertex values change.

```python
field = tetvox.interpolate(simplex_id, bary, simplices, values)
tetvox.interpolate(simplex_id, bary, simplices, updated_values, out=field)
```

For `values` of shape `(N, C)` and IDs of shape `G`, the result has shape `(*G, C)`.
Use `channel_axis=0` for `(C, *G)`. The barycentric array always has shape `(*G, D)`.
G can have one through D axes, including a slice or a vector of selected samples.
Use C-contiguous arrays and make any slice copies explicitly. Match the dtype of
`values` to `bary` (float32 or float64). With mixed CPU inputs, allocation follows
`values`. Interpolation and its four gradient operations reject any byte overlap
between `out` and a nonempty input, including setup arrays.

**CUDA index precondition.** Use IDs and weights from the same raster, keep its
connectivity intact and supply one value row per vertex. For custom samples,
ensure `-1 <= simplex_id < len(simplices)` and `0 <= simplices < len(values)`
elementwise. CPU interpolation checks these ranges. CUDA interpolation trusts them
to stay asynchronous, so an invalid index can read outside an array. With prepared
inputs and `out=`, you can capture and replay the interpolation in a CUDA graph.

Unowned samples give zero. Use `simplex_id >= 0` to distinguish them from owned
samples whose interpolated value is zero. Both backends reconstruct the first weight
in the input dtype without clamping. The CPU computes weighted sums in double precision.
CUDA uses the input dtype and allows fused multiply-adds. For cancellation or very
small contributions, use float64 throughout. See the [accuracy and timing results](docs/knowledge/rasteriser-cuda.md#forward-interpolation).

### Compute gradients

Given a loss gradient `grad_field` in the same layout and dtype as `field`, request
either derivative independently on CPU or CUDA. Use the same values that produced the field.

```python
grad_values = tetvox.interpolate_vjp_values(
    simplex_id, bary, simplices, grad_field, num_vertices=len(updated_values)
)  # (N, C)
grad_bary = tetvox.interpolate_vjp_bary(
    simplex_id, simplices, updated_values, grad_field
)  # (*G, D)
```

Both calls allocate like `grad_field` or overwrite `out=`. Pass `num_vertices` even
when reusing a value gradient. Unowned samples and entirely zero upstream vectors
contribute zero. Parallel addition order can affect the last bits of `grad_values`.

On CUDA both calls are asynchronous and trust the same
[index precondition](#interpolate-on-cpu-or-cuda) as `interpolate`. An invalid index
can also write outside `grad_values`. Both backends sum `grad_values` in double
precision. For float32 arrays CUDA takes a temporary buffer of N × C doubles from the
device's default memory pool. CUDA computes `grad_bary` in the input dtype with fused
multiply-adds, as it does the field, and repeats it bit for bit. The CPU widens to
double first. See the [accuracy and timing results](docs/knowledge/rasteriser-cuda.md#interpolation-gradients).

To differentiate positions, pass `grad_bary` through the two geometry operations
using the setup and connectivity that produced the raster. Keep all arrays on the same
device. You can omit `interpolate_vjp_values` when only positions change.

```python
moments = tetvox.simplex_moments(setup, simplex_id, bary, grad_bary)  # (S, D + 1, D)
grad_positions = tetvox.vertex_grad(
    setup, simplices, moments, num_vertices=len(positions)
)  # (N, D)
```

The derivative holds ownership fixed at the snapped geometry. At a shared face
it uses the selected simplex's slope. `simplex_moments` ignores unowned samples and
entirely zero gradients. `vertex_grad` ignores skipped records and entirely zero
corner rows, and writes zeros for unused vertices. Both calls overwrite `out=` or
allocate like `grad_bary` and `moments`, respectively. Pass `num_vertices` even with `out=`.

**CUDA preconditions.** Both operations are asynchronous. For `simplex_moments`,
each ID must be −1 or name an in-range simplex with status `OK`, even for zero
gradients. For `vertex_grad`, every index must lie in `[0, num_vertices)`, including
on skipped rows. CPU checks these conditions. CUDA trusts them, so invalid indices
can cause out-of-bounds writes.

Both operations widen products and sums to double. CUDA uses double atomics and, for
nonempty float32 reductions, a temporary of S × (D + 1) × D or N × D doubles, respectively.
Parallel additions can change the last bits. For float64 scatters, including
`interpolate_vjp_values`, a result is unspecified if the finite terms can overflow
in some addition order. See the [CPU measurements](docs/knowledge/snapping-and-interpolation-error.md#native-cpu-geometry-gradients-phase-2c)
and [CUDA measurements](docs/knowledge/rasteriser-cuda.md#geometry-gradients).

### Fit positions with the fused SAMSEG cost

For fixed vertex alphas and a moving mesh, evaluate the cost and its position
derivative on CPU or CUDA without allocating a raster or channel fields.

```python
import math

setup = tetvox.setup_simplices(positions, simplices)
cost, moments = tetvox.accumulate_samseg(
    setup, simplices, alphas, likelihoods, mask=mask, evidence_floor=0.0
)
if math.isfinite(cost):
    grad_positions = tetvox.vertex_grad(setup, simplices, moments, num_vertices=len(positions))
```

`alphas` has shape `(N, C)`. The likelihoods have shape `(*grid, C)` or `(C, *grid)`
with `channel_axis=0`. The optional boolean mask has shape `grid`. Use float32 or
float64 arrays of one dtype on one device and a mesh with at most one owner per voxel.
Reuse moments with `out=moments`. The required `evidence_floor` is added to each active
mixture. Zero preserves the unfloored objective. Reject infinite costs, which indicate
skipped simplices or invalid evidence. Such calls clear the moments.

**On CUDA** the call waits for the stream, because the cost is a Python float, and cannot be
captured in a CUDA graph. It trusts the vertex indices and the
[ownership precondition](#cuda-ownership). It computes each voxel in the input dtype and adds up
in double, so a positive floor that is infinite or zero in float32 raises `ValueError`.
Keep the channels last when there are many: at 44 classes channels first took about 2 to 8 times
as long. On a laptop GPU, setup, cost and gradient of a real seven-class problem took 7 ms on a
1 mm grid and 29 ms at 0.5 mm, about half the time of the CUDA prototype. See the
[measurements](docs/knowledge/samseg-data-term-benchmark.md#the-shipped-operation-phase-5b-measured-2026-12-23).

For reusable fields or gradients of the alphas, use the generic operations above.
C++ callers can [supply a compiled voxel cost](docs/decisions/0016-cpu-accumulation.md)
on the CPU with `<tetvox/accumulate.hpp>`.

## CUDA ownership

`locate`, `rasterize` and `accumulate_samseg` require **at most one claim per voxel centre** among
the simplices remaining after snapping and skipping. Holes are allowed. The tie-break handles shared
faces in a valid tiling. Multiple claims are unsupported. In `locate` and `rasterize` they cause
concurrent writes, without a guarantee of a winner, agreement between IDs and weights, or parity
with the CPU. `accumulate_samseg` counts such a voxel once per claim.

`setup_simplices` flags nonpositive snapped determinants and `count_skipped` reports them.
Two identical positively oriented simplices can both pass and claim the same centres. If
overlap is possible, run `count_claims(setup, shape)` **before** any of these ops and check
for counts above 1.

`accumulate_samseg` returns `+inf` when a simplex was skipped. The geometry ops return no energy, so
in the generic path reject a folded or collapsed trial before launching ownership rasterisation. A
penalty applied afterwards cannot prevent the write race.

## Accuracy

Watertightness is exact: each vertex is snapped once to a multiple of 2⁻ᵏ voxel (`snap_bits`,
default k = 14), and ownership is then decided in exact integer arithmetic. Barycentrics and
gradients use the same snapped mesh, so the interpolated field is that of a mesh whose vertices
moved by at most 2⁻⁽ᵏ⁺¹⁾ voxel per axis. Its error at a voxel is at most ‖∇g‖₁ · 2⁻⁽ᵏ⁺¹⁾, where
∇g is the gradient of the field in the simplices around it (about 1.5e-5 for a unit gradient at
k = 14), plus the float rounding of the barycentrics. The field is a step function of the vertex
positions, with steps at 2⁻ᵏ voxel. A larger `snap_bits` (up to 24) halves the error per bit,
but in 3D it also shrinks the largest simplex the exact test accepts (1024 voxels per axis at
k = 14, 128 at k = 19, 8 at k = 24); larger simplices are skipped and reported. See
[docs/knowledge/snapping-and-interpolation-error.md](docs/knowledge/snapping-and-interpolation-error.md)
and [examples/python/snapping_error.py](examples/python/snapping_error.py).

## Development

```bash
conda env create -f environment.yml
conda activate tetvox-dev
pip install --no-build-isolation -ve .   # editable: C++/CUDA is rebuilt automatically on import
scripts/check.sh                          # ruff, mypy --strict, clang-format, examples, pytest
```

Runnable Python examples with figures are in [examples/python](examples/python).

## License

MIT
