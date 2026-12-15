# tetvox

Fast, watertight, differentiable CUDA voxeliser for simplicial meshes in 1D, 2D and 3D: segments,
triangles and tetrahedra (e.g. samseg probabilistic atlases). Every voxel (or pixel) is assigned to
exactly one simplex, together with its barycentric coordinates. This turns the mesh into a
piecewise-linear interpolator whose output is differentiable with respect to vertex positions and
vertex values.

Status: early development. See [docs/ROADMAP.md](docs/ROADMAP.md).

## Install

The default build needs an NVIDIA GPU, a CUDA toolkit (nvcc ≥ 12) on `PATH`, CMake ≥ 3.26 and
Python ≥ 3.10. For CPU only, use `pip install . -Ccmake.define.TETVOX_ENABLE_CUDA=OFF`.

```bash
pip install .
```

By default the extension is compiled for the GPU(s) in the build machine. For a portable build, run:

```bash
pip install . -Ccmake.define.CMAKE_CUDA_ARCHITECTURES="75;80;86;89;90;120"
```

### From C++/CUDA

The library can be used without Python. A plain CMake build skips the Python module:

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

`locate`, `rasterize` and `count_claims` queue work without waiting. `setup_simplices` and
`barycentrics` wait for validation before queuing writes. `count_skipped` waits for its result.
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
The ops raise `TypeError` for tensors with `requires_grad=True`. Use `tensor.detach()` for a
computation outside autograd.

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
