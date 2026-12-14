# tetvox

Fast, watertight, differentiable CUDA voxeliser for simplicial meshes in 1D, 2D and 3D: segments,
triangles and tetrahedra (e.g. samseg probabilistic atlases). Every voxel (or pixel) is assigned to
exactly one simplex, together with its barycentric coordinates. This turns the mesh into a
piecewise-linear interpolator whose output is differentiable with respect to vertex positions and
vertex values.

Status: early development. See [docs/ROADMAP.md](docs/ROADMAP.md).

## Install

Requirements: an NVIDIA GPU, a CUDA toolkit (nvcc ≥ 12) on `PATH`, CMake ≥ 3.26, Python ≥ 3.10.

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
See [examples/cpp](examples/cpp).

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
