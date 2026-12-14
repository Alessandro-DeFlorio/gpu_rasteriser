# The K3 launcher benchmark (ADR 0010 D1, D2, D4; docs/knowledge/rasteriser-cuda.md). Built only
# with TETVOX_BUILD_BENCHMARKS; not installed.
if(NOT TETVOX_CUDA_ENABLED)
  message(FATAL_ERROR "TETVOX_BUILD_BENCHMARKS needs TETVOX_ENABLE_CUDA=ON")
endif()
# Reads compressed .npz meshes (numpy.savez_compressed writes deflated zip entries).
find_package(ZLIB REQUIRED)

# cpu_row_solvers.cpp is built by the C++ compiler, like the library's cpu.cpp, so that the CPU
# timings of the row solvers are those of the library's code.
add_executable(k3_launchers k3_launchers.cu cpu_row_solvers.cpp)
# The candidates live in the library's private headers.
target_include_directories(k3_launchers PRIVATE ${PROJECT_SOURCE_DIR}/csrc/src)
target_compile_definitions(k3_launchers PRIVATE TETVOX_REPOSITORY="${PROJECT_SOURCE_DIR}")
target_link_libraries(k3_launchers PRIVATE tetvox_core ZLIB::ZLIB)
if(TETVOX_HAS_OPENMP)
  target_link_libraries(k3_launchers PRIVATE OpenMP::OpenMP_CXX)
endif()
