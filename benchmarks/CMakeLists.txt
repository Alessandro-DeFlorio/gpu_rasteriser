# The K3 launcher benchmark (ADR 0010 D4, ADR 0013; docs/knowledge/rasteriser-cuda.md). Built only
# with TETVOX_BUILD_BENCHMARKS; not installed.
if(NOT TETVOX_CUDA_ENABLED)
  message(FATAL_ERROR "TETVOX_BUILD_BENCHMARKS needs TETVOX_ENABLE_CUDA=ON")
endif()
# Reads compressed .npz meshes (numpy.savez_compressed writes deflated zip entries).
find_package(ZLIB REQUIRED)

# Escape both characters in the C++ string literal, independently of shell quoting.
string(REPLACE "\\" "\\\\" repository_path "${PROJECT_SOURCE_DIR}")
string(REPLACE "\"" "\\\"" repository_path "${repository_path}")
configure_file(repository.hpp.in repository.hpp @ONLY)

add_executable(k3_launchers k3_launchers.cu)
target_include_directories(k3_launchers PRIVATE "${PROJECT_SOURCE_DIR}/csrc/src" "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(k3_launchers PRIVATE tetvox_core ZLIB::ZLIB)
