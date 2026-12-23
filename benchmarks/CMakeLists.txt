# CUDA benchmarks (ADR 0013, 0017 and 0018). Built only with TETVOX_BUILD_BENCHMARKS.
if(NOT TETVOX_CUDA_ENABLED)
  message(FATAL_ERROR "TETVOX_BUILD_BENCHMARKS needs TETVOX_ENABLE_CUDA=ON")
endif()
# Reads compressed .npz meshes (numpy.savez_compressed writes deflated zip entries).
find_package(ZLIB REQUIRED)

# Escape both characters in the C++ string literal, independently of shell quoting.
string(REPLACE "\\" "\\\\" repository_path "${PROJECT_SOURCE_DIR}")
string(REPLACE "\"" "\\\"" repository_path "${repository_path}")
configure_file(repository.hpp.in repository.hpp @ONLY)

foreach(benchmark IN ITEMS k3_launchers interpolation interpolation_controls accumulate)
  add_executable(${benchmark} ${benchmark}.cu)
  target_include_directories(${benchmark} PRIVATE "${PROJECT_SOURCE_DIR}/csrc/src" "${CMAKE_CURRENT_BINARY_DIR}")
  target_link_libraries(${benchmark} PRIVATE tetvox_core ZLIB::ZLIB)
endforeach()
