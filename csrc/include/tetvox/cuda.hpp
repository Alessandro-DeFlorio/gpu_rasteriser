// CUDA backend of the rasterisation ops (ADR 0007, 0009, 0010, 0012): the twins of tetvox::cpu
// (tetvox/cpu.hpp). Each op has the CPU op's contract plus a required trailing stream, and calls
// the same per-element procedures (tetvox/raster.hpp), so its outputs are bit-identical.
//
// Every pointer is a device pointer on the current device; selecting the device is the caller's
// job. An op queues its work on `stream` and returns; some ops also wait for the stream:
//   - setup_simplices and barycentrics validate on the device and read the result back, so they
//     wait for the stream before they queue their own writes;
//   - count_skipped waits, since it returns host values;
//   - locate and rasterize wait (they read the number of box rows back) before they queue their
//     last kernel. This depends on the K3 launcher, which is still open (ADR 0010 D1);
//   - count_claims never waits.
// Temporary device memory comes from the device's default memory pool, stream-ordered
// (cudaMallocAsync).
//
// Invalid arguments throw std::invalid_argument before any output is written, as on the CPU. A CUDA
// error throws std::runtime_error with the CUDA error string; an error of queued work surfaces at
// a later call that waits.
#pragma once

#include "tetvox/config.hpp"

#if !TETVOX_CUDA_ENABLED
#error "tetvox/cuda.hpp needs a tetvox built with TETVOX_ENABLE_CUDA=ON (see tetvox/config.hpp)"
#endif

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

#include "tetvox/types.hpp"

namespace tetvox::cuda {

// Snaps and classifies every simplex and writes its record (out.num_simplices ==
// mesh.num_simplices). Throws if snap_bits is outside [0, max_snap_bits], num_vertices < 0,
// num_simplices is outside [0, INT32_MAX], or a simplex index is outside [0, num_vertices).
template <Real T, std::size_t D>
void setup_simplices(const MeshView<T, D>& mesh, int snap_bits, const SimplexSetupView<T, D>& out,
                     cudaStream_t stream);

// Number of simplices of each skipped status.
SkippedSimplices count_skipped(const SimplexStatus* status, int64_t num_simplices,
                               cudaStream_t stream);

// simplex_id (shape): the simplex owning each voxel centre, −1 where none does. Throws on a
// negative shape.
template <Real T, std::size_t D>
void locate(const SimplexSetupView<T, D>& s, GridShape<D> shape, int32_t* simplex_id,
            cudaStream_t stream);

// bary (shape, D): π_1..π_D of each voxel centre in the simplex simplex_id names, 0 where
// simplex_id is −1. Throws on a negative shape, or (provisional, ROADMAP) a simplex_id outside
// [−1, num_simplices), naming a simplex whose status is not ok, or naming a simplex whose box does
// not contain the voxel.
template <Real T, std::size_t D>
void barycentrics(const SimplexSetupView<T, D>& s, GridShape<D> shape, const int32_t* simplex_id,
                  T* bary, cudaStream_t stream);

// locate and barycentrics in one pass; equal to them bit for bit.
template <Real T, std::size_t D>
void rasterize(const SimplexSetupView<T, D>& s, GridShape<D> shape, int32_t* simplex_id, T* bary,
               cudaStream_t stream);

// claims (shape): the number of simplices whose inside test holds at each voxel centre
// (diagnostic: 1 everywhere a mesh tiles the grid). Zeroed by the call. Throws on a negative shape.
template <Real T, std::size_t D>
void count_claims(const SimplexSetupView<T, D>& s, GridShape<D> shape, int32_t* claims,
                  cudaStream_t stream);

}  // namespace tetvox::cuda
