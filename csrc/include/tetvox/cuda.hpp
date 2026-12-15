// CUDA backend of the rasterisation ops (ADR 0007, 0009, 0010, 0012): the twins of tetvox::cpu
// (tetvox/cpu.hpp). Each op takes a required trailing stream. The shared per-element procedures
// (tetvox/raster.hpp) give bit-identical results on inputs supported by both backends.
//
// CUDA ownership precondition for locate and rasterize (unchecked). After snapping and skipping,
// at most one simplex may claim each voxel centre. Holes are allowed. The tie-break resolves
// shared faces in a valid tiling. Multiple claims cause concurrent writes and are unsupported.
// There is no guarantee of a winner, agreement between IDs and weights, or parity with the CPU.
// If needed, check count_claims on the setup before launching either op.
//
// All pointers and the trailing stream must belong to the caller's current CUDA device.
// locate, rasterize and count_claims queue work without waiting for the stream. setup_simplices
// and barycentrics wait for validation before queuing writes. count_skipped waits for its result.
// Read outputs on the same stream or synchronise before using them elsewhere.
//
// Temporaries use cudaMallocAsync on the stream. K3 needs just an 8-byte work counter. After a
// synchronisation the first allocation costs about 0.115 ms of host time on the benchmark GPU.
// tetvox leaves the default memory pool settings unchanged (ADR 0013).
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

// Number of simplices of each skipped status, including nonpositive snapped determinants
// (inverted). Zero skips cannot rule out overlap, e.g. two identical positive simplices.
SkippedSimplices count_skipped(const SimplexStatus* status, int64_t num_simplices,
                               cudaStream_t stream);

// simplex_id (shape): the simplex owning each voxel centre, −1 where none does. Requires at most
// one claim per centre (see above). Throws on a negative shape.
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

// locate and barycentrics in one pass, equal to them bit for bit under the same ownership
// precondition as locate.
template <Real T, std::size_t D>
void rasterize(const SimplexSetupView<T, D>& s, GridShape<D> shape, int32_t* simplex_id, T* bary,
               cudaStream_t stream);

// claims (shape): the number of simplices whose inside test holds at each voxel centre
// (1 everywhere a mesh tiles the grid). Supports overlaps. Zeroed by the call. Throws on a
// negative shape.
template <Real T, std::size_t D>
void count_claims(const SimplexSetupView<T, D>& s, GridShape<D> shape, int32_t* claims,
                  cudaStream_t stream);

}  // namespace tetvox::cuda
