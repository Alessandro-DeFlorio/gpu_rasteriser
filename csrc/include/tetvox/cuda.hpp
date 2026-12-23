// CUDA rasterisation, interpolation and the fused SAMSEG cost (ADR 0007, 0009, 0010, 0012, 0017,
// 0018). Each op takes a required trailing stream. Rasterisation gives bit-identical results on
// both backends.
//
// CUDA ownership precondition for locate, rasterize and accumulate_samseg (unchecked). After
// snapping and skipping, at most one simplex may claim each voxel centre. Holes are allowed. The
// tie-break resolves shared faces in a valid tiling. Multiple claims are unsupported. In locate and
// rasterize they cause concurrent writes, with no guarantee of a winner, agreement between IDs and
// weights, or parity with the CPU. accumulate_samseg counts such a voxel once per claim. If needed,
// check count_claims on the setup before launching any of them.
//
// All pointers and the trailing stream must belong to the caller's current CUDA device.
// locate, rasterize, count_claims, interpolate, interpolate_vjp_values, interpolate_vjp_bary,
// simplex_moments and vertex_grad queue work without waiting for the stream.
// setup_simplices and barycentrics wait for validation before queuing writes.
// count_skipped and accumulate_samseg wait for their result, so a CUDA graph cannot capture them.
// Read outputs on the same stream or synchronise before using them elsewhere.
//
// Index precondition (unchecked, ADR 0017 and 0018). interpolate, its gradients and
// accumulate_samseg trust simplex_id in [-1, num_simplices) and every connectivity index in
// [0, num_vertices). Every nonnegative simplex_id passed to simplex_moments must name an ok
// record. An invalid index can read or write out of bounds.
// For double sums (interpolate_vjp_values, simplex_moments, vertex_grad, accumulate_samseg), a
// result is unspecified if its finite terms can overflow DBL_MAX in some addition order (ADR 0017).
//
// Temporaries use cudaMallocAsync on the stream. K3 needs just an 8-byte work counter and float
// scatters need one double per output element. accumulate_samseg needs both and 8 KiB for the
// cost. After a synchronisation the first allocation costs about 0.115 ms of host time on the
// benchmark GPU. tetvox leaves the default memory pool settings unchanged (ADR 0013).
//
// Failed host checks throw std::invalid_argument before any output is written, as on the CPU. A
// CUDA error throws std::runtime_error with the CUDA error string; an error of queued work surfaces
// at a later call that waits.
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

// Interpolate (num_vertices, num_channels) values at the supplied samples on stream without
// waiting. The caller guarantees simplex_id in [-1, num_simplices) and all connectivity indices
// in [0, num_vertices). Invalid device indices are unchecked and can cause out-of-bounds reads.
// As on CPU, field is (num_samples, num_channels) for last or (num_channels, num_samples) for
// first. Overlap with any input throws before launch. Unowned samples give positive zero.
// Reconstruct pi_0, multiply and sum in T, allowing FMA (ADR 0017).
template <Real T, std::size_t D>
void interpolate(const int32_t* simplex_id, const T* bary, const ConnectivityView<D>& connectivity,
                 const T* values, int64_t num_samples, int64_t num_channels, ChannelLayout layout,
                 T* field, cudaStream_t stream);

// Both gradients take grad_field in the layout of field above, under the same index precondition,
// and overwrite their whole output. Overlap of the output with any input throws before launch.
// Unowned samples and entirely zero upstream vectors contribute nothing, even with nonfinite data.
//
// Scatter pi_j * grad_field to grad_values (num_vertices, num_channels), with positive zero rows
// for unused vertices. Reconstruct pi_0 in T, then widen both factors and add atomically in double.
// Additions arrive in any order, so the last bits can vary between calls. Double sums directly
// in grad_values. Float sums in a zeroed temporary of num_vertices * num_channels doubles and is
// rounded once. Throws std::runtime_error before any write if num_samples * num_channels or
// num_vertices * num_channels exceeds one launch (128 * (2^31 - 1) threads).
template <Real T, std::size_t D>
void interpolate_vjp_values(const int32_t* simplex_id, const T* bary,
                            const ConnectivityView<D>& connectivity, const T* grad_field,
                            int64_t num_samples, int64_t num_channels, ChannelLayout layout,
                            T* grad_values, cudaStream_t stream);

// Write grad_bary (num_samples, D) from differences between vertex values (num_vertices,
// num_channels) dotted with grad_field. Differences, products and sums use T and allow FMA, so
// float results can differ from the CPU's widened sums (ADR 0017). Deterministic. No weights
// are read. Zero channels give all zeros.
template <Real T, std::size_t D>
void interpolate_vjp_bary(const int32_t* simplex_id, const ConnectivityView<D>& connectivity,
                          const T* values, const T* grad_field, int64_t num_samples,
                          int64_t num_channels, ChannelLayout layout, T* grad_bary,
                          cudaStream_t stream);

// Geometry gradients require matching setup and raster data under the index precondition
// above. Each overwrites its output and rejects overlap with any input, including all seven
// setup fields. Both scatter atomically in double (order may vary), directly into double
// outputs or into a zeroed double temporary for float outputs, rounded once. Both launch
// counts below must fit one launch each, even for double, or std::runtime_error is thrown
// before any write.
//
// Sum pi_j * grad_bary into moments (num_simplices, D + 1, D). Reconstruct pi_0 in T, then
// widen both factors. Unowned samples and entirely zero grad_bary rows contribute nothing.
// Empty and skipped simplex rows are positive zero. Launch counts: num_samples and
// num_simplices * (D + 1) * D.
template <Real T, std::size_t D>
void simplex_moments(const SimplexSetupView<T, D>& setup, const int32_t* simplex_id, const T* bary,
                     const T* grad_bary, int64_t num_samples, T* moments, cudaStream_t stream);

// Apply -A^-T to each nonzero corner row of moments in double and scatter to grad_positions
// (num_vertices, D). Skip non-ok records. Unused vertices receive positive zero. The setup and
// connectivity counts must agree. Launch counts: num_simplices and num_vertices * D.
template <Real T, std::size_t D>
void vertex_grad(const SimplexSetupView<T, D>& setup, const ConnectivityView<D>& connectivity,
                 const T* moments, T* grad_positions, cudaStream_t stream);

// Fused SAMSEG data term, with the arguments and meaning of cpu::accumulate_samseg. alphas (N, C),
// likelihoods (*shape, C) or (C, *shape), optional mask (*shape, nullptr selects all), output
// moments (S, D+1, D) for vertex_grad. Returns the cost, the sum over owned, selected voxels of
// -log(evidence_floor + sum_j pi_j * (alpha_j . l)). No raster is stored.
//
// Skipped simplices, nonpositive or nonfinite evidence and a nonfinite total return +inf and zero
// moments. The caller guarantees at most one claim per voxel and valid connectivity indices (both
// unchecked, see above). Waits for the stream and cannot be captured in a CUDA graph.
//
// Arithmetic per voxel is in T and allows FMA, unlike on the CPU, which widens. Cost and moments
// are summed in double and moments rounded once. Additions arrive in any order, so the last digits
// of both can vary between calls. Throws std::invalid_argument before any write for the CPU's
// conditions other than a bad vertex index, for overlap of moments with any input, and for a floor
// that T turns infinite or, unless it is zero, into zero (1e39 and 1e-300 for float). The CPU
// accepts such floors.
//
// Channels last is faster with many classes: at 44 classes and float32, channels first takes about
// 2 to 7 times as long, depending on the GPU and the grid (docs/knowledge/
// samseg-data-term-benchmark.md).
template <Real T, std::size_t D>
double accumulate_samseg(const SimplexSetupView<T, D>& setup, GridShape<D> shape,
                         const ConnectivityView<D>& connectivity, const T* alphas,
                         const T* likelihoods, int64_t num_channels, ChannelLayout layout,
                         const bool* mask, double evidence_floor, T* moments, cudaStream_t stream);

}  // namespace tetvox::cuda
