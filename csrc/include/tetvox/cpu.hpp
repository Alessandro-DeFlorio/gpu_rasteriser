// CPU rasterisation and interpolation (ADR 0007, 0009, 0010, 0015). Shared procedures live in
// tetvox/raster.hpp and tetvox/interpolation.hpp. Rasterisation gives bit-identical results on
// inputs supported by both backends. See tetvox/cuda.hpp for the CUDA ownership precondition.
//
// Every op is instantiated for float and double and for D = 1, 2, 3 (segments, triangles,
// tetrahedra). Outputs are caller-allocated; each op writes every element of its outputs. Grids are
// C order, axis D−1 fastest: voxel (i_0, …, i_{D−1}) is element
// (…(i_0 · shape[1] + i_1) · shape[2] + …) + i_{D−1}. A SimplexSetupView passed to a consumer is
// trusted to come from setup_simplices on the same mesh. Invalid arguments throw
// std::invalid_argument before any output is written (ADR 0008).
#pragma once

#include <cstddef>
#include <cstdint>

#include "tetvox/types.hpp"

namespace tetvox::cpu {

// Snaps and classifies every simplex and writes its record (out.num_simplices ==
// mesh.num_simplices). Throws if snap_bits is outside [0, max_snap_bits], num_vertices < 0,
// num_simplices is outside [0, INT32_MAX], or a simplex index is outside [0, num_vertices).
template <Real T, std::size_t D>
void setup_simplices(const MeshView<T, D>& mesh, int snap_bits, const SimplexSetupView<T, D>& out);

// Number of simplices of each skipped status.
SkippedSimplices count_skipped(const SimplexStatus* status, int64_t num_simplices);

// simplex_id (shape): the simplex owning each voxel centre, −1 where none does. Throws on a
// negative shape.
template <Real T, std::size_t D>
void locate(const SimplexSetupView<T, D>& s, GridShape<D> shape, int32_t* simplex_id);

// bary (shape, D): π_1..π_D of each voxel centre in the simplex simplex_id names, 0 where
// simplex_id is −1. Throws on a negative shape, or (provisional, ROADMAP) a simplex_id outside
// [−1, num_simplices), naming a simplex whose status is not ok, or naming a simplex whose box does
// not contain the voxel.
template <Real T, std::size_t D>
void barycentrics(const SimplexSetupView<T, D>& s, GridShape<D> shape, const int32_t* simplex_id,
                  T* bary);

// locate and barycentrics in one pass; equal to them bit for bit.
template <Real T, std::size_t D>
void rasterize(const SimplexSetupView<T, D>& s, GridShape<D> shape, int32_t* simplex_id, T* bary);

// claims (shape): the number of simplices whose inside test holds at each voxel centre
// (diagnostic: 1 everywhere a mesh tiles the grid). Zeroed by the call. Throws on a negative shape.
template <Real T, std::size_t D>
void count_claims(const SimplexSetupView<T, D>& s, GridShape<D> shape, int32_t* claims);

// Interpolate values (num_vertices, num_channels) on a full raster or a selection of samples.
// simplex_id (num_samples) and bary (num_samples, D) must describe the same samples in order.
// field is (num_samples, num_channels) for last or (num_channels, num_samples) for first.
// For ops 7–11, overlap of any nonempty output with any input (including setup arrays) throws
// before writes. Unowned samples (-1) give zeros. Empty arrays are valid.
// Checks counts, size products, layout, connectivity and owner ranges before writing.
template <Real T, std::size_t D>
void interpolate(const int32_t* simplex_id, const T* bary, const ConnectivityView<D>& connectivity,
                 const T* values, int64_t num_samples, int64_t num_channels, ChannelLayout layout,
                 T* field);

// Both VJPs take grad_field in the layout of field above, with the same validation and disjoint
// storage requirements. Unowned samples and exactly zero upstream vectors contribute nothing.
// Scatter pi_j * grad_field to grad_values (num_vertices, num_channels), overwriting unused rows
// with zeros. Parallel additions can vary in their last bits. For nonempty samples float uses
// a double scratch array of the output shape. Double accumulates directly into grad_values.
template <Real T, std::size_t D>
void interpolate_vjp_values(const int32_t* simplex_id, const T* bary,
                            const ConnectivityView<D>& connectivity, const T* grad_field,
                            int64_t num_samples, int64_t num_channels, ChannelLayout layout,
                            T* grad_values);

// Write grad_bary (num_samples, D) from differences between vertex values (num_vertices,
// num_channels) dotted with grad_field. No weights are needed. Zero channels give all zeros.
template <Real T, std::size_t D>
void interpolate_vjp_bary(const int32_t* simplex_id, const ConnectivityView<D>& connectivity,
                          const T* values, const T* grad_field, int64_t num_samples,
                          int64_t num_channels, ChannelLayout layout, T* grad_bary);

// Both geometry reductions require disjoint outputs and matching state from the same raster.
// Each overwrites every element, accumulates in double (one output-sized double buffer for float
// with nonempty work), and checks counts and byte sizes before writing. Parallel sums can vary
// in their last bits.
//
// Sum pi_j * grad_bary by owner and corner into moments (num_simplices, D + 1, D).
// bary and grad_bary are (num_samples, D). Checks all owners, including for zero gradients,
// rejecting IDs outside [-1, num_simplices) or naming a skipped simplex. Unowned samples and
// entirely zero gradients contribute nothing. Empty and skipped simplex rows are zero.
template <Real T, std::size_t D>
void simplex_moments(const SimplexSetupView<T, D>& setup, const int32_t* simplex_id, const T* bary,
                     const T* grad_bary, int64_t num_samples, T* moments);

// Scatter -A^-T m from moments (num_simplices, D + 1, D) into grad_positions (num_vertices, D).
// Requires matching simplex counts and valid indices even for skipped simplices. Skipped records
// and entirely zero corner rows contribute nothing. Unused vertex rows are zero.
template <Real T, std::size_t D>
void vertex_grad(const SimplexSetupView<T, D>& setup, const ConnectivityView<D>& connectivity,
                 const T* moments, T* grad_positions);

// Fused SAMSEG data term. alphas (N, C), likelihoods (*shape, C) or (C, *shape),
// optional mask (*shape, nullptr selects all), output moments (S, D+1, D) for vertex_grad.
// Each owned, selected voxel contributes -log(evidence_floor + sum_j pi_j * (alpha_j . l)).
// Requires a finite nonnegative floor and at most one owner per voxel. Skipped simplices or
// nonpositive/nonfinite active evidence yield +inf and zero moments. See tetvox/accumulate.hpp
// for the custom-cost template.
template <Real T, std::size_t D>
double accumulate_samseg(const SimplexSetupView<T, D>& setup, GridShape<D> shape,
                         const ConnectivityView<D>& connectivity, const T* alphas,
                         const T* likelihoods, int64_t num_channels, ChannelLayout layout,
                         const bool* mask, double evidence_floor, T* moments);

}  // namespace tetvox::cpu
