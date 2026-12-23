// Host checks and the per-voxel mixture of op 12, shared by the CPU and CUDA backends (ADRs 0016
// and 0018). Private to the library: not installed.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "common.hpp"

namespace tetvox::detail {

// The cost of a rejected trial: a skipped simplex, or a mixture or total that is not finite.
inline constexpr double rejected = std::numeric_limits<double>::infinity();

// The number of voxels of the grid. Throws on a negative extent or if the number overflows.
template <std::size_t D>
int64_t checked_voxels(GridShape<D> shape) {
  check_shape(shape);
  if (std::find(shape.begin(), shape.end(), 0) != shape.end()) {
    return 0;
  }
  int64_t count = 1;
  for (const int64_t extent : shape) {
    if (count > PTRDIFF_MAX / extent) {
      throw std::invalid_argument("grid size overflow");
    }
    count *= extent;
  }
  return count;
}

// The host checks of every fused cost. Returns the number of voxels. Only the CPU also validates
// the contents of the connectivity.
template <Real T, std::size_t D>
int64_t check_accumulate(const SimplexSetupView<T, D>& setup, GridShape<D> shape,
                         const ConnectivityView<D>& connectivity) {
  const int64_t count = setup.num_simplices;
  check_connectivity_counts(connectivity.num_vertices, connectivity.num_simplices);
  if (count != connectivity.num_simplices) {
    throw std::invalid_argument("setup and simplices disagree on the number of simplices");
  }
  // Normals are the widest setup array. The double sums of the CUDA moments are as large.
  check_size<int64_t>(count, (D + 1) * D);
  check_size<int32_t>(count, D + 1);
  return checked_voxels(shape);
}

// The host checks of the SAMSEG cost's own arguments. Returns the number of voxels.
template <Real T, std::size_t D>
int64_t check_samseg(GridShape<D> shape, int64_t num_vertices, int64_t num_channels,
                     ChannelLayout layout, double evidence_floor) {
  if (num_channels < 0) {
    throw std::invalid_argument("num_channels must be nonnegative");
  }
  if (layout != ChannelLayout::last && layout != ChannelLayout::first) {
    throw std::invalid_argument("invalid channel layout");
  }
  if (evidence_floor < 0 || !std::isfinite(evidence_floor)) {
    throw std::invalid_argument("evidence_floor must be finite and nonnegative");
  }
  const int64_t voxels = checked_voxels(shape);
  check_size<T>(voxels, num_channels);
  check_size<T>(num_vertices, num_channels);
  return voxels;
}

// The cost -log z of one voxel's mixture z = floor + sum_j pi_j l_j and its derivatives
// (l_0 - l_m) / z with respect to pi_1..pi_D. l_j is the product of corner j's alphas with the
// likelihoods. A nonpositive or nonfinite z gives `rejected` and zeros. Z is the type of the
// mixture, its logarithm and the division: double on the CPU, the input dtype on CUDA (ADR 0018,
// decision 7). Result is an aggregate of the cost, a double, and the D derivatives in Z.
template <class Result, Real Z, Real T, std::size_t D>
TETVOX_FORCEINLINE TETVOX_HD Result mixture_cost(const Barycentrics<T, D>& weights,
                                                 const Z (&l)[D + 1], Z floor) {
  Z z = floor;
  for (std::size_t j = 0; j <= D; ++j) {
    z += static_cast<Z>(weights.pi[j]) * l[j];
  }
  if (!(z > 0) || !std::isfinite(z)) {
    return {rejected, {}};
  }
  Result result{-static_cast<double>(std::log(z)), {}};
  for (std::size_t m = 0; m < D; ++m) {
    result.grad_bary[m] = (l[0] - l[m + 1]) / z;
  }
  return result;
}

}  // namespace tetvox::detail
