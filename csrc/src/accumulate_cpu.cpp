#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "cpu_common.hpp"
#include "tetvox/accumulate.hpp"
#include "tetvox/cpu.hpp"

namespace tetvox {
namespace {

constexpr double rejected = std::numeric_limits<double>::infinity();

template <std::size_t D>
int64_t checked_voxels(GridShape<D> shape) {
  detail::check_shape(shape);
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

// Contract each corner's alpha row with the likelihood vector, then differentiate the
// mixture with respect to pi_1..pi_D. No channel-sized temporary or fixed class limit.
template <Real T, std::size_t D>
struct SamsegCost {
  const T* alphas;
  const T* likelihoods;
  int64_t channels;
  int64_t voxel_stride;
  int64_t channel_stride;
  double floor;

  VoxelCost<D> operator()(int64_t i, int64_t, const int32_t* vertices,
                          const Barycentrics<T, D>& weights) const noexcept {
    double l[D + 1]{};
    for (int64_t c = 0; c < channels; ++c) {
      const double likelihood = likelihoods[i * voxel_stride + c * channel_stride];
      for (std::size_t j = 0; j <= D; ++j) {
        l[j] += likelihood * static_cast<double>(alphas[vertices[j] * channels + c]);
      }
    }
    double z = floor;
    for (std::size_t j = 0; j <= D; ++j) {
      z += static_cast<double>(weights.pi[j]) * l[j];
    }
    if (!(z > 0) || !std::isfinite(z)) {
      return {rejected, {}};
    }
    VoxelCost<D> result{-std::log(z), {}};
    for (std::size_t m = 0; m < D; ++m) {
      result.grad_bary[m] = (l[0] - l[m + 1]) / z;
    }
    return result;
  }
};

}  // namespace

template <Real T, std::size_t D>
double detail::accumulate_impl(const SimplexSetupView<T, D>& setup, GridShape<D> shape,
                               const ConnectivityView<D>& connectivity, T* moments,
                               const void* context,
                               double (*visit)(const void*, int64_t) noexcept) {
  const int64_t count = setup.num_simplices;
  check_connectivity_counts(connectivity.num_vertices, connectivity.num_simplices);
  if (count != connectivity.num_simplices) {
    throw std::invalid_argument("setup and simplices disagree on the number of simplices");
  }
  constexpr int64_t width = (D + 1) * D;
  check_size<int64_t>(count, width);  // Normals are the widest setup array.
  check_size<int32_t>(count, D + 1);
  const bool empty = checked_voxels(shape) == 0;
  check_vertex_indices(connectivity);

  double total = 0;
#pragma omp parallel for schedule(dynamic, simplex_chunk) reduction(+ : total)
  for (int64_t s = 0; s < count; ++s) {
    if (setup.status[s] != SimplexStatus::ok) {
      total += rejected;
    } else if (!empty) {
      total += visit(context, s);
    }
  }
  // An invalid trial must not expose stale or partial gradients, even on an empty grid.
  if (empty || !std::isfinite(total)) {
    std::fill_n(moments, count * width, T{0});
  }
  return std::isfinite(total) ? total : rejected;
}

template <Real T, std::size_t D>
double cpu::accumulate_samseg(const SimplexSetupView<T, D>& setup, GridShape<D> shape,
                              const ConnectivityView<D>& connectivity, const T* alphas,
                              const T* likelihoods, int64_t num_channels, ChannelLayout layout,
                              const bool* mask, double evidence_floor, T* moments) {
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
  detail::check_size<T>(voxels, num_channels);
  detail::check_size<T>(connectivity.num_vertices, num_channels);
  const bool last = layout == ChannelLayout::last;
  const SamsegCost<T, D> cost{
      alphas,        likelihoods, num_channels, last ? num_channels : 1, last ? 1 : voxels,
      evidence_floor};
  return accumulate(setup, shape, connectivity, cost, mask, moments);
}

#define TETVOX_INSTANTIATE_ACCUMULATE(T, D)                                                      \
  template double cpu::accumulate_samseg<T, D>(const SimplexSetupView<T, D>&, GridShape<D>,      \
                                               const ConnectivityView<D>&, const T*, const T*,   \
                                               int64_t, ChannelLayout, const bool*, double, T*); \
  template double detail::accumulate_impl<T, D>(const SimplexSetupView<T, D>&, GridShape<D>,     \
                                                const ConnectivityView<D>&, T*, const void*,     \
                                                double (*)(const void*, int64_t) noexcept);
TETVOX_INSTANTIATE_ACCUMULATE(float, 1)
TETVOX_INSTANTIATE_ACCUMULATE(float, 2)
TETVOX_INSTANTIATE_ACCUMULATE(float, 3)
TETVOX_INSTANTIATE_ACCUMULATE(double, 1)
TETVOX_INSTANTIATE_ACCUMULATE(double, 2)
TETVOX_INSTANTIATE_ACCUMULATE(double, 3)
#undef TETVOX_INSTANTIATE_ACCUMULATE

}  // namespace tetvox
