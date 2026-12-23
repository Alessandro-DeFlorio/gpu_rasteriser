#include <algorithm>
#include <cmath>

#include "accumulate_common.hpp"
#include "cpu_common.hpp"
#include "tetvox/accumulate.hpp"
#include "tetvox/cpu.hpp"

namespace tetvox {
namespace {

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
    return detail::mixture_cost<VoxelCost<D>>(weights, l, floor);
  }
};

}  // namespace

template <Real T, std::size_t D>
double detail::accumulate_impl(const SimplexSetupView<T, D>& setup, GridShape<D> shape,
                               const ConnectivityView<D>& connectivity, T* moments,
                               const void* context,
                               double (*visit)(const void*, int64_t) noexcept) {
  const bool empty = check_accumulate(setup, shape, connectivity) == 0;
  check_vertex_indices(connectivity);
  const int64_t count = setup.num_simplices;
  constexpr int64_t width = (D + 1) * D;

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
  const int64_t voxels = detail::check_samseg<T>(shape, connectivity.num_vertices, num_channels,
                                                 layout, evidence_floor);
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
