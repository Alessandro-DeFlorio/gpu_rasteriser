// CPU interpolation on the caller's sampled raster (ADR 0015).
#include <cstdint>
#include <stdexcept>

#include "cpu_common.hpp"
#include "tetvox/cpu.hpp"
#include "tetvox/interpolation.hpp"

namespace tetvox::cpu {
namespace {

// All counts are nonnegative here. Both element offsets and byte sizes must fit in ptrdiff_t.
template <class V>
void check_size(int64_t rows, int64_t columns) {
  constexpr int64_t max_elements = static_cast<int64_t>(PTRDIFF_MAX / sizeof(V));
  if (columns != 0 && rows > max_elements / columns) {
    throw std::invalid_argument("array size overflow");
  }
}

void check_owners(const int32_t* simplex_id, int64_t num_samples, int64_t num_simplices) {
  int64_t bad_ids = 0;
#pragma omp parallel for schedule(static) reduction(+ : bad_ids)
  for (int64_t i = 0; i < num_samples; ++i) {
    const int32_t owner = simplex_id[i];
    bad_ids += owner < -1 || owner >= num_simplices;
  }
  if (bad_ids != 0) {
    throw std::invalid_argument("simplex_id holds a value outside [-1, num_simplices)");
  }
}

// Treat samples and vertices as independent contiguous matrices with channels on either axis.
struct ChannelStrides {
  int64_t row;
  int64_t channel;

  int64_t operator()(int64_t i, int64_t c) const { return i * row + c * channel; }
};

}  // namespace

template <Real T, std::size_t D>
void interpolate(const int32_t* simplex_id, const T* bary, const ConnectivityView<D>& connectivity,
                 const T* values, int64_t num_samples, int64_t num_channels, ChannelLayout layout,
                 T* field) {
  detail::check_connectivity_counts(connectivity.num_vertices, connectivity.num_simplices);
  if (num_samples < 0 || num_channels < 0) {
    throw std::invalid_argument("num_samples and num_channels must be nonnegative");
  }
  if (layout != ChannelLayout::last && layout != ChannelLayout::first) {
    throw std::invalid_argument("invalid channel layout");
  }
  check_size<int32_t>(connectivity.num_simplices, D + 1);
  check_size<int32_t>(num_samples, 1);
  check_size<T>(num_samples, D);
  check_size<T>(connectivity.num_vertices, num_channels);
  check_size<T>(num_samples, num_channels);
  detail::check_vertex_indices(connectivity);
  check_owners(simplex_id, num_samples, connectivity.num_simplices);
  if (num_channels == 0) {
    return;
  }

  constexpr int64_t corners = D + 1;
  const ChannelStrides vertex{num_channels, 1};
  const ChannelStrides sample = layout == ChannelLayout::last ? ChannelStrides{num_channels, 1}
                                                              : ChannelStrides{1, num_samples};
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < num_samples; ++i) {
    const int64_t owner = simplex_id[i];
    if (owner == -1) {
      for (int64_t c = 0; c < num_channels; ++c) {
        field[sample(i, c)] = T{0};
      }
      continue;
    }
    const int32_t* indices = connectivity.simplices + owner * corners;
    const auto weights = reconstruct_barycentrics<T, D>(bary + i * static_cast<int64_t>(D));
    for (int64_t c = 0; c < num_channels; ++c) {
      T local[D + 1];
      for (std::size_t j = 0; j <= D; ++j) {
        local[j] = values[vertex(indices[j], c)];
      }
      field[sample(i, c)] = interpolate_channel(weights, local);
    }
  }
}

#define TETVOX_INSTANTIATE_INTERPOLATE(T, D)                                                      \
  template void interpolate<T, D>(const int32_t*, const T*, const ConnectivityView<D>&, const T*, \
                                  int64_t, int64_t, ChannelLayout, T*);
TETVOX_INSTANTIATE_INTERPOLATE(float, 1)
TETVOX_INSTANTIATE_INTERPOLATE(float, 2)
TETVOX_INSTANTIATE_INTERPOLATE(float, 3)
TETVOX_INSTANTIATE_INTERPOLATE(double, 1)
TETVOX_INSTANTIATE_INTERPOLATE(double, 2)
TETVOX_INSTANTIATE_INTERPOLATE(double, 3)
#undef TETVOX_INSTANTIATE_INTERPOLATE

}  // namespace tetvox::cpu
