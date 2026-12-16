// CPU interpolation on the caller's sampled raster (ADR 0015).
#include <algorithm>
#include <atomic>
#include <concepts>
#include <cstdint>
#include <stdexcept>
#include <vector>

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

// Vertex is the widest vertex storage used by this op, including the double scatter buffer.
template <Real T, Real Vertex, std::size_t D>
ChannelStrides check_interpolation(const int32_t* simplex_id,
                                   const ConnectivityView<D>& connectivity, int64_t num_samples,
                                   int64_t num_channels, ChannelLayout layout) {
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
  check_size<Vertex>(connectivity.num_vertices, num_channels);
  check_size<T>(num_samples, num_channels);
  detail::check_vertex_indices(connectivity);
  check_owners(simplex_id, num_samples, connectivity.num_simplices);
  return layout == ChannelLayout::last ? ChannelStrides{num_channels, 1}
                                       : ChannelStrides{1, num_samples};
}

// An inactive sample must not read nonfinite weights or values (ADR 0015). A single nonzero
// component, including NaN, enables ordinary arithmetic on every channel.
template <Real T>
bool zero_upstream(const T* grad_field, ChannelStrides sample, int64_t i, int64_t num_channels) {
  for (int64_t c = 0; c < num_channels; ++c) {
    if (grad_field[sample(i, c)] != T{0}) {
      return false;
    }
  }
  return true;
}

}  // namespace

template <Real T, std::size_t D>
void interpolate(const int32_t* simplex_id, const T* bary, const ConnectivityView<D>& connectivity,
                 const T* values, int64_t num_samples, int64_t num_channels, ChannelLayout layout,
                 T* field) {
  const auto sample =
      check_interpolation<T, T>(simplex_id, connectivity, num_samples, num_channels, layout);
  if (num_channels == 0) {
    return;
  }

  constexpr int64_t corners = D + 1;
  const ChannelStrides vertex{num_channels, 1};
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

template <Real T, std::size_t D>
void interpolate_vjp_values(const int32_t* simplex_id, const T* bary,
                            const ConnectivityView<D>& connectivity, const T* grad_field,
                            int64_t num_samples, int64_t num_channels, ChannelLayout layout,
                            T* grad_values) {
  const auto sample =
      check_interpolation<T, double>(simplex_id, connectivity, num_samples, num_channels, layout);
  const int64_t size = connectivity.num_vertices * num_channels;
  if (size == 0) {
    return;
  }
  if (num_samples == 0) {
    // No contributions to reduce. Overwrite even the unused rows without allocating scratch.
    std::fill_n(grad_values, size, T{0});
    return;
  }
  std::vector<double> scratch;
  double* sums;
  if constexpr (std::same_as<T, double>) {
    sums = grad_values;
    std::fill_n(sums, size, 0.0);
  } else {
    scratch.resize(size, 0.0);
    sums = scratch.data();
  }

  constexpr int64_t corners = D + 1;
  const ChannelStrides vertex{num_channels, 1};
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < num_samples; ++i) {
    const int64_t owner = simplex_id[i];
    if (owner == -1 || zero_upstream(grad_field, sample, i, num_channels)) {
      continue;
    }
    const int32_t* indices = connectivity.simplices + owner * corners;
    const auto weights = reconstruct_barycentrics<T, D>(bary + i * static_cast<int64_t>(D));
    for (std::size_t j = 0; j <= D; ++j) {
      const double weight = weights.pi[j];
      for (int64_t c = 0; c < num_channels; ++c) {
        const double u = grad_field[sample(i, c)];
        std::atomic_ref<double>(sums[vertex(indices[j], c)])
            .fetch_add(weight * u, std::memory_order_relaxed);
      }
    }
  }
  if constexpr (std::same_as<T, float>) {
#pragma omp parallel for schedule(static)
    for (int64_t k = 0; k < size; ++k) {
      grad_values[k] = static_cast<T>(sums[k]);
    }
  }
}

template <Real T, std::size_t D>
void interpolate_vjp_bary(const int32_t* simplex_id, const ConnectivityView<D>& connectivity,
                          const T* values, const T* grad_field, int64_t num_samples,
                          int64_t num_channels, ChannelLayout layout, T* grad_bary) {
  const auto sample =
      check_interpolation<T, T>(simplex_id, connectivity, num_samples, num_channels, layout);
  constexpr int64_t corners = D + 1;
  const ChannelStrides vertex{num_channels, 1};
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < num_samples; ++i) {
    const int64_t owner = simplex_id[i];
    double sums[D]{};
    if (owner != -1 && !zero_upstream(grad_field, sample, i, num_channels)) {
      const int32_t* indices = connectivity.simplices + owner * corners;
      for (int64_t c = 0; c < num_channels; ++c) {
        const double u = grad_field[sample(i, c)];
        const double base = values[vertex(indices[0], c)];
        for (std::size_t m = 0; m < D; ++m) {
          const double value = values[vertex(indices[m + 1], c)];
          sums[m] += (value - base) * u;
        }
      }
    }
    for (std::size_t m = 0; m < D; ++m) {
      grad_bary[i * D + m] = static_cast<T>(sums[m]);
    }
  }
}

#define TETVOX_INSTANTIATE_INTERPOLATE(T, D)                                                       \
  template void interpolate<T, D>(const int32_t*, const T*, const ConnectivityView<D>&, const T*,  \
                                  int64_t, int64_t, ChannelLayout, T*);                            \
  template void interpolate_vjp_values<T, D>(const int32_t*, const T*, const ConnectivityView<D>&, \
                                             const T*, int64_t, int64_t, ChannelLayout, T*);       \
  template void interpolate_vjp_bary<T, D>(const int32_t*, const ConnectivityView<D>&, const T*,   \
                                           const T*, int64_t, int64_t, ChannelLayout, T*);
TETVOX_INSTANTIATE_INTERPOLATE(float, 1)
TETVOX_INSTANTIATE_INTERPOLATE(float, 2)
TETVOX_INSTANTIATE_INTERPOLATE(float, 3)
TETVOX_INSTANTIATE_INTERPOLATE(double, 1)
TETVOX_INSTANTIATE_INTERPOLATE(double, 2)
TETVOX_INSTANTIATE_INTERPOLATE(double, 3)
#undef TETVOX_INSTANTIATE_INTERPOLATE

}  // namespace tetvox::cpu
