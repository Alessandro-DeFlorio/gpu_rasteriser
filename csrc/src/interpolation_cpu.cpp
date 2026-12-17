// CPU interpolation on the caller's sampled raster (ADR 0015).
#include <algorithm>
#include <atomic>
#include <concepts>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "cpu_common.hpp"
#include "interpolation_common.hpp"
#include "tetvox/cpu.hpp"

namespace tetvox::cpu {
namespace {

using detail::ChannelStrides;
using detail::check_disjoint;
using detail::check_size;

void check_owners(const int32_t* simplex_id, int64_t num_samples, int64_t num_simplices,
                  const SimplexStatus* status = nullptr) {
  int64_t bad_ids = 0;
#pragma omp parallel for schedule(static) reduction(+ : bad_ids)
  for (int64_t i = 0; i < num_samples; ++i) {
    const int32_t owner = simplex_id[i];
    bad_ids += owner < -1 || owner >= num_simplices ||
               (owner >= 0 && status && status[owner] != SimplexStatus::ok);
  }
  if (bad_ids != 0) {
    if (status) {
      throw std::invalid_argument(
          "simplex_id is outside [-1, num_simplices) or names a skipped simplex");
    }
    throw std::invalid_argument("simplex_id holds a value outside [-1, num_simplices)");
  }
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

// All counts, byte sizes and indices have already been checked. The callback adds one
// sample's or simplex's contributions to sums using relaxed atomic updates.
template <Real T, class Add>
void scatter(int64_t count, T* out, int64_t size, Add add) {
  if (size == 0) {
    return;
  }
  if (count == 0) {
    std::fill_n(out, size, T{0});
    return;
  }
  std::vector<double> scratch;
  double* sums;
  if constexpr (std::same_as<T, double>) {
    sums = out;
    std::fill_n(sums, size, 0.0);
  } else {
    scratch.resize(size, 0.0);
    sums = scratch.data();
  }
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < count; ++i) {
    add(i, sums);
  }
  if constexpr (std::same_as<T, float>) {
#pragma omp parallel for schedule(static)
    for (int64_t k = 0; k < size; ++k) {
      out[k] = static_cast<T>(sums[k]);
    }
  }
}

}  // namespace

template <Real T, std::size_t D>
void interpolate(const int32_t* simplex_id, const T* bary, const ConnectivityView<D>& connectivity,
                 const T* values, int64_t num_samples, int64_t num_channels, ChannelLayout layout,
                 T* field) {
  const auto sample = detail::make_interpolator<double>(simplex_id, bary, connectivity, values,
                                                        num_samples, num_channels, layout, field);
  detail::check_vertex_indices(connectivity);
  check_owners(simplex_id, num_samples, connectivity.num_simplices);
  if (num_channels == 0) {
    return;
  }
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < num_samples; ++i) {
    sample(i);
  }
}

template <Real T, std::size_t D>
void interpolate_vjp_values(const int32_t* simplex_id, const T* bary,
                            const ConnectivityView<D>& connectivity, const T* grad_field,
                            int64_t num_samples, int64_t num_channels, ChannelLayout layout,
                            T* grad_values) {
  const auto sample = detail::check_interpolation(connectivity, num_samples, num_channels, layout);
  check_size<double>(connectivity.num_vertices, num_channels);  // Scatter buffer.
  check_disjoint({grad_values, connectivity.num_vertices, num_channels},
                 {{simplex_id, num_samples},
                  {bary, num_samples, D},
                  {connectivity.simplices, connectivity.num_simplices, D + 1},
                  {grad_field, num_samples, num_channels}});
  detail::check_vertex_indices(connectivity);
  check_owners(simplex_id, num_samples, connectivity.num_simplices);
  constexpr int64_t corners = D + 1;
  const ChannelStrides vertex{num_channels, 1};
  scatter(num_samples, grad_values, connectivity.num_vertices * num_channels,
          [&](int64_t i, double* sums) {
            const int64_t owner = simplex_id[i];
            if (owner == -1 || zero_upstream(grad_field, sample, i, num_channels)) {
              return;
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
          });
}

template <Real T, std::size_t D>
void interpolate_vjp_bary(const int32_t* simplex_id, const ConnectivityView<D>& connectivity,
                          const T* values, const T* grad_field, int64_t num_samples,
                          int64_t num_channels, ChannelLayout layout, T* grad_bary) {
  const auto sample = detail::check_interpolation(connectivity, num_samples, num_channels, layout);
  check_disjoint({grad_bary, num_samples, D},
                 {{simplex_id, num_samples},
                  {connectivity.simplices, connectivity.num_simplices, D + 1},
                  {values, connectivity.num_vertices, num_channels},
                  {grad_field, num_samples, num_channels}});
  detail::check_vertex_indices(connectivity);
  check_owners(simplex_id, num_samples, connectivity.num_simplices);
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

template <Real T, std::size_t D>
void simplex_moments(const SimplexSetupView<T, D>& setup, const int32_t* simplex_id, const T* bary,
                     const T* grad_bary, int64_t num_samples, T* moments) {
  const int64_t count = setup.num_simplices;
  if (count < 0 || count > INT32_MAX) {
    throw std::invalid_argument("num_simplices must lie in [0, 2^31 - 1]");
  }
  if (num_samples < 0) {
    throw std::invalid_argument("num_samples must be nonnegative");
  }
  constexpr int64_t width = (D + 1) * D;
  check_size<double>(count, width);
  const detail::ByteRange out{moments, count, width};
  check_disjoint(out,
                 {{simplex_id, num_samples}, {bary, num_samples, D}, {grad_bary, num_samples, D}});
  check_disjoint(out, setup);
  check_owners(simplex_id, num_samples, count, setup.status);

  scatter(num_samples, moments, count * width, [&](int64_t i, double* sums) {
    const int64_t owner = simplex_id[i];
    if (owner == -1 || zero_upstream(grad_bary, {D, 1}, i, D)) {
      return;
    }
    const auto weights = reconstruct_barycentrics<T, D>(bary + i * D);
    for (std::size_t j = 0; j <= D; ++j) {
      const double weight = weights.pi[j];
      for (std::size_t m = 0; m < D; ++m) {
        const double u = grad_bary[i * D + m];
        std::atomic_ref<double>(sums[owner * width + j * D + m])
            .fetch_add(weight * u, std::memory_order_relaxed);
      }
    }
  });
}

template <Real T, std::size_t D>
void vertex_grad(const SimplexSetupView<T, D>& setup, const ConnectivityView<D>& connectivity,
                 const T* moments, T* grad_positions) {
  const int64_t n = connectivity.num_vertices;
  const int64_t count = connectivity.num_simplices;
  detail::check_connectivity_counts(n, count);
  if (setup.num_simplices != count) {
    throw std::invalid_argument("setup and simplices disagree on the number of simplices");
  }
  constexpr int64_t width = (D + 1) * D;
  check_size<double>(n, D);
  const detail::ByteRange out{grad_positions, n, D};
  check_disjoint(out, {{connectivity.simplices, count, D + 1}, {moments, count, width}});
  check_disjoint(out, setup);
  detail::check_vertex_indices(connectivity);

  scatter(count, grad_positions, n * static_cast<int64_t>(D), [&](int64_t s, double* sums) {
    if (setup.status[s] != SimplexStatus::ok) {
      return;
    }
    double inverse[D][D];
    simplex_inverse(setup.normals + s * width, setup.bary_scale[s], inverse);
    for (std::size_t j = 0; j <= D; ++j) {
      const T* moment = moments + s * width + j * D;
      if (zero_upstream(moment, {D, 1}, 0, D)) {
        continue;
      }
      double grad[D];
      corner_position_grad(moment, inverse, grad);
      const int64_t vertex = connectivity.simplices[s * (D + 1) + j];
      for (std::size_t d = 0; d < D; ++d) {
        std::atomic_ref<double>(sums[vertex * D + d]).fetch_add(grad[d], std::memory_order_relaxed);
      }
    }
  });
}

#define TETVOX_INSTANTIATE_INTERPOLATE(T, D)                                                       \
  template void interpolate<T, D>(const int32_t*, const T*, const ConnectivityView<D>&, const T*,  \
                                  int64_t, int64_t, ChannelLayout, T*);                            \
  template void interpolate_vjp_values<T, D>(const int32_t*, const T*, const ConnectivityView<D>&, \
                                             const T*, int64_t, int64_t, ChannelLayout, T*);       \
  template void interpolate_vjp_bary<T, D>(const int32_t*, const ConnectivityView<D>&, const T*,   \
                                           const T*, int64_t, int64_t, ChannelLayout, T*);         \
  template void simplex_moments<T, D>(const SimplexSetupView<T, D>&, const int32_t*, const T*,     \
                                      const T*, int64_t, T*);                                      \
  template void vertex_grad<T, D>(const SimplexSetupView<T, D>&, const ConnectivityView<D>&,       \
                                  const T*, T*);
TETVOX_INSTANTIATE_INTERPOLATE(float, 1)
TETVOX_INSTANTIATE_INTERPOLATE(float, 2)
TETVOX_INSTANTIATE_INTERPOLATE(float, 3)
TETVOX_INSTANTIATE_INTERPOLATE(double, 1)
TETVOX_INSTANTIATE_INTERPOLATE(double, 2)
TETVOX_INSTANTIATE_INTERPOLATE(double, 3)
#undef TETVOX_INSTANTIATE_INTERPOLATE

}  // namespace tetvox::cpu
