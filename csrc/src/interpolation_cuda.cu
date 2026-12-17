// Asynchronous interpolation and its gradients on the caller's sampled raster (ADR 0017).
#include <concepts>

#include "cuda_common.cuh"
#include "interpolation_common.hpp"
#include "tetvox/cuda.hpp"

namespace tetvox::cuda {
namespace {

// Op 8, one thread per element k of grad_field in memory order. It adds pi_j * grad_field[k] to
// the D + 1 vertex rows of its sample's owner, widening both factors before the product.
template <Real T, std::size_t D>
struct ScatterToVertices {
  const int32_t* simplex_id;
  const T* bary;
  const int32_t* simplices;
  const T* grad_field;
  int64_t num_channels;
  // Elements per step of the slower index of grad_field: channels for last, samples for first.
  int64_t inner;
  bool channels_first;
  detail::ChannelStrides sample;
  double* sums;  // (num_vertices, num_channels), zeroed.

  __device__ void operator()(int64_t k) const {
    const int64_t outer = k / inner;
    const int64_t rest = k - outer * inner;
    const int64_t i = channels_first ? rest : outer;
    const int64_t c = channels_first ? outer : rest;
    const int64_t owner = simplex_id[i];
    if (owner == -1) {
      return;
    }
    const auto weights = reconstruct_barycentrics<T, D>(bary + i * D);
    const T u = grad_field[k];
    // A zero component adds nothing unless a weight is nonfinite. pi_0 is finite only if every
    // stored weight is. Otherwise the sample's whole vector decides, as on the CPU (ADR 0015).
    if (u == T{0} &&
        (isfinite(weights.pi[0]) || detail::zero_upstream(grad_field, sample, i, num_channels))) {
      return;
    }
    const int32_t* indices = simplices + owner * (D + 1);
    for (std::size_t j = 0; j <= D; ++j) {
      atomicAdd(sums + indices[j] * num_channels + c,
                static_cast<double>(weights.pi[j]) * static_cast<double>(u));
    }
  }
};

// Rounds each double sum once to the float output.
struct NarrowSums {
  const double* sums;
  float* out;

  __device__ void operator()(int64_t k) const { out[k] = static_cast<float>(sums[k]); }
};

}  // namespace

template <Real T, std::size_t D>
void interpolate(const int32_t* simplex_id, const T* bary, const ConnectivityView<D>& connectivity,
                 const T* values, int64_t num_samples, int64_t num_channels, ChannelLayout layout,
                 T* field, cudaStream_t stream) {
  const auto sample = detail::make_interpolator<T>(simplex_id, bary, connectivity, values,
                                                   num_samples, num_channels, layout, field);
  if (num_channels != 0) {
    detail::for_each(num_samples, sample, stream);
  }
}

template <Real T, std::size_t D>
void interpolate_vjp_values(const int32_t* simplex_id, const T* bary,
                            const ConnectivityView<D>& connectivity, const T* grad_field,
                            int64_t num_samples, int64_t num_channels, ChannelLayout layout,
                            T* grad_values, cudaStream_t stream) {
  const auto sample = detail::check_vjp_values(simplex_id, bary, connectivity, grad_field,
                                               num_samples, num_channels, layout, grad_values);
  const int64_t size = connectivity.num_vertices * num_channels;
  const int64_t terms = num_samples * num_channels;
  // Test the scatter and narrowing launch sizes before the first queued write (ADR 0017).
  detail::check_launch_size(terms);
  detail::check_launch_size(size);
  if (size == 0) {
    return;
  }
  if (num_samples == 0) {
    detail::fill_bytes(grad_values, size, detail::zero_byte, stream);
    return;
  }
  const bool first = layout == ChannelLayout::first;
  const auto scatter = [&](double* sums) {
    detail::fill_bytes(sums, size, detail::zero_byte, stream);
    detail::for_each(
        terms,
        ScatterToVertices<T, D>{simplex_id, bary, connectivity.simplices, grad_field, num_channels,
                                first ? num_samples : num_channels, first, sample, sums},
        stream);
  };
  if constexpr (std::same_as<T, float>) {
    const detail::Temporary<double> sums(size, stream);
    scatter(sums.get());
    detail::for_each(size, NarrowSums{sums.get(), grad_values}, stream);
  } else {
    scatter(grad_values);
  }
}

template <Real T, std::size_t D>
void interpolate_vjp_bary(const int32_t* simplex_id, const ConnectivityView<D>& connectivity,
                          const T* values, const T* grad_field, int64_t num_samples,
                          int64_t num_channels, ChannelLayout layout, T* grad_bary,
                          cudaStream_t stream) {
  const auto sample = detail::make_vjp_bary<T>(simplex_id, connectivity, values, grad_field,
                                               num_samples, num_channels, layout, grad_bary);
  detail::for_each(num_samples, sample, stream);
}

#define TETVOX_INSTANTIATE_INTERPOLATE(T, D)                                                       \
  template void interpolate<T, D>(const int32_t*, const T*, const ConnectivityView<D>&, const T*,  \
                                  int64_t, int64_t, ChannelLayout, T*, cudaStream_t);              \
  template void interpolate_vjp_values<T, D>(const int32_t*, const T*, const ConnectivityView<D>&, \
                                             const T*, int64_t, int64_t, ChannelLayout, T*,        \
                                             cudaStream_t);                                        \
  template void interpolate_vjp_bary<T, D>(const int32_t*, const ConnectivityView<D>&, const T*,   \
                                           const T*, int64_t, int64_t, ChannelLayout, T*,          \
                                           cudaStream_t);
TETVOX_INSTANTIATE_INTERPOLATE(float, 1)
TETVOX_INSTANTIATE_INTERPOLATE(float, 2)
TETVOX_INSTANTIATE_INTERPOLATE(float, 3)
TETVOX_INSTANTIATE_INTERPOLATE(double, 1)
TETVOX_INSTANTIATE_INTERPOLATE(double, 2)
TETVOX_INSTANTIATE_INTERPOLATE(double, 3)
#undef TETVOX_INSTANTIATE_INTERPOLATE

}  // namespace tetvox::cuda
