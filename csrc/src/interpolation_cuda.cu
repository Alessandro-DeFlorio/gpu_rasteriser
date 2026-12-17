// Asynchronous interpolation on the caller's sampled raster (ADR 0017).
#include "cuda_common.cuh"
#include "interpolation_common.hpp"
#include "tetvox/cuda.hpp"

namespace tetvox::cuda {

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

#define TETVOX_INSTANTIATE_INTERPOLATE(T, D)                                                      \
  template void interpolate<T, D>(const int32_t*, const T*, const ConnectivityView<D>&, const T*, \
                                  int64_t, int64_t, ChannelLayout, T*, cudaStream_t);
TETVOX_INSTANTIATE_INTERPOLATE(float, 1)
TETVOX_INSTANTIATE_INTERPOLATE(float, 2)
TETVOX_INSTANTIATE_INTERPOLATE(float, 3)
TETVOX_INSTANTIATE_INTERPOLATE(double, 1)
TETVOX_INSTANTIATE_INTERPOLATE(double, 2)
TETVOX_INSTANTIATE_INTERPOLATE(double, 3)
#undef TETVOX_INSTANTIATE_INTERPOLATE

}  // namespace tetvox::cuda
