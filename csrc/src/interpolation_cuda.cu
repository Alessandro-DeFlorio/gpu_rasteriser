// Asynchronous interpolation and its gradients on the caller's sampled raster (ADR 0017).
#include "interpolation_kernels.cuh"

namespace tetvox::cuda {
namespace {

// The thread mapping of ops 7 and 9 with channels last. One thread per sample touches its
// channels C elements away from its neighbours', a cache line per lane on every access. From
// min_channels channels up, `lanes` adjacent threads share a sample instead and each takes
// every lanes-th channel, so a warp touches adjacent elements. lanes = 1 keeps one thread per
// sample at every width. Channels first always uses one thread per sample: its neighbours are
// then adjacent in memory.
struct LaneDispatch {
  int lanes;  // A power of two that divides the warp size.
  int64_t min_channels;
};

// Fixed at compile time, from the adult atlas timings on sm_120 of 2026-12-17
// (docs/knowledge/rasteriser-cuda.md, "Kernel tuning of ops 7–9"). Float64 op 9 was never
// faster with lanes on a dense raster.
template <Real T>
inline constexpr LaneDispatch interpolate_dispatch =
    std::same_as<T, float> ? LaneDispatch{4, 8} : LaneDispatch{2, 12};
template <Real T>
inline constexpr LaneDispatch vjp_bary_dispatch =
    std::same_as<T, float> ? LaneDispatch{4, 16} : LaneDispatch{1, 0};

// Whether a channels-last call uses the lanes. They also need one thread per lane to fit a
// launch. Past that, one thread per sample serves every sample count it served before.
constexpr bool use_lanes(LaneDispatch dispatch, int64_t num_samples, int64_t num_channels) {
  return dispatch.lanes > 1 && num_channels >= dispatch.min_channels &&
         num_samples <= detail::max_launch_items / dispatch.lanes;
}

// Selects a kernel instantiation: the layout and the lanes per sample.
template <bool First, int K>
struct Mapping {};

}  // namespace

template <Real T, std::size_t D>
void interpolate(const int32_t* simplex_id, const T* bary, const ConnectivityView<D>& connectivity,
                 const T* values, int64_t num_samples, int64_t num_channels, ChannelLayout layout,
                 T* field, cudaStream_t stream) {
  detail::check_interpolate(simplex_id, bary, connectivity, values, num_samples, num_channels,
                            layout, field);
  if (num_channels == 0) {
    return;
  }
  const auto queue = [&]<bool First, int K>(Mapping<First, K>) {
    detail::for_each(num_samples * K,
                     InterpolateLanes<T, D, First, K>{simplex_id, bary, connectivity.simplices,
                                                      values, num_samples, num_channels, field},
                     stream);
  };
  constexpr auto dispatch = interpolate_dispatch<T>;
  if (layout == ChannelLayout::first) {
    queue(Mapping<true, 1>{});
  } else if (use_lanes(dispatch, num_samples, num_channels)) {
    queue(Mapping<false, dispatch.lanes>{});
  } else {
    queue(Mapping<false, 1>{});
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
  const auto scatter = [&](double* sums) {
    detail::fill_bytes(sums, size, detail::zero_byte, stream);
    detail::for_each(terms,
                     ScatterToVertices<T, D>{simplex_id, bary, connectivity.simplices, grad_field,
                                             num_channels, sample, sums},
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
  detail::check_vjp_bary(simplex_id, connectivity, values, grad_field, num_samples, num_channels,
                         layout, grad_bary);
  const auto queue = [&]<bool First, int K>(Mapping<First, K>) {
    const VjpBaryLanes<T, D, First, K> body{
        simplex_id,  connectivity.simplices, values,   grad_field,
        num_samples, num_channels,           grad_bary};
    if constexpr (K == 1) {
      detail::for_each(num_samples, body, stream);
    } else {
      detail::for_each_thread(num_samples * K, body, stream);
    }
  };
  constexpr auto dispatch = vjp_bary_dispatch<T>;
  if (layout == ChannelLayout::first) {
    queue(Mapping<true, 1>{});
  } else if (use_lanes(dispatch, num_samples, num_channels)) {
    queue(Mapping<false, dispatch.lanes>{});
  } else {
    queue(Mapping<false, 1>{});
  }
}

template <Real T, std::size_t D>
void simplex_moments(const SimplexSetupView<T, D>& setup, const int32_t* simplex_id, const T* bary,
                     const T* grad_bary, int64_t num_samples, T* moments, cudaStream_t stream) {
  const int64_t size =
      detail::check_simplex_moments(setup, simplex_id, bary, grad_bary, num_samples, moments);
  scatter_geometry(num_samples, moments, size, stream, [&](double* sums) {
    return ScatterMoments<T, D>{simplex_id, bary, grad_bary, sums};
  });
}

template <Real T, std::size_t D>
void vertex_grad(const SimplexSetupView<T, D>& setup, const ConnectivityView<D>& connectivity,
                 const T* moments, T* grad_positions, cudaStream_t stream) {
  const int64_t size = detail::check_vertex_grad(setup, connectivity, moments, grad_positions);
  scatter_geometry(setup.num_simplices, grad_positions, size, stream, [&](double* sums) {
    return ScatterPositions<T, D>{setup.status,           setup.normals, setup.bary_scale,
                                  connectivity.simplices, moments,       sums};
  });
}

#define TETVOX_INSTANTIATE_INTERPOLATE(T, D)                                                       \
  template void interpolate<T, D>(const int32_t*, const T*, const ConnectivityView<D>&, const T*,  \
                                  int64_t, int64_t, ChannelLayout, T*, cudaStream_t);              \
  template void interpolate_vjp_values<T, D>(const int32_t*, const T*, const ConnectivityView<D>&, \
                                             const T*, int64_t, int64_t, ChannelLayout, T*,        \
                                             cudaStream_t);                                        \
  template void interpolate_vjp_bary<T, D>(const int32_t*, const ConnectivityView<D>&, const T*,   \
                                           const T*, int64_t, int64_t, ChannelLayout, T*,          \
                                           cudaStream_t);                                          \
  template void simplex_moments<T, D>(const SimplexSetupView<T, D>&, const int32_t*, const T*,     \
                                      const T*, int64_t, T*, cudaStream_t);                        \
  template void vertex_grad<T, D>(const SimplexSetupView<T, D>&, const ConnectivityView<D>&,       \
                                  const T*, T*, cudaStream_t);
TETVOX_INSTANTIATE_INTERPOLATE(float, 1)
TETVOX_INSTANTIATE_INTERPOLATE(float, 2)
TETVOX_INSTANTIATE_INTERPOLATE(float, 3)
TETVOX_INSTANTIATE_INTERPOLATE(double, 1)
TETVOX_INSTANTIATE_INTERPOLATE(double, 2)
TETVOX_INSTANTIATE_INTERPOLATE(double, 3)
#undef TETVOX_INSTANTIATE_INTERPOLATE

}  // namespace tetvox::cuda
