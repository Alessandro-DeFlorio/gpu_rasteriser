// Asynchronous interpolation and its gradients on the caller's sampled raster (ADR 0017).
#include <cmath>
#include <concepts>

#include "cuda_common.cuh"
#include "interpolation_common.hpp"
#include "tetvox/cuda.hpp"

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

// Calls body(c) for the channels lane, lane + K, ... of one lane. Every lane runs the same
// whole passes, then at most one more. A loop bounded per lane gave the lanes of a sample
// different trip counts, and nvcc's unrolling by four split them whenever the counts
// straddled a multiple of four: 9.5 ms against 6.8 for float32 op 7 with 45 channels.
template <int K, class Body>
__device__ void for_each_lane_channel(int64_t lane, int64_t num_channels, const Body& body) {
  const int64_t whole = num_channels / K;
  for (int64_t pass = 0; pass < whole; ++pass) {
    body(pass * K + lane);
  }
  if (lane < num_channels - whole * K) {
    body(whole * K + lane);
  }
}

// Op 7. Thread t is lane t mod K of sample t / K and writes channels lane, lane + K, ...
// Every channel is the same native-dtype sum whatever the mapping (ADR 0017 D1).
template <Real T, std::size_t D, bool First, int K>
struct InterpolateLanes {
  const int32_t* simplex_id;
  const T* bary;
  const int32_t* simplices;
  const T* values;
  int64_t num_samples;
  int64_t num_channels;
  T* field;

  __device__ void operator()(int64_t t) const {
    const int64_t i = t / K;
    const int64_t lane = t % K;
    // Elements between the channels of a sample. The host checked that field overlaps no
    // input (ADR 0017 D4).
    const int64_t step = First ? num_samples : 1;
    T* __restrict__ out = field + (First ? i : i * num_channels);
    const int64_t owner = simplex_id[i];
    if (owner == -1) {
      for_each_lane_channel<K>(lane, num_channels, [&](int64_t c) { out[c * step] = T{0}; });
      return;
    }
    const auto weights = reconstruct_barycentrics<T, D>(bary + i * D);
    const int32_t* indices = simplices + owner * (D + 1);
    // Load connectivity once. Indexing simplices inside the channel loop made nvcc reload
    // the same D + 1 indices and recompute each vertex offset for every channel.
    const T* __restrict__ rows[D + 1];
    for (std::size_t j = 0; j <= D; ++j) {
      rows[j] = values + indices[j] * num_channels;
    }
    for_each_lane_channel<K>(lane, num_channels, [&](int64_t c) {
      T local[D + 1];
      for (std::size_t j = 0; j <= D; ++j) {
        local[j] = rows[j][c];
      }
      out[c * step] = interpolate_channel<T, D, T>(weights, local);
    });
  }
};

// Op 9: D dot products of values[m] - values[0] with the upstream vector, in the input dtype
// (ADR 0017 D1). Thread t is lane t mod K of sample t / K and sums channels lane, lane + K, ...
// The K partial sums are then added in a fixed tree, so a launch repeats bit for bit. With
// K > 1 launch with for_each_thread: threads past the last sample take part in the ballot and
// the shuffles. With K = 1 there are neither, and for_each spares each thread the range test,
// which cost 1.5 ms of 9.4 on the adult atlas with 44 channels first.
template <Real T, std::size_t D, bool First, int K>
struct VjpBaryLanes {
  const int32_t* simplex_id;
  const int32_t* simplices;
  const T* values;
  const T* grad_field;
  int64_t num_samples;
  int64_t num_channels;
  T* grad_bary;

  __device__ void operator()(int64_t t) const {
    const int64_t i = t / K;
    const int64_t lane = t % K;
    const bool inside = K == 1 || i < num_samples;
    const int64_t owner = inside ? simplex_id[i] : -1;
    // Elements between the channels of a sample. The inputs are only read, so restrict is
    // safe even if they overlap. Without it one thread per sample was 10 % slower at odd
    // widths below 16.
    const int64_t step = First ? num_samples : 1;
    const T* __restrict__ upstream = grad_field + (First ? i : i * num_channels);
    bool nonzero = false;
    if (owner != -1) {
      for (int64_t c = lane; c < num_channels && !nonzero; c += K) {
        nonzero = upstream[c * step] != T{0};
      }
    }
    // An inactive sample must not use nonfinite values (ADR 0015): the K lanes of a sample
    // test its whole upstream vector together. Their votes are K consecutive bits of the
    // ballot. A single nonzero component, including NaN, enables every channel of every lane.
    bool active = nonzero;
    if constexpr (K > 1) {
      const unsigned votes = __ballot_sync(detail::full_warp, nonzero);
      const unsigned of_sample = detail::full_warp >> (detail::warp_size - K);
      active = (votes >> (t % detail::warp_size - lane) & of_sample) != 0;
    }
    T sums[D]{};
    if (active) {
      const int32_t* indices = simplices + owner * (D + 1);
      const T* __restrict__ rows[D + 1];
      for (std::size_t j = 0; j <= D; ++j) {
        rows[j] = values + indices[j] * num_channels;
      }
      for_each_lane_channel<K>(lane, num_channels, [&](int64_t c) {
        const T u = upstream[c * step];
        const T base = rows[0][c];
        for (std::size_t m = 0; m < D; ++m) {
          sums[m] += (rows[m + 1][c] - base) * u;
        }
      });
    }
    // Lane 0 ends with the sum of its sample's K lanes. The other lanes hold partial sums,
    // also of neighbouring samples, that nothing reads.
    for (int offset = K / 2; offset > 0; offset /= 2) {
      for (std::size_t m = 0; m < D; ++m) {
        sums[m] += __shfl_down_sync(detail::full_warp, sums[m], offset);
      }
    }
    if (inside && lane == 0) {
      for (std::size_t m = 0; m < D; ++m) {
        grad_bary[i * D + m] = sums[m];
      }
    }
  }
};

// Op 8, one thread per term k = i C + c in both layouts. It adds pi_j * grad_field[i, c] to
// the D + 1 vertex rows of its sample's owner, widening both factors before the product. In
// this order the lanes of a warp hold different channels and so add to different sums.
// Neighbouring samples often share vertices: threads in channels-first memory order held one
// channel of 32 of them and collided on the same sums.
template <Real T, std::size_t D>
struct ScatterToVertices {
  const int32_t* simplex_id;
  const T* bary;
  const int32_t* simplices;
  const T* grad_field;
  int64_t num_channels;
  detail::ChannelStrides sample;
  double* sums;  // (num_vertices, num_channels), zeroed.

  __device__ void operator()(int64_t k) const {
    const int64_t i = k / num_channels;
    const int64_t c = k - i * num_channels;
    const int64_t owner = simplex_id[i];
    if (owner == -1) {
      return;
    }
    const auto weights = reconstruct_barycentrics<T, D>(bary + i * D);
    const T u = grad_field[sample(i, c)];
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

// Op 10. Only the CPU checks the owner's status. An inactive sample reads no weights.
template <Real T, std::size_t D>
struct ScatterMoments {
  const int32_t* simplex_id;
  const T* bary;
  const T* grad_bary;
  double* sums;

  __device__ void operator()(int64_t i) const {
    const int64_t owner = simplex_id[i];
    if (owner == -1 || detail::zero_upstream(grad_bary, {D, 1}, i, D)) {
      return;
    }
    const auto weights = reconstruct_barycentrics<T, D>(bary + i * D);
    double* row = sums + owner * (D + 1) * D;
    for (std::size_t j = 0; j <= D; ++j) {
      const double weight = weights.pi[j];
      for (std::size_t m = 0; m < D; ++m) {
        const double u = grad_bary[i * D + m];
        atomicAdd(row + j * D + m, weight * u);
      }
    }
  }
};

// Op 11. One inverse per ok simplex, with the zero test on each corner (ADR 0017).
template <Real T, std::size_t D>
struct ScatterPositions {
  const SimplexStatus* status;
  const int64_t* normals;
  const T* bary_scale;
  const int32_t* simplices;
  const T* moments;
  double* sums;

  __device__ void operator()(int64_t s) const {
    if (status[s] != SimplexStatus::ok) {
      return;
    }
    constexpr int64_t width = (D + 1) * D;
    double inverse[D][D];
    simplex_inverse(normals + s * width, bary_scale[s], inverse);
    for (std::size_t j = 0; j <= D; ++j) {
      const T* moment = moments + s * width + j * D;
      if (detail::zero_upstream(moment, {D, 1}, 0, D)) {
        continue;
      }
      double grad[D];
      corner_position_grad(moment, inverse, grad);
      const int64_t vertex = simplices[s * (D + 1) + j];
      for (std::size_t d = 0; d < D; ++d) {
        atomicAdd(sums + vertex * D + d, grad[d]);
      }
    }
  }
};

// Both launch limits apply before the first write, including for double outputs (ADR 0017).
template <Real T, class MakeBody>
void scatter_geometry(int64_t count, T* out, int64_t size, cudaStream_t stream,
                      const MakeBody& make_body) {
  detail::check_launch_size(count);
  detail::check_launch_size(size);
  if (size == 0) {
    return;
  }
  if (count == 0) {
    detail::fill_bytes(out, size, detail::zero_byte, stream);
    return;
  }
  const auto scatter = [&](double* sums) {
    detail::fill_bytes(sums, size, detail::zero_byte, stream);
    detail::for_each(count, make_body(sums), stream);
  };
  if constexpr (std::same_as<T, float>) {
    const detail::Temporary<double> sums(size, stream);
    scatter(sums.get());
    detail::for_each(size, NarrowSums{sums.get(), out}, stream);
  } else {
    scatter(out);
  }
}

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
