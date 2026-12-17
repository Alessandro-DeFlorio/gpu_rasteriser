// Candidate kernels of the ops 7-9 tuning pass (interpolation_candidates.cu). The public ops
// they are timed against are the Phase 3B kernels of csrc/src/interpolation_cuda.cu.
#pragma once

#include <cmath>

#include "cuda_common.cuh"
#include "interpolation_common.hpp"
#include "tetvox/cuda.hpp"

namespace candidates {

using tetvox::interpolate_channel;
using tetvox::Real;
using tetvox::reconstruct_barycentrics;
namespace detail = tetvox::cuda::detail;

inline constexpr int64_t max_items = detail::max_blocks * detail::threads_per_block;
inline constexpr unsigned full_warp = 0xffffffffu;

// Calls body(t) on every thread of whole blocks, so that all lanes of a warp reach the warp
// collectives of the body. The body tests its own range.
template <class Body>
__global__ void every_thread_kernel(Body body) {
  body(static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x);
}

template <class Body>
void for_every_thread(int64_t n, const Body& body, cudaStream_t stream) {
  if (n <= 0) {
    return;
  }
  detail::check_launch_size(n);
  const int64_t blocks = 1 + (n - 1) / detail::threads_per_block;
  every_thread_kernel<<<static_cast<unsigned int>(blocks), detail::threads_per_block, 0, stream>>>(
      body);
  detail::check(cudaGetLastError());
}

constexpr int log2_of(int k) { return k == 1 ? 0 : 1 + log2_of(k / 2); }
template <int K>
inline constexpr int log2_lanes = log2_of(K);

// ---------------------------------------------------------------- op 7

// One thread per sample with the layout fixed at compile time.
template <Real T, std::size_t D, bool First>
struct ForwardOne {
  const int32_t* simplex_id;
  const T* bary;
  const int32_t* simplices;
  const T* values;
  int64_t num_samples;
  int64_t num_channels;
  T* field;

  __device__ void operator()(int64_t i) const {
    const int64_t step = First ? num_samples : 1;
    T* __restrict__ out = field + (First ? i : i * num_channels);
    const int64_t owner = simplex_id[i];
    if (owner == -1) {
      for (int64_t c = 0; c < num_channels; ++c) {
        out[c * step] = T{0};
      }
      return;
    }
    const auto weights = reconstruct_barycentrics<T, D>(bary + i * D);
    const int32_t* indices = simplices + owner * (D + 1);
    const T* __restrict__ rows[D + 1];
    for (std::size_t j = 0; j <= D; ++j) {
      rows[j] = values + indices[j] * num_channels;
    }
    for (int64_t c = 0; c < num_channels; ++c) {
      T local[D + 1];
      for (std::size_t j = 0; j <= D; ++j) {
        local[j] = rows[j][c];
      }
      out[c * step] = interpolate_channel<T, D, T>(weights, local);
    }
  }
};

// One thread per sample, U channels gathered before their stores.
template <Real T, std::size_t D, bool First, int U>
struct ForwardUnroll {
  const int32_t* simplex_id;
  const T* bary;
  const int32_t* simplices;
  const T* values;
  int64_t num_samples;
  int64_t num_channels;
  T* field;

  __device__ void operator()(int64_t i) const {
    const int64_t step = First ? num_samples : 1;
    T* __restrict__ out = field + (First ? i : i * num_channels);
    const int64_t owner = simplex_id[i];
    if (owner == -1) {
      for (int64_t c = 0; c < num_channels; ++c) {
        out[c * step] = T{0};
      }
      return;
    }
    const auto weights = reconstruct_barycentrics<T, D>(bary + i * D);
    const int32_t* indices = simplices + owner * (D + 1);
    const T* __restrict__ rows[D + 1];
    for (std::size_t j = 0; j <= D; ++j) {
      rows[j] = values + indices[j] * num_channels;
    }
    int64_t c = 0;
    for (; c + U <= num_channels; c += U) {
      T local[U][D + 1];
      for (int k = 0; k < U; ++k) {
        for (std::size_t j = 0; j <= D; ++j) {
          local[k][j] = rows[j][c + k];
        }
      }
      for (int k = 0; k < U; ++k) {
        out[(c + k) * step] = interpolate_channel<T, D, T>(weights, local[k]);
      }
    }
    for (; c < num_channels; ++c) {
      T local[D + 1];
      for (std::size_t j = 0; j <= D; ++j) {
        local[j] = rows[j][c];
      }
      out[c * step] = interpolate_channel<T, D, T>(weights, local);
    }
  }
};

// K lanes per sample, channels last. Lane l takes channels l, l + K, ...
template <Real T, std::size_t D, int K>
struct ForwardLanes {
  const int32_t* simplex_id;
  const T* bary;
  const int32_t* simplices;
  const T* values;
  int64_t num_channels;
  T* field;

  __device__ void operator()(int64_t t) const {
    const int64_t i = t >> log2_lanes<K>;
    const int64_t lane = t & (K - 1);
    T* __restrict__ out = field + i * num_channels;
    const int64_t owner = simplex_id[i];
    if (owner == -1) {
      for (int64_t c = lane; c < num_channels; c += K) {
        out[c] = T{0};
      }
      return;
    }
    const auto weights = reconstruct_barycentrics<T, D>(bary + i * D);
    const int32_t* indices = simplices + owner * (D + 1);
    const T* __restrict__ rows[D + 1];
    for (std::size_t j = 0; j <= D; ++j) {
      rows[j] = values + indices[j] * num_channels;
    }
    for (int64_t c = lane; c < num_channels; c += K) {
      T local[D + 1];
      for (std::size_t j = 0; j <= D; ++j) {
        local[j] = rows[j][c];
      }
      out[c] = interpolate_channel<T, D, T>(weights, local);
    }
  }
};

// K lanes per sample with run-time strides: either layout.
template <Real T, std::size_t D, int K>
struct ForwardStrided {
  const int32_t* simplex_id;
  const T* bary;
  const int32_t* simplices;
  const T* values;
  int64_t num_channels;
  tetvox::detail::ChannelStrides sample;
  T* field;

  __device__ void operator()(int64_t t) const {
    const int64_t i = t / K;
    T* __restrict__ out = field + i * sample.row;
    const int64_t step = sample.channel;
    const int64_t owner = simplex_id[i];
    if (owner == -1) {
      for (int64_t c = t % K; c < num_channels; c += K) {
        out[c * step] = T{0};
      }
      return;
    }
    const auto weights = reconstruct_barycentrics<T, D>(bary + i * D);
    const int32_t* indices = simplices + owner * (D + 1);
    const T* __restrict__ rows[D + 1];
    for (std::size_t j = 0; j <= D; ++j) {
      rows[j] = values + indices[j] * num_channels;
    }
    for (int64_t c = t % K; c < num_channels; c += K) {
      T local[D + 1];
      for (std::size_t j = 0; j <= D; ++j) {
        local[j] = rows[j][c];
      }
      out[c * step] = interpolate_channel<T, D, T>(weights, local);
    }
  }
};

// The same for op 9, on every thread of whole warps.
template <Real T, std::size_t D, int K>
struct BaryStrided {
  const int32_t* simplex_id;
  const int32_t* simplices;
  const T* values;
  const T* grad_field;
  int64_t num_samples;
  int64_t num_channels;
  tetvox::detail::ChannelStrides sample;
  T* grad_bary;

  __device__ void operator()(int64_t t) const {
    const int64_t i = t / K;
    const int64_t lane = t % K;
    const bool inside = i < num_samples;
    const int64_t owner = inside ? simplex_id[i] : -1;
    const int64_t start = i * sample.row;
    const int64_t step = sample.channel;
    bool nonzero = false;
    if (owner != -1) {
      for (int64_t c = lane; c < num_channels && !nonzero; c += K) {
        nonzero = grad_field[start + c * step] != T{0};
      }
    }
    const unsigned votes = __ballot_sync(full_warp, nonzero);
    const bool active = ((votes >> (t % 32 - lane)) & (full_warp >> (32 - K))) != 0;
    T sums[D]{};
    if (active) {
      const int32_t* indices = simplices + owner * (D + 1);
      const T* rows[D + 1];
      for (std::size_t j = 0; j <= D; ++j) {
        rows[j] = values + indices[j] * num_channels;
      }
      for (int64_t c = lane; c < num_channels; c += K) {
        const T u = grad_field[start + c * step];
        const T base = rows[0][c];
        for (std::size_t m = 0; m < D; ++m) {
          sums[m] += (rows[m + 1][c] - base) * u;
        }
      }
    }
    for (int offset = K / 2; offset > 0; offset /= 2) {
      for (std::size_t m = 0; m < D; ++m) {
        sums[m] += __shfl_down_sync(full_warp, sums[m], offset);
      }
    }
    if (inside && lane == 0) {
      for (std::size_t m = 0; m < D; ++m) {
        grad_bary[i * D + m] = sums[m];
      }
    }
  }
};

// ---------------------------------------------------------------- op 9

template <Real T, std::size_t D, bool First>
struct BaryOne {
  const int32_t* simplex_id;
  const int32_t* simplices;
  const T* values;
  const T* grad_field;
  int64_t num_samples;
  int64_t num_channels;
  T* grad_bary;

  __device__ void operator()(int64_t i) const {
    const int64_t step = First ? num_samples : 1;
    const T* __restrict__ upstream = grad_field + (First ? i : i * num_channels);
    const int64_t owner = simplex_id[i];
    T sums[D]{};
    if (owner != -1) {
      bool nonzero = false;
      for (int64_t c = 0; c < num_channels && !nonzero; ++c) {
        nonzero = upstream[c * step] != T{0};
      }
      if (nonzero) {
        const int32_t* indices = simplices + owner * (D + 1);
        const T* __restrict__ rows[D + 1];
        for (std::size_t j = 0; j <= D; ++j) {
          rows[j] = values + indices[j] * num_channels;
        }
        for (int64_t c = 0; c < num_channels; ++c) {
          const T u = upstream[c * step];
          const T base = rows[0][c];
          for (std::size_t m = 0; m < D; ++m) {
            sums[m] += (rows[m + 1][c] - base) * u;
          }
        }
      }
    }
    for (std::size_t m = 0; m < D; ++m) {
      grad_bary[i * D + m] = sums[m];
    }
  }
};

// BaryOne with single differences from the shipped kernel. Guard: the inside test without a
// ballot. Flat: the scan and the sums in two sibling blocks. Plain: rows without restrict.
template <Real T, std::size_t D, bool Guard, bool Flat, bool Plain>
struct BaryProbe {
  const int32_t* simplex_id;
  const int32_t* simplices;
  const T* values;
  const T* grad_field;
  int64_t num_samples;
  int64_t num_channels;
  T* grad_bary;

  __device__ void sum(const T* __restrict__ upstream, int64_t step, int64_t owner,
                      T (&sums)[D]) const {
    const int32_t* indices = simplices + owner * (D + 1);
    if (Plain) {
      const T* rows[D + 1];
      for (std::size_t j = 0; j <= D; ++j) {
        rows[j] = values + indices[j] * num_channels;
      }
      for (int64_t c = 0; c < num_channels; ++c) {
        const T u = upstream[c * step];
        const T base = rows[0][c];
        for (std::size_t m = 0; m < D; ++m) {
          sums[m] += (rows[m + 1][c] - base) * u;
        }
      }
    } else {
      const T* __restrict__ rows[D + 1];
      for (std::size_t j = 0; j <= D; ++j) {
        rows[j] = values + indices[j] * num_channels;
      }
      for (int64_t c = 0; c < num_channels; ++c) {
        const T u = upstream[c * step];
        const T base = rows[0][c];
        for (std::size_t m = 0; m < D; ++m) {
          sums[m] += (rows[m + 1][c] - base) * u;
        }
      }
    }
  }

  __device__ void operator()(int64_t i) const {
    const bool inside = !Guard || i < num_samples;
    const int64_t step = num_samples;
    const T* __restrict__ upstream = grad_field + i;
    const int64_t owner = inside ? simplex_id[i] : -1;
    T sums[D]{};
    if (Flat) {
      bool nonzero = false;
      if (owner != -1) {
        for (int64_t c = 0; c < num_channels && !nonzero; ++c) {
          nonzero = upstream[c * step] != T{0};
        }
      }
      if (nonzero) {
        sum(upstream, step, owner, sums);
      }
    } else if (owner != -1) {
      bool nonzero = false;
      for (int64_t c = 0; c < num_channels && !nonzero; ++c) {
        nonzero = upstream[c * step] != T{0};
      }
      if (nonzero) {
        sum(upstream, step, owner, sums);
      }
    }
    if (inside) {
      for (std::size_t m = 0; m < D; ++m) {
        grad_bary[i * D + m] = sums[m];
      }
    }
  }
};

// K lanes per sample, channels last. Every lane of a warp reaches the ballot and the shuffles.
template <Real T, std::size_t D, int K>
struct BaryLanes {
  const int32_t* simplex_id;
  const int32_t* simplices;
  const T* values;
  const T* grad_field;
  int64_t num_samples;
  int64_t num_channels;
  T* grad_bary;

  __device__ void operator()(int64_t t) const {
    const int64_t i = t >> log2_lanes<K>;
    const int64_t lane = t & (K - 1);
    const bool inside = i < num_samples;
    const int64_t owner = inside ? simplex_id[i] : -1;
    const T* __restrict__ upstream = grad_field + i * num_channels;
    bool nonzero = false;
    if (owner != -1) {
      for (int64_t c = lane; c < num_channels && !nonzero; c += K) {
        nonzero = upstream[c] != T{0};
      }
    }
    // The lanes of this sample start at a multiple of K within the warp.
    const unsigned votes = __ballot_sync(full_warp, nonzero);
    const unsigned mine = (votes >> ((t & 31) - lane)) & (full_warp >> (32 - K));
    T sums[D]{};
    if (mine != 0) {
      const int32_t* indices = simplices + owner * (D + 1);
      const T* __restrict__ rows[D + 1];
      for (std::size_t j = 0; j <= D; ++j) {
        rows[j] = values + indices[j] * num_channels;
      }
      for (int64_t c = lane; c < num_channels; c += K) {
        const T u = upstream[c];
        const T base = rows[0][c];
        for (std::size_t m = 0; m < D; ++m) {
          sums[m] += (rows[m + 1][c] - base) * u;
        }
      }
    }
    for (int offset = K / 2; offset > 0; offset /= 2) {
      for (std::size_t m = 0; m < D; ++m) {
        sums[m] += __shfl_down_sync(full_warp, sums[m], offset);
      }
    }
    if (lane == 0 && inside) {
      for (std::size_t m = 0; m < D; ++m) {
        grad_bary[i * D + m] = sums[m];
      }
    }
  }
};

// ---------------------------------------------------------------- op 8

template <Real T, std::size_t D>
struct Scatter {
  const int32_t* simplex_id;
  const T* bary;
  const int32_t* simplices;
  const T* grad_field;
  int64_t num_channels;
  tetvox::detail::ChannelStrides sample;
  double* sums;

  __device__ void operator()(int64_t i, int64_t c) const {
    const int64_t owner = simplex_id[i];
    if (owner == -1) {
      return;
    }
    const auto weights = reconstruct_barycentrics<T, D>(bary + i * D);
    const T u = grad_field[sample(i, c)];
    if (u == T{0} && (isfinite(weights.pi[0]) ||
                      tetvox::detail::zero_upstream(grad_field, sample, i, num_channels))) {
      return;
    }
    const int32_t* indices = simplices + owner * (D + 1);
    for (std::size_t j = 0; j <= D; ++j) {
      atomicAdd(sums + indices[j] * num_channels + c,
                static_cast<double>(weights.pi[j]) * static_cast<double>(u));
    }
  }
};

// Thread k in grad_field memory order (the Phase 3B mapping).
template <Real T, std::size_t D>
struct MemoryOrder {
  Scatter<T, D> scatter;
  int64_t inner;
  bool channels_first;

  __device__ void operator()(int64_t k) const {
    const int64_t outer = k / inner;
    const int64_t rest = k - outer * inner;
    scatter(channels_first ? rest : outer, channels_first ? outer : rest);
  }
};

// Thread k = i C + c in both layouts.
template <Real T, std::size_t D>
struct SampleMajor {
  Scatter<T, D> scatter;

  __device__ void operator()(int64_t k) const {
    const int64_t i = k / scatter.num_channels;
    scatter(i, k - i * scatter.num_channels);
  }
};

// Channels along x and samples along y of a 2D block.
template <class Body>
__global__ void tile_kernel(int64_t num_samples, int64_t num_channels, Body body) {
  const int64_t c = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
  if (c < num_channels && i < num_samples) {
    body(i, c);
  }
}

template <class Body>
void for_each_tile(int64_t num_samples, int64_t num_channels, int width, int height,
                   const Body& body, cudaStream_t stream) {
  const dim3 grid(static_cast<unsigned>(1 + (num_samples - 1) / height),
                  static_cast<unsigned>(1 + (num_channels - 1) / width));
  tile_kernel<<<grid, dim3(width, height), 0, stream>>>(num_samples, num_channels, body);
  detail::check(cudaGetLastError());
}

struct Narrow {
  const double* sums;
  float* out;

  __device__ void operator()(int64_t k) const { out[k] = static_cast<float>(sums[k]); }
};

}  // namespace candidates
