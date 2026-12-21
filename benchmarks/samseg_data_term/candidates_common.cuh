// Shared parts of the Phase 5A candidates for CUDA accumulate_samseg (ADR 0018, brief I5):
// the call record of the C entry points, stage timing, the per-voxel term and the cost
// reduction. Benchmark code, not library code. D = 3 only.
#pragma once

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>

#include "k3_launchers.cuh"
#include "tetvox/interpolation.hpp"

namespace candidates {

using tetvox::Barycentrics;
using tetvox::ChannelLayout;
using tetvox::Real;
using tetvox::SimplexRecord;
using tetvox::SimplexSetupView;
using tetvox::SimplexStatus;
namespace gpu = tetvox::cuda::detail;

inline constexpr std::size_t dim = 3;
inline constexpr int corners = dim + 1;
inline constexpr int width = corners * dim;  // moments of one simplex
// The summed cost is spread over this many double slots, so that no single address takes
// every atomic. The host adds them up. As in the first experiment (samseg_kernels.cu).
inline constexpr int cost_slots = 1024;
inline constexpr double rejected = std::numeric_limits<double>::infinity();

// One call in the public argument order of ADR 0018, as ctypes passes it. Real arrays are
// float32 or float64, and the likelihoods (X, Y, Z, C) or (C, X, Y, Z), according to the
// entry point.
struct SamsegCall {
  int64_t num_simplices;
  const int64_t* normals;
  const int64_t* offsets;
  const void* fractions;
  const void* bary_scale;
  const int64_t* box_lo;
  const int64_t* box_hi;
  const uint8_t* status;
  int64_t shape[dim];
  const int32_t* simplices;
  int64_t num_vertices;
  const void* alphas;
  const void* likelihoods;
  int64_t num_channels;
  const uint8_t* mask;  // null selects every voxel
  double evidence_floor;
  void* moments;
  void* stream;
};

inline constexpr int max_stages = 12;

// Filled when a call is profiled: host time until each stage was queued (waits included) and
// the device time between the stream events recorded after consecutive stages.
struct StageTimes {
  int count;
  double host_ms[max_stages];
  double device_ms[max_stages];
};

// Marks the end of each stage of one call. Does nothing without an output record, so the
// timed calls carry no events.
class Stages {
 public:
  Stages(StageTimes* out, cudaStream_t stream) : out_(out), stream_(stream) {
    if (out_ != nullptr) {
      out_->count = 0;
      for (cudaEvent_t& event : events_) {
        gpu::check(cudaEventCreate(&event));
      }
      gpu::check(cudaEventRecord(events_[0], stream_));
      last_ = std::chrono::steady_clock::now();
    }
  }
  ~Stages() {
    if (out_ == nullptr) {
      return;
    }
    cudaStreamSynchronize(stream_);
    for (int i = 0; i < out_->count; ++i) {
      float ms = 0;
      cudaEventElapsedTime(&ms, events_[i], events_[i + 1]);
      out_->device_ms[i] = ms;
    }
    for (cudaEvent_t& event : events_) {
      cudaEventDestroy(event);
    }
  }
  Stages(const Stages&) = delete;
  Stages& operator=(const Stages&) = delete;

  void mark() {
    if (out_ == nullptr) {
      return;
    }
    const auto now = std::chrono::steady_clock::now();
    out_->host_ms[out_->count] = std::chrono::duration<double, std::milli>(now - last_).count();
    last_ = now;
    gpu::check(cudaEventRecord(events_[++out_->count], stream_));
  }

 private:
  StageTimes* out_;
  cudaStream_t stream_;
  cudaEvent_t events_[max_stages + 1]{};
  std::chrono::steady_clock::time_point last_;
};

template <Real T>
SimplexSetupView<T, dim> setup_of(const SamsegCall& call) {
  return {call.num_simplices,
          const_cast<int64_t*>(call.normals),
          const_cast<int64_t*>(call.offsets),
          const_cast<T*>(static_cast<const T*>(call.fractions)),
          const_cast<T*>(static_cast<const T*>(call.bary_scale)),
          const_cast<int64_t*>(call.box_lo),
          const_cast<int64_t*>(call.box_hi),
          const_cast<SimplexStatus*>(reinterpret_cast<const SimplexStatus*>(call.status))};
}

inline tetvox::GridShape<dim> shape_of(const SamsegCall& call) {
  return {call.shape[0], call.shape[1], call.shape[2]};
}

inline int64_t voxels_of(const SamsegCall& call) {
  return call.shape[0] * call.shape[1] * call.shape[2];
}

// Which likelihoods the voxel code reads with channels first. The candidates read `all`. The
// others are ablations with the same instructions, not valid operations.
enum class Reads {
  all,
  one_class,  // every class from the volume of class 0: one cache sector per voxel, not C
  window      // voxels modulo window_voxels: C sectors per voxel, but all of them stay in L2
};
inline constexpr int64_t window_voxels = 1 << 14;  // 448 KiB of float32 for seven classes

// What every voxel kernel reads besides the geometry. Z is the type of the mixture, its
// logarithm and the division: T (ADR 0018, decision 7) or double. Layout is that of the
// likelihoods; alphas always are (N, C).
template <Real T, Real Z, ChannelLayout Layout, Reads Read = Reads::all>
struct CostData {
  using Input = T;
  using Mixture = Z;
  const int32_t* simplices;
  const T* alphas;
  const T* likelihoods;
  const uint8_t* mask;
  int64_t num_channels;
  int64_t num_voxels;
  Z floor;

  explicit CostData(const SamsegCall& call)
      : simplices(call.simplices),
        alphas(static_cast<const T*>(call.alphas)),
        likelihoods(static_cast<const T*>(call.likelihoods)),
        mask(call.mask),
        num_channels(call.num_channels),
        num_voxels(voxels_of(call)),
        floor(static_cast<Z>(call.evidence_floor)) {}

  __device__ bool selected(int64_t voxel) const { return mask == nullptr || mask[voxel] != 0; }

  // The likelihood of class c at a voxel is likelihoods_at(voxel)[c * channel_stride()], with
  // the strides of the CPU operation (accumulate_cpu.cpp).
  __device__ const T* likelihoods_at(int64_t voxel) const {
    if constexpr (Layout == ChannelLayout::last) {
      return likelihoods + voxel * num_channels;
    } else {
      return likelihoods + (Read == Reads::window ? voxel % window_voxels : voxel);
    }
  }
  __device__ int64_t channel_stride() const {
    if constexpr (Layout == ChannelLayout::last) {
      return 1;
    } else if constexpr (Read == Reads::all) {
      return num_voxels;
    } else {
      return Read == Reads::window ? window_voxels : 0;
    }
  }
};

// Adds the classes [first, end) to l_j = sum_c l_c alpha_{j,c} for the four corners, in T
// (ADR 0018, decision 2).
template <class Data, Real T>
__device__ __forceinline__ void add_classes(const Data& data, int64_t voxel,
                                            const T* const (&alpha)[corners], int64_t first,
                                            int64_t end, T (&l)[corners]) {
  const T* likelihood = data.likelihoods_at(voxel);
  const int64_t stride = data.channel_stride();
  for (int64_t c = first; c < end; ++c) {
    const T lc = likelihood[c * stride];
    for (int j = 0; j < corners; ++j) {
      l[j] += lc * alpha[j][c];
    }
  }
}

// The cost of one voxel and its derivative with respect to pi_1..pi_D, with the formula and
// the evidence test of the CPU operation (accumulate_cpu.cpp): z = floor + sum_j pi_j l_j,
// cost = -log z, grad_m = (l_0 - l_m) / z. A nonpositive or nonfinite z gives +inf.
template <Real Z>
struct VoxelTerm {
  double cost;
  Z grad[dim];
};

template <Real T, Real Z>
__device__ __forceinline__ VoxelTerm<Z> voxel_term(const T (&l)[corners],
                                                   const Barycentrics<T, dim>& weights, Z floor) {
  Z z = floor;
  for (int j = 0; j < corners; ++j) {
    z += static_cast<Z>(weights.pi[j]) * static_cast<Z>(l[j]);
  }
  VoxelTerm<Z> term{};
  if (!(z > Z{0}) || !isfinite(z)) {
    term.cost = rejected;
    return term;
  }
  term.cost = -static_cast<double>(log(z));
  for (std::size_t m = 0; m < dim; ++m) {
    term.grad[m] = (static_cast<Z>(l[0]) - static_cast<Z>(l[m + 1])) / z;
  }
  return term;
}

// The four alpha rows of a simplex.
template <class Data, Real T>
__device__ __forceinline__ void alpha_rows(const Data& data, int64_t simplex,
                                           const T* (&alpha)[corners]) {
  const int32_t* vertices = data.simplices + simplex * corners;
  for (int j = 0; j < corners; ++j) {
    alpha[j] = data.alphas + static_cast<int64_t>(vertices[j]) * data.num_channels;
  }
}

// Adds the warp's summed cost to one slot. Every lane of the warp must call this.
__device__ __forceinline__ void add_warp_cost(double cost, double* slots) {
  for (int offset = gpu::warp_size / 2; offset > 0; offset >>= 1) {
    cost += __shfl_down_sync(gpu::full_warp, cost, offset);
  }
  if (threadIdx.x % gpu::warp_size == 0) {
    const unsigned warp = blockIdx.x * (blockDim.x / gpu::warp_size) + threadIdx.x / gpu::warp_size;
    atomicAdd(slots + warp % cost_slots, cost);
  }
}

// The zeroed cost slots of one call and their sum on the host. Reading waits for the stream.
class CostSlots {
 public:
  explicit CostSlots(cudaStream_t stream) : slots_(cost_slots, stream), stream_(stream) {
    gpu::fill_bytes(slots_.get(), cost_slots, gpu::zero_byte, stream);
  }
  double* get() const { return slots_.get(); }
  double read() const {
    double host[cost_slots];
    gpu::check(cudaMemcpyAsync(host, slots_.get(), sizeof(host), cudaMemcpyDeviceToHost, stream_));
    gpu::check(cudaStreamSynchronize(stream_));
    double total = 0;
    for (const double slot : host) {
      total += slot;
    }
    return total;
  }

 private:
  gpu::Temporary<double> slots_;
  cudaStream_t stream_;
};

// The result of ADR 0018, decision 4: a nonfinite total clears the moments and returns +inf.
template <Real T>
double finish(double total, const SamsegCall& call, cudaStream_t stream) {
  if (std::isfinite(total)) {
    return total;
  }
  gpu::fill_bytes(static_cast<T*>(call.moments), call.num_simplices * width, gpu::zero_byte,
                  stream);
  return rejected;
}

// Sets the flag when a simplex is skipped.
struct FlagSkipped {
  const uint8_t* status;
  int* flag;

  __device__ void operator()(int64_t s) const {
    if (status[s] != 0) {
      atomicExch(flag, 1);
    }
  }
};

// Whether any simplex is skipped. Waits for the stream, as count_skipped does.
inline bool any_skipped(const SamsegCall& call, cudaStream_t stream) {
  const gpu::Temporary<int> flag(1, stream);
  gpu::fill_bytes(flag.get(), 1, gpu::zero_byte, stream);
  gpu::for_each(call.num_simplices, FlagSkipped{call.status, flag.get()}, stream);
  return gpu::read_back(flag.get(), stream) != 0;
}

struct NarrowSums {
  const double* sums;
  float* out;

  __device__ void operator()(int64_t k) const { out[k] = static_cast<float>(sums[k]); }
};

// Zeroed double sums for an atomic scatter into `out`, as in the library's scatter_geometry:
// a stream-ordered temporary that narrow() rounds once for float, the output itself for double.
template <Real T>
class DoubleSums {
 public:
  DoubleSums(T* out, int64_t size, cudaStream_t stream) : out_(out), size_(size), stream_(stream) {
    if constexpr (std::same_as<T, float>) {
      gpu::check(cudaMallocAsync(&sums_, static_cast<std::size_t>(size) * sizeof(double), stream));
    } else {
      sums_ = out;
    }
    gpu::fill_bytes(get(), size, gpu::zero_byte, stream);
  }
  ~DoubleSums() {
    if constexpr (std::same_as<T, float>) {
      cudaFreeAsync(sums_, stream_);
    }
  }
  DoubleSums(const DoubleSums&) = delete;
  DoubleSums& operator=(const DoubleSums&) = delete;

  double* get() const { return static_cast<double*>(sums_); }
  void narrow() const {
    if constexpr (std::same_as<T, float>) {
      gpu::for_each(size_, NarrowSums{get(), out_}, stream_);
    }
  }

 private:
  T* out_;
  int64_t size_;
  cudaStream_t stream_;
  void* sums_ = nullptr;
};

}  // namespace candidates
