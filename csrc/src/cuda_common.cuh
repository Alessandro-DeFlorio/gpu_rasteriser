// Launch helpers of the CUDA backend: error check, one-thread-per-index and whole-warp launches,
// stream-ordered temporaries, fills, reductions in double and read-backs. Shared by the .cu files,
// the K3 launcher (k3_launchers.cuh) and the benchmarks. Private to the library: not installed.
#pragma once

#include <cuda_runtime.h>

#include <climits>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "common.hpp"

namespace tetvox::cuda::detail {

// The helpers of common.hpp and raster.hpp (tetvox::detail) are found through this namespace, so
// `detail::` names both sets inside tetvox::cuda.
using namespace tetvox::detail;

// One thread per index (setup, validation, counts, barycentrics, claims). ADR 0013 picked 128
// from adult atlas timings. K3 sets its own block size in k3_launchers.cuh.
inline constexpr int threads_per_block = 128;

// Most blocks of one launch: the largest first dimension of a grid of thread blocks (2^31 − 1 on
// every compute capability; CUDA C++ Programming Guide, "Compute Capabilities").
inline constexpr int64_t max_blocks = INT32_MAX;
// Most threads of one launch of the one-thread-per-index kernels.
inline constexpr int64_t max_launch_items = max_blocks * threads_per_block;

// Threads of a warp, and the mask naming all of them in a warp collective (CUDA C++ Programming
// Guide, "Warp Shuffle Functions"). Blocks hold whole warps, so the lane of thread t of a launch
// is t mod warp_size.
inline constexpr int warp_size = 32;
inline constexpr unsigned full_warp = 0xffffffffu;
static_assert(threads_per_block % warp_size == 0);

// Bytes that cudaMemset repeats to fill an output: all bits clear is 0 for integers and reals, all
// bits set is −1 for int32.
inline constexpr int zero_byte = 0x00;
inline constexpr int minus_one_byte = 0xFF;

inline void check(cudaError_t status) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(status));
  }
}

// One thread per index: thread i of the launch calls body(i).
template <class Body>
__global__ void for_each_kernel(int64_t n, Body body) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    body(i);
  }
}

// Throws if for_each cannot cover n items in one launch. At 128 threads per block the error is
// unreachable below about 2.7e11 items (over 1 TB for simplex_id alone, ADR 0013). An op that
// queues other work before its launches calls this first, so a failure leaves its outputs
// untouched (ADR 0017).
inline void check_launch_size(int64_t n) {
  if (n > max_launch_items) {
    throw std::runtime_error("the work does not fit one CUDA launch (more than 2^31 - 1 blocks)");
  }
}

// Queues body(i) for every i in [0, n).
template <class Body>
void for_each(int64_t n, const Body& body, cudaStream_t stream) {
  if (n <= 0) {
    return;
  }
  check_launch_size(n);
  const int64_t blocks = 1 + (n - 1) / threads_per_block;
  for_each_kernel<<<static_cast<unsigned int>(blocks), threads_per_block, 0, stream>>>(n, body);
  check(cudaGetLastError());
}

// As for_each_kernel, but every thread of the last block also calls body(t) with t >= n. The body
// tests its own range, so that all lanes of a warp reach the warp collectives it uses.
template <class Body>
__global__ void for_each_thread_kernel(Body body) {
  body(static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x);
}

// Queues body(t) for every thread t of the whole blocks that cover [0, n).
template <class Body>
void for_each_thread(int64_t n, const Body& body, cudaStream_t stream) {
  if (n <= 0) {
    return;
  }
  check_launch_size(n);
  const int64_t blocks = 1 + (n - 1) / threads_per_block;
  for_each_thread_kernel<<<static_cast<unsigned int>(blocks), threads_per_block, 0, stream>>>(body);
  check(cudaGetLastError());
}

// A temporary device buffer, allocated and freed in stream order from the device's default memory
// pool (ADR 0012). The free is queued too, so it follows every kernel queued before it.
template <class V>
class Temporary {
 public:
  Temporary(int64_t count, cudaStream_t stream) : stream_(stream) {
    check(cudaMallocAsync(&data_, static_cast<std::size_t>(count) * sizeof(V), stream));
  }
  ~Temporary() { cudaFreeAsync(data_, stream_); }
  Temporary(const Temporary&) = delete;
  Temporary& operator=(const Temporary&) = delete;

  V* get() const { return static_cast<V*>(data_); }

 private:
  void* data_ = nullptr;
  cudaStream_t stream_;
};

// Sets every byte of n elements to `byte`.
template <class V>
void fill_bytes(V* data, int64_t n, int byte, cudaStream_t stream) {
  check(cudaMemsetAsync(data, byte, static_cast<std::size_t>(n) * sizeof(V), stream));
}

// Rounds each double sum once to the float output.
struct NarrowSums {
  const double* sums;
  float* out;

  __device__ void operator()(int64_t k) const { out[k] = static_cast<float>(sums[k]); }
};

// Calls scatter(sums) to queue the additions of `size` zeroed double sums. They end up in `out`:
// for double they are `out` itself, for float a temporary that is rounded once.
template <Real T, class Scatter>
void reduce_in_double(T* out, int64_t size, cudaStream_t stream, const Scatter& scatter) {
  if constexpr (std::same_as<T, float>) {
    const Temporary<double> sums(size, stream);
    fill_bytes(sums.get(), size, zero_byte, stream);
    scatter(sums.get());
    for_each(size, NarrowSums{sums.get(), out}, stream);
  } else {
    fill_bytes(out, size, zero_byte, stream);
    scatter(out);
  }
}

// The value at a device address once the work queued on the stream is done: waits for the stream.
template <class V>
V read_back(const V* device, cudaStream_t stream) {
  V host;
  check(cudaMemcpyAsync(&host, device, sizeof(V), cudaMemcpyDeviceToHost, stream));
  check(cudaStreamSynchronize(stream));
  return host;
}

}  // namespace tetvox::cuda::detail
