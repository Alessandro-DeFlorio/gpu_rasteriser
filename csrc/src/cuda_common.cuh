// Launch helpers of the CUDA backend: error check, one-thread-per-index launches, stream-ordered
// temporaries, fills and read-backs. Shared by cuda.cu, the K3 launchers (k3_launchers.cuh) and the
// launcher benchmark (benchmarks/k3_launchers.cu). Private to the library: not installed.
#pragma once

#include <cuda_runtime.h>

#include <climits>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "common.hpp"

namespace tetvox::cuda::detail {

// The helpers of common.hpp and raster.hpp (tetvox::detail) are found through this namespace, so
// `detail::` names both sets inside tetvox::cuda.
using namespace tetvox::detail;

// Threads per block of the kernels with one thread per index (setup, validation, counts,
// barycentrics, claims). A common starting value, kept by the owner (2026-12-14); the launcher
// benchmark times the K3 row kernels with others (ADR 0010 D4). It does not affect any result.
inline constexpr int threads_per_block = 256;

// Most blocks of one launch: the largest first dimension of a grid of thread blocks (2^31 − 1 on
// every compute capability; CUDA C++ Programming Guide, "Compute Capabilities").
inline constexpr int64_t max_blocks = INT32_MAX;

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

// Queues body(i) for every i in [0, n), in blocks of Threads threads. Launches nothing when the
// range is empty (n <= 0, as a CPU loop over it). Work that needs more than one launch throws: left
// as it is by the owner (2026-12-14) until the K3 launcher is chosen, since only launcher (a)'s row
// count can get there.
template <int Threads, class Body>
void for_each(int64_t n, const Body& body, cudaStream_t stream) {
  if (n <= 0) {
    return;
  }
  const int64_t blocks = (n + Threads - 1) / Threads;
  if (blocks > max_blocks) {
    throw std::runtime_error("the work does not fit one CUDA launch (more than 2^31 - 1 blocks)");
  }
  for_each_kernel<<<static_cast<unsigned int>(blocks), Threads, 0, stream>>>(n, body);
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

// The value at a device address once the work queued on the stream is done: waits for the stream.
template <class V>
V read_back(const V* device, cudaStream_t stream) {
  V host;
  check(cudaMemcpyAsync(&host, device, sizeof(V), cudaMemcpyDeviceToHost, stream));
  check(cudaStreamSynchronize(stream));
  return host;
}

}  // namespace tetvox::cuda::detail
