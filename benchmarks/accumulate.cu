// The kernels of CUDA accumulate_samseg (ADR 0018). Results are in
// docs/knowledge/samseg-data-term-benchmark.md. benchmarks/samseg_data_term times the operation.
//   accumulate check [rows]   fast_row_span against row_span on random rows, host and device
//   accumulate resources      registers and memory of every kernel on this device
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

#include "accumulate_kernels.cuh"
#include "cuda_common.cuh"
#include "measure.cuh"
#include "row_solver_check.hpp"
#include "tetvox/types.hpp"

namespace {

namespace gpu = tetvox::cuda::detail;
namespace rows = bench::row_solver;
using bench::DeviceArray;
using bench::dtype_name;
using tetvox::ChannelLayout;
using tetvox::Real;

// ---- Check mode ----

// Random rows per dimension: a few seconds on one CPU core. Any seed does.
constexpr int64_t default_rows = int64_t{1} << 21;
constexpr uint64_t row_seed = 0;

constexpr const char* tally_names[] = {
    "mismatches", "scalar mismatches", "span checksum",       "nonempty",      "fallback",
    "long boxes", "wide operands",     "saturated quotients", "ends near 2^19"};
static_assert(std::size(tally_names) == rows::num_tallies);

using Tallies = std::vector<unsigned long long>;

template <std::size_t D>
struct CheckRow {
  unsigned long long* total;

  __device__ void operator()(int64_t index) const {
    rows::Counts counts{};
    rows::check_row<D>(row_seed, index, counts);
    for (int k = 0; k < rows::num_tallies; ++k) {
      if (counts.value[k] != 0) {
        atomicAdd(total + k, static_cast<unsigned long long>(counts.value[k]));
      }
    }
  }
};

template <std::size_t D>
Tallies check_on_device(int64_t count) {
  const DeviceArray<unsigned long long> total(Tallies(rows::num_tallies));
  gpu::for_each(count, CheckRow<D>{total.get()}, nullptr);
  return total.download();
}

template <std::size_t D>
Tallies check_on_host(int64_t count) {
  rows::Counts counts{};
  for (int64_t index = 0; index < count; ++index) {
    rows::check_row<D>(row_seed, index, counts);
  }
  return {counts.value, counts.value + rows::num_tallies};
}

// Whether both solvers agree on every row, on the host and on the device, and the rows reached
// every branch.
template <std::size_t D>
bool check_rows(int64_t count) {
  const Tallies device = check_on_device<D>(count);
  const Tallies host = check_on_host<D>(count);
  std::printf("%zuD, %lld rows:", D, static_cast<long long>(count));
  for (int k = 0; k < rows::num_tallies; ++k) {
    std::printf(" %s %llu,", tally_names[k], device[k]);
  }
  const bool agree = device[rows::mismatches] == 0 && device[rows::scalar_mismatches] == 0;
  const bool reached =
      std::all_of(device.begin() + rows::span_checksum, device.end(), [](auto n) { return n > 0; });
  std::printf(" host %s\n", device == host ? "agrees" : "DIFFERS");
  if (!agree || !reached) {
    std::printf("%zuD FAILED: %s\n", D, agree ? "a branch was not reached" : "the solvers differ");
  }
  return agree && reached && device == host;
}

// ---- Resources mode ----

template <class Span, Real T, std::size_t D, ChannelLayout Layout>
void print_kernel(const char* span) {
  const auto kernel = gpu::samseg_kernel<Span, T, D, Layout>;
  cudaFuncAttributes attributes{};
  gpu::check(cudaFuncGetAttributes(&attributes, kernel));
  int blocks = 0;
  gpu::check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, gpu::batch_threads, 0));
  std::printf("%-8s %zu  %-5s %-6s %9d %11zu %12zu %6d\n", dtype_name<T>(), D,
              Layout == ChannelLayout::last ? "last" : "first", span, attributes.numRegs,
              attributes.localSizeBytes, attributes.sharedSizeBytes, blocks);
}

template <Real T, std::size_t D>
void print_kernels() {
  print_kernel<uint16_t, T, D, ChannelLayout::last>("16-bit");
  print_kernel<uint16_t, T, D, ChannelLayout::first>("16-bit");
  print_kernel<int64_t, T, D, ChannelLayout::last>("64-bit");
  print_kernel<int64_t, T, D, ChannelLayout::first>("64-bit");
}

void print_resources() {
  int device = 0;
  gpu::check(cudaGetDevice(&device));
  cudaDeviceProp properties{};
  gpu::check(cudaGetDeviceProperties(&properties, device));
  std::printf("%s, compute capability %d.%d, %d threads per block, %zu shared bytes allowed\n",
              properties.name, properties.major, properties.minor, gpu::batch_threads,
              gpu::max_shared_bytes);
  std::printf("dtype    D  order spans  registers local bytes shared bytes blocks\n");
  print_kernels<float, 1>();
  print_kernels<float, 2>();
  print_kernels<float, 3>();
  print_kernels<double, 1>();
  print_kernels<double, 2>();
  print_kernels<double, 3>();
}

}  // namespace

int main(int argc, char** argv) {
  const std::vector<std::string> arguments(argv + 1, argv + argc);
  const bool check = !arguments.empty() && arguments.size() <= 2 && arguments[0] == "check";
  const bool resources = arguments.size() == 1 && arguments[0] == "resources";
  if (!check && !resources) {
    std::fprintf(stderr, "usage: accumulate check [rows] | resources\n");
    return 2;
  }
  try {
    if (resources) {
      print_resources();
      return 0;
    }
    const int64_t count = arguments.size() == 2 ? std::stoll(arguments[1]) : default_rows;
    const bool passed[] = {check_rows<1>(count), check_rows<2>(count), check_rows<3>(count)};
    return passed[0] && passed[1] && passed[2] ? 0 : 1;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "accumulate: %s\n", error.what());
    return 1;
  }
}
