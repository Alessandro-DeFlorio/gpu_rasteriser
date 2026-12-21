// solver_check.hpp on the device: one thread per random row. Benchmark code, not library code.
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <exception>

#include "cuda_common.cuh"
#include "solver_check.hpp"

namespace candidates::solver_check {
namespace {

namespace gpu = tetvox::cuda::detail;

template <std::size_t D>
struct CheckRow {
  uint64_t seed;
  unsigned long long* total;  // num_tallies entries, zeroed

  __device__ void operator()(int64_t index) const {
    Counts counts{};
    check_row<D>(seed, index, counts);
    for (int k = 0; k < num_tallies; ++k) {
      if (counts.value[k] != 0) {
        atomicAdd(total + k, static_cast<unsigned long long>(counts.value[k]));
      }
    }
  }
};

template <std::size_t D>
void check_rows(uint64_t seed, int64_t rows, uint64_t* tallies) {
  cudaStream_t const stream = nullptr;
  const gpu::Temporary<unsigned long long> total(num_tallies, stream);
  gpu::fill_bytes(total.get(), num_tallies, gpu::zero_byte, stream);
  gpu::for_each(rows, CheckRow<D>{seed, total.get()}, stream);
  gpu::check(
      cudaMemcpy(tallies, total.get(), num_tallies * sizeof(uint64_t), cudaMemcpyDeviceToHost));
}

}  // namespace
}  // namespace candidates::solver_check

// Fills `tallies` for rows 0 .. rows - 1 in `dim` dimensions. Returns 0, or 1 on a CUDA error.
extern "C" int solver_check(int dim, uint64_t seed, int64_t rows, uint64_t* tallies) {
  using candidates::solver_check::check_rows;
  try {
    dim == 1   ? check_rows<1>(seed, rows, tallies)
    : dim == 2 ? check_rows<2>(seed, rows, tallies)
               : check_rows<3>(seed, rows, tallies);
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "solver check failed: %s\n", error.what());
    return 1;
  }
}

extern "C" int tally_capacity() { return candidates::solver_check::num_tallies; }
