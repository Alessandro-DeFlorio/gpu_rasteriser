// solver_check.hpp on the host. build.sh compiles it with the undefined-behaviour sanitizer, so
// that an overflow in either solver aborts the check. Benchmark code, not library code.
#include <cstdint>

#include "solver_check.hpp"

namespace {

using candidates::solver_check::Counts;
using candidates::solver_check::num_tallies;

template <std::size_t D>
void check_rows(uint64_t seed, int64_t rows, uint64_t* tallies) {
  for (int k = 0; k < num_tallies; ++k) {
    tallies[k] = 0;
  }
#pragma omp parallel for schedule(static) reduction(+ : tallies[ : num_tallies])
  for (int64_t index = 0; index < rows; ++index) {
    Counts counts{};
    candidates::solver_check::check_row<D>(seed, index, counts);
    for (int k = 0; k < num_tallies; ++k) {
      tallies[k] += counts.value[k];
    }
  }
}

}  // namespace

// As in solver_check.cu.
extern "C" int solver_check(int dim, uint64_t seed, int64_t rows, uint64_t* tallies) {
  dim == 1   ? check_rows<1>(seed, rows, tallies)
  : dim == 2 ? check_rows<2>(seed, rows, tallies)
             : check_rows<3>(seed, rows, tallies);
  return 0;
}

extern "C" int tally_capacity() { return num_tallies; }
