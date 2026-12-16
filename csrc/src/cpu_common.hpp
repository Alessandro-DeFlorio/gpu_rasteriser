// CPU pre-pass shared by setup and consumers of caller-supplied connectivity.
#pragma once

#include "common.hpp"

namespace tetvox::detail {

// Simplices per OpenMP work item. Box sizes vary widely, so simplices are handed out dynamically.
inline constexpr int simplex_chunk = 64;

// All counts are nonnegative here. Both element offsets and byte sizes must fit in ptrdiff_t.
template <class V>
void check_size(int64_t rows, int64_t columns) {
  constexpr int64_t max_elements = static_cast<int64_t>(PTRDIFF_MAX / sizeof(V));
  if (columns != 0 && rows > max_elements / columns) {
    throw std::invalid_argument("array size overflow");
  }
}

// The counts have already been checked. In particular S <= INT32_MAX.
template <std::size_t D>
void check_vertex_indices(const ConnectivityView<D>& connectivity) {
  constexpr int64_t corners = D + 1;
  int64_t bad_indices = 0;
#pragma omp parallel for schedule(static) reduction(+ : bad_indices)
  for (int64_t i = 0; i < connectivity.num_simplices * corners; ++i) {
    bad_indices += valid_vertex(connectivity.simplices[i], connectivity.num_vertices) ? 0 : 1;
  }
  if (bad_indices != 0) {
    throw std::invalid_argument(bad_simplex_index_message);
  }
}

}  // namespace tetvox::detail
