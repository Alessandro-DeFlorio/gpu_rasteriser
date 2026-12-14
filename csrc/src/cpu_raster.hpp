// The CPU loops of locate and rasterize, written over the row solver so that the candidate of
// ADR 0010 D2 can be timed beside row_span in one binary (benchmarks/cpu_row_solvers.cpp). cpu.cpp
// builds the public ops from them with row_span. Private to the library: not installed.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

#include "common.hpp"
#include "tetvox/raster.hpp"

namespace tetvox::cpu::detail {

// The helpers of common.hpp and raster.hpp (tetvox::detail) are found through this namespace, so
// `detail::` names both sets inside tetvox::cpu.
using namespace tetvox::detail;

// Simplices per OpenMP work item. Box sizes vary widely, so simplices are handed out dynamically.
inline constexpr int simplex_chunk = 64;

template <class V>
void fill(V* data, int64_t n, V value) {
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; ++i) {
    data[i] = value;
  }
}

// Concurrent writers only meet where the mesh is not a tiling; the result is then unspecified, but
// relaxed atomics keep it free of data races (ADR 0008).
template <class V>
inline void store_relaxed(V& target, V value) {
  std::atomic_ref<V>(target).store(value, std::memory_order_relaxed);
}

// Calls visit(x, index) for every voxel centre x the (ok) simplex owns, one box row at a time.
template <bool RejectFirst, Real T, std::size_t D, class Visit>
inline void for_each_owned(const SimplexRecord<T, D>& rec, const GridShape<D>& shape,
                           const Visit& visit) {
  const Box<D> box = clipped_box(rec, shape);
  for_each_in_box<D - 1>(box, [&](auto... lead) {
    const int64_t row[D] = {lead..., 0};
    const RowSpan span = solve_row<RejectFirst>(rec, row, shape[D - 1]);
    const int64_t row_start = voxel_index(shape, row);
    for (int64_t i = span.first; i <= span.last; ++i) {
      const int64_t x[D] = {lead..., i};
      visit(x, row_start + i);
    }
  });
}

template <Real T, std::size_t D>
inline void store_barycentrics(const SimplexRecord<T, D>& rec, const int64_t (&x)[D], T* bary) {
  const Barycentrics<T, D> b = barycentric(rec, plane_values(rec, x));
  for (std::size_t j = 1; j <= D; ++j) {
    store_relaxed(bary[j - 1], b.pi[j]);
  }
}

template <bool RejectFirst, Real T, std::size_t D>
void locate(const SimplexSetupView<T, D>& s, const GridShape<D>& shape, int32_t* simplex_id) {
  check_shape(shape);
  fill(simplex_id, num_voxels(shape), int32_t{-1});
#pragma omp parallel for schedule(dynamic, simplex_chunk)
  for (int64_t t = 0; t < s.num_simplices; ++t) {
    const SimplexRecord<T, D> rec = load_record(s, t);
    if (rec.status != SimplexStatus::ok) {
      continue;
    }
    for_each_owned<RejectFirst>(rec, shape, [&](const int64_t (&)[D], int64_t index) {
      store_relaxed(simplex_id[index], static_cast<int32_t>(t));
    });
  }
}

template <bool RejectFirst, Real T, std::size_t D>
void rasterize(const SimplexSetupView<T, D>& s, const GridShape<D>& shape, int32_t* simplex_id,
               T* bary) {
  check_shape(shape);
  fill(simplex_id, num_voxels(shape), int32_t{-1});
  fill(bary, num_voxels(shape) * static_cast<int64_t>(D), T{0});
#pragma omp parallel for schedule(dynamic, simplex_chunk)
  for (int64_t t = 0; t < s.num_simplices; ++t) {
    const SimplexRecord<T, D> rec = load_record(s, t);
    if (rec.status != SimplexStatus::ok) {
      continue;
    }
    for_each_owned<RejectFirst>(rec, shape, [&](const int64_t (&x)[D], int64_t index) {
      store_relaxed(simplex_id[index], static_cast<int32_t>(t));
      store_barycentrics(rec, x, bary + index * static_cast<int64_t>(D));
    });
  }
}

}  // namespace tetvox::cpu::detail
