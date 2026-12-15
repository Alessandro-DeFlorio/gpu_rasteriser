// CPU backend of the rasterisation ops (ADR 0007, 0009, 0010).
//
// The loop structure follows meshing_cxx, the earlier CPU rasteriser by Koen Van Leemput and
// Alessandro De Florio, used here under MIT with their permission
// (docs/knowledge/meshing-cxx-reference.md): OpenMP over simplices, each scanning its grid-clipped
// bounding box. Departures from it:
//   - snapping rounds to nearest with ties to even at scale 2^k (it truncates toward zero at 10^4);
//   - the tie-break puts axis 0 first (it scans axis 2 first);
//   - the per-voxel test is int64 with the tie-break folded into c_j, after an __int128 setup and a
//     per-simplex window check (it can overflow int64 silently);
//   - π comes from the snapped integers (it recomputes π in double from the unsnapped vertices);
//   - each box row, along the last axis, is solved in closed form by row_span;
//   - inverted, degenerate and out-of-window simplices are classified and reported (it skips D < 0
//     silently and rasterises D = 0);
//   - every op is written once for any dimension D (it is 3D only).
#include "tetvox/cpu.hpp"

#include <atomic>
#include <stdexcept>

#include "common.hpp"
#include "tetvox/raster.hpp"

namespace tetvox::cpu {
namespace {

// Simplices per OpenMP work item. Box sizes vary widely, so simplices are handed out dynamically.
constexpr int simplex_chunk = 64;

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
template <Real T, std::size_t D, class Visit>
inline void for_each_owned(const SimplexRecord<T, D>& rec, const GridShape<D>& shape,
                           const Visit& visit) {
  const detail::Box<D> box = detail::clipped_box(rec, shape);
  detail::for_each_in_box<D - 1>(box, [&](auto... lead) {
    const int64_t row[D] = {lead..., 0};
    const RowSpan span = row_span(rec, row, shape[D - 1]);
    const int64_t row_start = detail::voxel_index(shape, row);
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

}  // namespace

template <Real T, std::size_t D>
void setup_simplices(const MeshView<T, D>& mesh, int snap_bits, const SimplexSetupView<T, D>& out) {
  detail::check_setup_arguments(mesh, snap_bits);
  constexpr int64_t corners = D + 1;
  int64_t bad_indices = 0;
#pragma omp parallel for schedule(static) reduction(+ : bad_indices)
  for (int64_t i = 0; i < mesh.num_simplices * corners; ++i) {
    bad_indices += detail::valid_vertex(mesh.simplices[i], mesh.num_vertices) ? 0 : 1;
  }
  if (bad_indices != 0) {
    throw std::invalid_argument(detail::bad_simplex_index_message);
  }

#pragma omp parallel for schedule(static)
  for (int64_t t = 0; t < mesh.num_simplices; ++t) {
    detail::setup_simplex_of(mesh, snap_bits, out, t);
  }
}

SkippedSimplices count_skipped(const SimplexStatus* status, int64_t num_simplices) {
  int64_t inverted = 0;
  int64_t outside_window = 0;
#pragma omp parallel for schedule(static) reduction(+ : inverted, outside_window)
  for (int64_t t = 0; t < num_simplices; ++t) {
    inverted += status[t] == SimplexStatus::inverted ? 1 : 0;
    outside_window += status[t] == SimplexStatus::outside_window ? 1 : 0;
  }
  return SkippedSimplices{inverted, outside_window};
}

template <Real T, std::size_t D>
void locate(const SimplexSetupView<T, D>& s, GridShape<D> shape, int32_t* simplex_id) {
  detail::check_shape(shape);
  fill(simplex_id, detail::num_voxels(shape), int32_t{-1});
#pragma omp parallel for schedule(dynamic, simplex_chunk)
  for (int64_t t = 0; t < s.num_simplices; ++t) {
    const SimplexRecord<T, D> rec = detail::load_record(s, t);
    if (rec.status != SimplexStatus::ok) {
      continue;
    }
    for_each_owned(rec, shape, [&](const int64_t (&)[D], int64_t index) {
      store_relaxed(simplex_id[index], static_cast<int32_t>(t));
    });
  }
}

template <Real T, std::size_t D>
void barycentrics(const SimplexSetupView<T, D>& s, GridShape<D> shape, const int32_t* simplex_id,
                  T* bary) {
  detail::check_shape(shape);
  const int64_t rows = detail::num_rows(shape);
  const int64_t width = shape[D - 1];
  int64_t bad_ids = 0;
#pragma omp parallel for schedule(static) reduction(+ : bad_ids)
  for (int64_t r = 0; r < rows; ++r) {
    int64_t x[D];
    detail::row_indices(shape, r, x);
    for (int64_t i = 0; i < width; ++i) {
      x[D - 1] = i;
      bad_ids += detail::valid_simplex_id(s, simplex_id[r * width + i], x) ? 0 : 1;
    }
  }
  if (bad_ids != 0) {
    throw std::invalid_argument(detail::bad_simplex_id_message);
  }

#pragma omp parallel for schedule(static)
  for (int64_t r = 0; r < rows; ++r) {
    int64_t x[D];
    detail::row_indices(shape, r, x);
    for (int64_t i = 0; i < width; ++i) {
      const int64_t index = r * width + i;
      const int32_t t = simplex_id[index];
      if (t < 0) {
        for (std::size_t j = 0; j < D; ++j) {
          bary[index * static_cast<int64_t>(D) + static_cast<int64_t>(j)] = T{0};
        }
        continue;
      }
      x[D - 1] = i;
      store_barycentrics(detail::load_record(s, t), x, bary + index * static_cast<int64_t>(D));
    }
  }
}

template <Real T, std::size_t D>
void rasterize(const SimplexSetupView<T, D>& s, GridShape<D> shape, int32_t* simplex_id, T* bary) {
  detail::check_shape(shape);
  fill(simplex_id, detail::num_voxels(shape), int32_t{-1});
  fill(bary, detail::num_voxels(shape) * static_cast<int64_t>(D), T{0});
#pragma omp parallel for schedule(dynamic, simplex_chunk)
  for (int64_t t = 0; t < s.num_simplices; ++t) {
    const SimplexRecord<T, D> rec = detail::load_record(s, t);
    if (rec.status != SimplexStatus::ok) {
      continue;
    }
    for_each_owned(rec, shape, [&](const int64_t (&x)[D], int64_t index) {
      store_relaxed(simplex_id[index], static_cast<int32_t>(t));
      store_barycentrics(rec, x, bary + index * static_cast<int64_t>(D));
    });
  }
}

template <Real T, std::size_t D>
void count_claims(const SimplexSetupView<T, D>& s, GridShape<D> shape, int32_t* claims) {
  detail::check_shape(shape);
  fill(claims, detail::num_voxels(shape), int32_t{0});
#pragma omp parallel for schedule(dynamic, simplex_chunk)
  for (int64_t t = 0; t < s.num_simplices; ++t) {
    const SimplexRecord<T, D> rec = detail::load_record(s, t);
    if (rec.status != SimplexStatus::ok) {
      continue;
    }
    detail::for_each_in_box<D>(detail::clipped_box(rec, shape), [&](auto... all) {
      const int64_t x[D] = {all...};
      if (owns(plane_values(rec, x))) {
        std::atomic_ref<int32_t>(claims[detail::voxel_index(shape, x)])
            .fetch_add(1, std::memory_order_relaxed);
      }
    });
  }
}

#define TETVOX_INSTANTIATE_CPU(T, D)                                                              \
  template void setup_simplices<T, D>(const MeshView<T, D>&, int, const SimplexSetupView<T, D>&); \
  template void locate<T, D>(const SimplexSetupView<T, D>&, GridShape<D>, int32_t*);              \
  template void barycentrics<T, D>(const SimplexSetupView<T, D>&, GridShape<D>, const int32_t*,   \
                                   T*);                                                           \
  template void rasterize<T, D>(const SimplexSetupView<T, D>&, GridShape<D>, int32_t*, T*);       \
  template void count_claims<T, D>(const SimplexSetupView<T, D>&, GridShape<D>, int32_t*);
TETVOX_INSTANTIATE_CPU(float, 1)
TETVOX_INSTANTIATE_CPU(float, 2)
TETVOX_INSTANTIATE_CPU(float, 3)
TETVOX_INSTANTIATE_CPU(double, 1)
TETVOX_INSTANTIATE_CPU(double, 2)
TETVOX_INSTANTIATE_CPU(double, 3)
#undef TETVOX_INSTANTIATE_CPU

}  // namespace tetvox::cpu
