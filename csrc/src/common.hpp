// Helpers shared by the CPU and CUDA backends, which have one contract (ADR 0007): the argument
// checks with their messages, grid indexing, the grid-clipped box of a simplex and the per-simplex
// body of setup_simplices. Private to the library: not installed.
#pragma once

#include <climits>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "tetvox/detail/traversal.hpp"
#include "tetvox/raster.hpp"
#include "tetvox/types.hpp"

namespace tetvox::detail {

inline constexpr const char* bad_simplex_index_message =
    "a simplex index lies outside [0, num_vertices)";
inline constexpr const char* bad_simplex_id_message =
    "simplex_id holds a value outside [-1, num_simplices), a skipped simplex, or a simplex whose "
    "box does not contain the voxel";

inline void check_connectivity_counts(int64_t num_vertices, int64_t num_simplices) {
  if (num_vertices < 0) {
    throw std::invalid_argument("num_vertices is negative");
  }
  if (!(0 <= num_simplices && num_simplices <= INT32_MAX)) {
    throw std::invalid_argument("num_simplices must lie in [0, 2^31 - 1]");
  }
}

// All counts are nonnegative here. Both element offsets and byte sizes must fit in ptrdiff_t.
template <class V>
void check_size(int64_t rows, int64_t columns) {
  constexpr int64_t max_elements = static_cast<int64_t>(PTRDIFF_MAX / sizeof(V));
  if (columns != 0 && rows > max_elements / columns) {
    throw std::invalid_argument("array size overflow");
  }
}

// The host checks of setup_simplices (ADR 0008, 0009).
template <Real T, std::size_t D>
void check_setup_arguments(const MeshView<T, D>& mesh, int snap_bits) {
  if (snap_bits < 0 || snap_bits > max_snap_bits) {
    throw std::invalid_argument("snap_bits must lie in [0, 24]");
  }
  check_connectivity_counts(mesh.num_vertices, mesh.num_simplices);
}

template <std::size_t D>
void check_shape(const GridShape<D>& shape) {
  for (const int64_t extent : shape) {
    if (extent < 0) {
      throw std::invalid_argument("grid shape has a negative extent");
    }
  }
}

// Whether v indexes a vertex of the mesh.
TETVOX_HD inline bool valid_vertex(int32_t v, int64_t num_vertices) {
  return v >= 0 && v < num_vertices;
}

// Op 1 for simplex t: the snap-range check on the unsnapped positions (ADR 0008), snap,
// setup_simplex, and the record is stored.
template <Real T, std::size_t D>
TETVOX_FORCEINLINE TETVOX_HD void setup_simplex_of(const MeshView<T, D>& mesh, int snap_bits,
                                                   const SimplexSetupView<T, D>& out, int64_t t) {
  constexpr int64_t corners = D + 1;
  double p[D + 1][D];
  bool in_range = true;
  for (std::size_t v = 0; v <= D; ++v) {
    const int64_t vertex = mesh.simplices[t * corners + static_cast<int64_t>(v)];
    for (std::size_t d = 0; d < D; ++d) {
      p[v][d] = static_cast<double>(
          mesh.positions[vertex * static_cast<int64_t>(D) + static_cast<int64_t>(d)]);
      in_range = in_range && in_snap_range(p[v][d], snap_bits);
    }
  }
  if (!in_range) {
    out.status[t] = SimplexStatus::outside_window;
    return;
  }
  int64_t q[D + 1][D];
  for (std::size_t v = 0; v <= D; ++v) {
    for (std::size_t d = 0; d < D; ++d) {
      q[v][d] = snap(p[v][d], snap_bits);
    }
  }
  store_record(out, t, setup_simplex<T, D>(q, snap_bits));
}

// A grid shape for device code, where a std::array cannot be indexed without
// --expt-relaxed-constexpr (docs/knowledge/rasteriser-cpu.md). The helpers below that take a
// `Shape` accept it or a GridShape.
template <std::size_t D>
struct Extents {
  int64_t extent[D];
  TETVOX_HD constexpr int64_t operator[](std::size_t d) const { return extent[d]; }
};

template <std::size_t D>
Extents<D> to_extents(const GridShape<D>& shape) {
  Extents<D> extents{};
  for (std::size_t d = 0; d < D; ++d) {
    extents.extent[d] = shape[d];
  }
  return extents;
}

// The number of rows of the grid: the product of the extents of axes 0 … D−2 (1 in 1D).
template <std::size_t D>
int64_t num_rows(const GridShape<D>& shape) {
  int64_t rows = 1;
  for (std::size_t d = 0; d + 1 < D; ++d) {
    rows *= shape[d];
  }
  return rows;
}

template <std::size_t D>
int64_t num_voxels(const GridShape<D>& shape) {
  return num_rows(shape) * shape[D - 1];
}

// x[0 … D−2] of grid row r, rows numbered in C order.
template <class Shape, std::size_t D>
TETVOX_HD inline void row_indices(const Shape& shape, int64_t r, int64_t (&x)[D]) {
  for (std::size_t d = D - 1; d-- > 0;) {
    x[d] = r % shape[d];
    r /= shape[d];
  }
}

// Provisional check of a caller's simplex_id (ROADMAP open question): −1, or an ok simplex whose
// box holds the voxel, so that plane_values stays inside the int64 budget.
template <Real T, std::size_t D>
TETVOX_HD inline bool valid_simplex_id(const SimplexSetupView<T, D>& s, int32_t t,
                                       const int64_t (&x)[D]) {
  if (t == -1) {
    return true;
  }
  if (t < 0 || t >= s.num_simplices || s.status[t] != SimplexStatus::ok) {
    return false;
  }
  for (std::size_t d = 0; d < D; ++d) {
    const int64_t i = t * static_cast<int64_t>(D) + static_cast<int64_t>(d);
    if (x[d] < s.box_lo[i] || x[d] > s.box_hi[i]) {
      return false;
    }
  }
  return true;
}

}  // namespace tetvox::detail
