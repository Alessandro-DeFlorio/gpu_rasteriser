// Helpers shared by the CPU and CUDA backends, which have one contract (ADR 0007): the argument
// checks with their messages, grid indexing, the grid-clipped box of a simplex and the per-simplex
// body of setup_simplices. Private to the library: not installed.
#pragma once

#include <climits>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "tetvox/raster.hpp"
#include "tetvox/types.hpp"

namespace tetvox::detail {

inline constexpr const char* bad_simplex_index_message =
    "a simplex index lies outside [0, num_vertices)";
inline constexpr const char* bad_simplex_id_message =
    "simplex_id holds a value outside [-1, num_simplices), a skipped simplex, or a simplex whose "
    "box does not contain the voxel";

// The host checks of setup_simplices (ADR 0008, 0009).
template <Real T, std::size_t D>
void check_setup_arguments(const MeshView<T, D>& mesh, int snap_bits) {
  if (snap_bits < 0 || snap_bits > max_snap_bits) {
    throw std::invalid_argument("snap_bits must lie in [0, 24]");
  }
  if (mesh.num_vertices < 0) {
    throw std::invalid_argument("num_vertices is negative");
  }
  if (!(0 <= mesh.num_simplices && mesh.num_simplices <= INT32_MAX)) {
    throw std::invalid_argument("num_simplices must lie in [0, 2^31 - 1]");
  }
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

// The C-order element index of voxel x.
template <class Shape, std::size_t D>
TETVOX_HD inline int64_t voxel_index(const Shape& shape, const int64_t (&x)[D]) {
  int64_t index = x[0];
  for (std::size_t d = 1; d < D; ++d) {
    index = index * shape[d] + x[d];
  }
  return index;
}

// x[0 … D−2] of grid row r, rows numbered in C order.
template <class Shape, std::size_t D>
TETVOX_HD inline void row_indices(const Shape& shape, int64_t r, int64_t (&x)[D]) {
  for (std::size_t d = D - 1; d-- > 0;) {
    x[d] = r % shape[d];
    r /= shape[d];
  }
}

// The simplex's box clipped to the grid, inclusive bounds (empty on an axis when lo > hi).
template <std::size_t D>
struct Box {
  int64_t lo[D];
  int64_t hi[D];
};

template <Real T, std::size_t D, class Shape>
TETVOX_HD inline Box<D> clipped_box(const SimplexRecord<T, D>& rec, const Shape& shape) {
  Box<D> box{};
  for (std::size_t d = 0; d < D; ++d) {
    box.lo[d] = max64(rec.box_lo[d], 0);
    box.hi[d] = min64(rec.box_hi[d], shape[d] - 1);
  }
  return box;
}

// Calls body(i_0, …, i_{Axes−1}) for every index tuple of the box on axes 0 … Axes−1, in C order.
// Each level owns its loop variable and passes the indices on as values, which keeps them in
// registers (R3 §4.3).
template <std::size_t Axes, std::size_t D, class Body, class... Is>
TETVOX_HD inline void for_each_in_box(const Box<D>& box, const Body& body, Is... is) {
  constexpr std::size_t axis = sizeof...(Is);
  if constexpr (axis == Axes) {
    body(is...);
  } else {
    for (int64_t i = box.lo[axis]; i <= box.hi[axis]; ++i) {
      for_each_in_box<Axes>(box, body, is..., i);
    }
  }
}

// The row solver under test for ADR 0010 D2: row_span, or with RejectFirst its candidate with the
// division-free reject of empty rows. Both own the same voxels.
template <bool RejectFirst, Real T, std::size_t D>
TETVOX_FORCEINLINE TETVOX_HD RowSpan solve_row(const SimplexRecord<T, D>& rec,
                                               const int64_t (&x)[D], int64_t extent) {
  if constexpr (RejectFirst) {
    return row_span_reject_first(rec, x, extent);
  } else {
    return row_span(rec, x, extent);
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
