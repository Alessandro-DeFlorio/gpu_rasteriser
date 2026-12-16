// Internal traversal shared by the raster backends and custom CPU costs. The CPU loop
// follows meshing_cxx by Koen Van Leemput and Alessandro De Florio (ADR 0007).
#pragma once

#include "tetvox/raster.hpp"

namespace tetvox::detail {

// The C-order element index of voxel x.
template <class Shape, std::size_t D>
TETVOX_HD inline int64_t voxel_index(const Shape& shape, const int64_t (&x)[D]) {
  int64_t index = x[0];
  for (std::size_t d = 1; d < D; ++d) {
    index = index * shape[d] + x[d];
  }
  return index;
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

}  // namespace tetvox::detail
