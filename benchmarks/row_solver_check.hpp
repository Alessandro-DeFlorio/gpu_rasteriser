// Random rows for comparing fast_row_span with row_span bit for bit (ADR 0018, decision 11). A row
// follows from its index alone, so host and device check the same rows. Run by `accumulate check`
// (accumulate.cu). Not installed.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "fast_row_span.hpp"
#include "tetvox/raster.hpp"

namespace bench::row_solver {

using tetvox::detail::fast_extent_limit;
using tetvox::detail::fast_operand_bits;
using tetvox::detail::fast_operand_limit;
using tetvox::detail::fast_quotient_bits;
using tetvox::detail::fast_quotient_limit;
using tetvox::detail::is_fast_operand;
using tetvox::detail::nearest_float;

// What one call counts. Everything after `mismatches` shows what the rows reached.
enum Tally : int {
  mismatches,         // spans that differ from row_span's (two empty spans are equal)
  scalar_mismatches,  // operand tests, conversions and quotients that are wrong
  span_checksum,      // sum of a hash of row_span's spans: equal on host and device
  nonempty_rows,
  fallback_rows,       // rows the fast solver hands to row_span
  long_box_rows,       // ... because of the box
  wide_operand_rows,   // ... because of a plane value or a normal
  saturated_rows,      // fast rows with a quotient of 2^fast_quotient_bits or more
  bounding_edge_rows,  // fast rows with an end set by a quotient within 4 edge of that limit
  num_tallies
};

// Distance from a limit at which the directed values are drawn.
inline constexpr int64_t edge = 3;

// Magnitudes of the undirected values. With them nothing in row_span overflows, and normals,
// plane values and boxes all pass the limits of the fast path.
inline constexpr int normal_bits = 46;
inline constexpr int plane_bits = 50;
inline constexpr int box_bits = 21;
inline constexpr int lead_bits = 8;  // box length along the leading axes

// SplitMix64 (Steele, Lea and Flood, "Fast splittable pseudorandom number generators", 2014).
struct Random {
  uint64_t state;

  TETVOX_HD uint64_t next() {
    state += 0x9e3779b97f4a7c15u;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9u;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebu;
    return z ^ (z >> 31);
  }
  // Uniform in [0, n).
  TETVOX_HD int64_t below(int64_t n) {
    return static_cast<int64_t>(next() % static_cast<uint64_t>(n));
  }
  // The value with a random sign. A function call, so that the draws of its argument come first
  // on every compiler: the operands of a product may be evaluated in either order.
  TETVOX_HD int64_t with_sign(int64_t value) { return (next() & 1) != 0 ? value : -value; }
  // Uniform bit length up to `bits`, then uniform: small and large values are equally common.
  TETVOX_HD int64_t magnitude(int bits) { return below(int64_t{1} << below(bits + 1)); }
  // limit - edge .. limit + edge.
  TETVOX_HD int64_t near(int64_t limit) { return limit + below(2 * edge + 1) - edge; }
};

struct Counts {
  uint64_t value[num_tallies];
};

inline constexpr int64_t int64_limit = INT64_MAX;
inline constexpr auto operand_limit = static_cast<int64_t>(fast_operand_limit);

// A face's slope a along the row and its plane value b at the row's first box voxel.
struct Face {
  int64_t a;
  int64_t b;
};

// One face, of one of five kinds. Most pass near voxel `through` of the row, counted from the
// start of the box, so that the faces of a row often own voxels together.
TETVOX_HD inline Face random_face(Random& random, int64_t through) {
  const int64_t kind = random.below(16);
  if (kind == 0) {  // next to the largest operand of the fast path
    const bool slope = (random.next() & 1) != 0;
    const int64_t wide = random.with_sign(random.near(operand_limit));
    const int64_t other = random.with_sign(random.magnitude(normal_bits));
    return slope ? Face{wide, other} : Face{other, wide};
  }
  if (kind == 1) {  // next to the int64 limits; |a| >= 2, so that the row's bounds stay in range
    const int64_t wide = random.with_sign(int64_limit - random.below(edge + 1));
    const int64_t slope = random.with_sign(2 + random.magnitude(normal_bits));
    const int64_t choice = random.below(3);
    return choice == 0 ? Face{slope, wide} : choice == 1 ? Face{wide, slope} : Face{wide, wide};
  }
  if (kind <= 4) {  // a quotient next to the saturation limit, with any remainder
    const int64_t m = 1 + random.magnitude(fast_operand_bits - fast_quotient_bits - 1);
    const int64_t quotient = random.with_sign(random.near(fast_quotient_limit));
    const int64_t remainder =
        (random.next() & 1) != 0 ? random.below(m) : random.below(2) * (m - 1);
    return {random.with_sign(m), quotient * m + remainder};
  }
  if (kind == 5) {  // parallel to the row
    return {0, random.with_sign(random.magnitude(plane_bits))};
  }
  // The slope leaves room for a * through below 2^plane_bits. The plane value at that voxel is
  // next to zero, where one unit decides, or anywhere on the owned side.
  int room = plane_bits;
  for (int64_t rest = through; rest > 0; rest >>= 1) {
    --room;
  }
  const int64_t a = random.with_sign(random.magnitude(room < normal_bits ? room : normal_bits));
  const int64_t value =
      kind % 2 == 0 ? random.below(2 * edge + 1) - edge : random.magnitude(plane_bits);
  return {a, value - a * through};
}

// The record and the row of one check. Only the fields row_span reads are filled.
template <std::size_t D>
struct Row {
  tetvox::SimplexRecord<float, D> rec;
  int64_t x[D];
  int64_t extent;
};

template <std::size_t D>
TETVOX_HD Row<D> random_row(Random& random) {
  constexpr std::size_t axis = D - 1;
  Row<D> row{};
  for (std::size_t d = 0; d < axis; ++d) {
    row.rec.box_lo[d] = random.with_sign(random.magnitude(box_bits));
    const int64_t length = random.magnitude(lead_bits);
    row.rec.box_hi[d] = row.rec.box_lo[d] + length;
    row.x[d] = row.rec.box_lo[d] + random.below(length + 1);
  }
  // A quarter of the boxes end next to the longest one of the fast path.
  const int64_t length =
      random.below(4) == 0 ? random.near(fast_extent_limit) : random.magnitude(box_bits);
  row.rec.box_lo[axis] = random.with_sign(random.magnitude(box_bits));
  row.rec.box_hi[axis] = row.rec.box_lo[axis] + length;
  // Half the grids reach beyond the box, the others end anywhere.
  const int64_t beyond = row.rec.box_hi[axis] + 1 + random.below(edge);
  row.extent = random.below(2) == 0 && beyond > 0 ? beyond : 1 + random.magnitude(box_bits);
  const int64_t through = random.below(length + 1);
  for (std::size_t j = 0; j <= D; ++j) {
    const Face face = random_face(random, through);
    row.rec.normal[j][axis] = face.a;
    row.rec.offset[j] = face.b;
    // The leading axes contribute to the plane value of every face whose offset has room.
    if (face.b > -(int64_t{1} << (plane_bits + 1)) && face.b < (int64_t{1} << (plane_bits + 1))) {
      for (std::size_t d = 0; d < axis; ++d) {
        row.rec.normal[j][d] = random.with_sign(random.magnitude(normal_bits));
        row.rec.offset[j] -= row.rec.normal[j][d] * (row.x[d] - row.rec.box_lo[d]);
      }
    }
  }
  return row;
}

TETVOX_HD inline bool same_bits(float a, float b) {
  uint32_t bits_a = 0;
  uint32_t bits_b = 0;
  std::memcpy(&bits_a, &a, sizeof(a));
  std::memcpy(&bits_b, &b, sizeof(b));
  return bits_a == bits_b;
}

// The operand test against its definition, and the conversion where the test allows it.
TETVOX_HD inline bool operand_is_right(int64_t v) {
  const bool fast = is_fast_operand(v);
  return fast == (v > -operand_limit && v < operand_limit) &&
         (!fast || same_bits(nearest_float(v), static_cast<float>(v)));
}

// The quotient of a face the fast path accepts: exact below the limit, and beyond it on the
// right side of every box the fast path accepts.
TETVOX_HD inline bool quotient_is_right(int64_t b, int64_t m) {
  const int64_t exact = tetvox::detail::floor_div(b, m);
  const int64_t q = tetvox::detail::saturated_floor_div(b, m, 1.0f / nearest_float(m));
  return q == exact || (q == fast_quotient_limit && exact >= fast_extent_limit) ||
         (q == -fast_quotient_limit && exact <= -fast_extent_limit);
}

// Checks one row, its operands and quotients, and one power of two next to its neighbours.
template <std::size_t D>
TETVOX_HD void check_row(uint64_t seed, int64_t index, Counts& counts) {
  constexpr std::size_t axis = D - 1;
  Random random{seed + static_cast<uint64_t>(index) * 0xd1342543de82ef95u};
  const Row<D> row = random_row<D>(random);
  const tetvox::SimplexRecord<float, D>& rec = row.rec;

  const tetvox::RowSpan exact = tetvox::row_span(rec, row.x, row.extent);
  const tetvox::RowSpan fast = tetvox::detail::fast_row_span(rec, row.x, row.extent);
  const bool empty = exact.first > exact.last;
  const bool same =
      empty ? fast.first > fast.last : exact.first == fast.first && exact.last == fast.last;
  counts.value[mismatches] += same ? 0 : 1;
  if (!empty) {
    Random hash{static_cast<uint64_t>(exact.first) * 0x9e3779b97f4a7c15u +
                static_cast<uint64_t>(exact.last)};
    counts.value[span_checksum] += hash.next();
    ++counts.value[nonempty_rows];
  }

  const bool long_box = rec.box_hi[axis] - rec.box_lo[axis] >= fast_extent_limit;
  bool wide = false;
  bool saturated = false;
  bool at_edge = false;
  bool scalars = operand_is_right(random.with_sign(random.near(int64_t{1} << random.below(63)))) &&
                 operand_is_right(INT64_MIN + random.below(edge)) &&
                 operand_is_right(INT64_MAX - random.below(edge));
  for (std::size_t j = 0; j <= D; ++j) {
    const int64_t a = rec.normal[j][axis];
    int64_t b = rec.offset[j];
    for (std::size_t d = 0; d < axis; ++d) {
      b += rec.normal[j][d] * (row.x[d] - rec.box_lo[d]);
    }
    scalars = scalars && operand_is_right(a) && operand_is_right(b);
    if (!is_fast_operand(a) || !is_fast_operand(b)) {
      wide = true;
    } else if (a != 0) {
      const int64_t m = a < 0 ? -a : a;
      scalars = scalars && quotient_is_right(b, m);
      const int64_t q = tetvox::detail::floor_div(b, m);
      saturated = saturated || q >= fast_quotient_limit || q < -fast_quotient_limit;
      // The face sets an end of the span with a quotient the fast path barely handles.
      const int64_t bound = a > 0 ? rec.box_lo[axis] - q : rec.box_lo[axis] + q;
      at_edge = at_edge || (!empty && (q < 0 ? -q : q) >= fast_quotient_limit - 4 * edge &&
                            bound == (a > 0 ? exact.first : exact.last));
    }
  }
  counts.value[scalar_mismatches] += scalars ? 0 : 1;
  counts.value[long_box_rows] += long_box ? 1 : 0;
  counts.value[wide_operand_rows] += wide ? 1 : 0;
  counts.value[fallback_rows] += long_box || wide ? 1 : 0;
  counts.value[saturated_rows] += !long_box && !wide && saturated ? 1 : 0;
  counts.value[bounding_edge_rows] += !long_box && !wide && at_edge ? 1 : 0;
}

}  // namespace bench::row_solver
