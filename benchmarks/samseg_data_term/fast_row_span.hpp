// A row solver that returns the span of tetvox::row_span without 64-bit divisions (Phase 5A,
// brief I5). Benchmark code: the library keeps row_span.
//
// row_span solves t_j(i) >= 0 per face with one exact int64 division. On the development GPU
// such a division costs as much as 120 float operations for a whole warp, and the four of them
// were 2.0 of the 3.3 ms of rasterize on the real snapshot
// (docs/knowledge/samseg-data-term-benchmark.md). Here the quotient is estimated in float and
// corrected with one int64 multiplication, so the result is exact whenever it can matter.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#include "tetvox/raster.hpp"

namespace candidates {

// Quotients of magnitude below 2^fast_quotient_bits are estimated and corrected, larger ones
// saturate. A float estimate of a quotient up to that limit is off by less than a quarter
// (four roundings of at most 2^-24 relative error each), so its floor is within one of the
// exact floor and one conditional step each way corrects it.
inline constexpr int fast_quotient_bits = 19;
inline constexpr int64_t fast_quotient_limit = int64_t{1} << fast_quotient_bits;
// Boxes at least this long along the row axis use row_span: with them a saturated quotient
// could fall inside the box. Two voxels of margin for the estimate's error.
inline constexpr int64_t fast_extent_limit = fast_quotient_limit - 2;
// Integers below 2^fast_operand_bits in magnitude convert to float from two 32-bit halves.
// Rows with a larger plane value or normal use row_span.
inline constexpr int fast_operand_bits = 47;
inline constexpr uint64_t fast_operand_limit = uint64_t{1} << fast_operand_bits;
inline constexpr int float_bits = 24;  // integers a float holds exactly

namespace detail {

// |v| < fast_operand_limit, for every int64: the shifted value is compared unsigned, so nothing
// overflows and everything outside wraps to a larger number.
TETVOX_HD inline bool is_fast_operand(int64_t v) {
  return static_cast<uint64_t>(v) + (fast_operand_limit - 1) < 2 * fast_operand_limit - 1;
}

// static_cast<float>(v), same bits, for is_fast_operand(v). A conversion from a 64-bit
// integer runs at the rate of double arithmetic on consumer GPUs. The halves convert exactly
// from 32 bits and their sum rounds once, to nearest even, like the conversion.
TETVOX_HD inline float nearest_float(int64_t v) {
  const auto high = static_cast<int32_t>(v >> float_bits);  // floor, |high| <= 2^23
  // v - high 2^24 in [0, 2^24), from the low words: the compiler turns a 32-bit conversion of
  // a masked 64-bit value back into a 64-bit one.
  const uint32_t low = static_cast<uint32_t>(v) - (static_cast<uint32_t>(high) << float_bits);
  return static_cast<float>(high) * static_cast<float>(1 << float_bits) +
         static_cast<float>(static_cast<int32_t>(low));
}

// floor(b / m) for m > 0 when its magnitude is below fast_quotient_limit, otherwise
// +-fast_quotient_limit with the sign of b. `reciprocal` approximates 1 / m. Written without
// branches: lanes of a warp that took different ones would each pay for both.
// Precondition: is_fast_operand(b).
TETVOX_HD inline int64_t saturated_floor_div(int64_t b, int64_t m, float reciprocal) {
  const float estimate = nearest_float(b) * reciprocal;
  const bool saturated = !(std::fabs(estimate) < static_cast<float>(fast_quotient_limit));
  int64_t q = static_cast<int32_t>(std::floor(saturated ? 0.0f : estimate));
  int64_t r = b - q * m;
  const bool below = r < 0;
  q -= below ? 1 : 0;
  r += below ? m : 0;
  q += r >= m ? 1 : 0;
  const int64_t limit = b < 0 ? -fast_quotient_limit : fast_quotient_limit;
  return saturated ? limit : q;
}

}  // namespace detail

// Same result as tetvox::row_span(rec, x, extent) whenever that span is not empty, and an
// empty span whenever it is.
template <tetvox::Real T, std::size_t D>
TETVOX_FORCEINLINE TETVOX_HD tetvox::RowSpan fast_row_span(const tetvox::SimplexRecord<T, D>& rec,
                                                           const int64_t (&x)[D], int64_t extent) {
  constexpr std::size_t axis = D - 1;
  int64_t b[D + 1];
  bool fast = rec.box_hi[axis] - rec.box_lo[axis] < fast_extent_limit;
  for (std::size_t j = 0; j <= D; ++j) {
    b[j] = rec.offset[j];
    for (std::size_t d = 0; d < axis; ++d) {
      b[j] += rec.normal[j][d] * (x[d] - rec.box_lo[d]);
    }
    fast = fast && detail::is_fast_operand(b[j]) && detail::is_fast_operand(rec.normal[j][axis]);
  }
  if (!fast) {
    return tetvox::row_span(rec, x, extent);
  }
  tetvox::RowSpan s{tetvox::detail::max64(rec.box_lo[axis], 0),
                    tetvox::detail::min64(rec.box_hi[axis], extent - 1)};
  bool empty = false;
  for (std::size_t j = 0; j <= D; ++j) {
    const int64_t a = rec.normal[j][axis];
    const int64_t m = a == 0 ? 1 : (a < 0 ? -a : a);
    const int64_t q = detail::saturated_floor_div(b[j], m, 1.0f / detail::nearest_float(m));
    // a > 0: i - lo >= ceil(-b / a) = -floor(b / a). a < 0: i - lo <= floor(b / -a).
    const int64_t first = a > 0 ? rec.box_lo[axis] - q : s.first;
    const int64_t last = a < 0 ? rec.box_lo[axis] + q : s.last;
    s.first = tetvox::detail::max64(s.first, first);
    s.last = tetvox::detail::min64(s.last, last);
    empty = empty || (a == 0 && b[j] < 0);
  }
  return empty ? tetvox::RowSpan{0, -1} : s;
}

}  // namespace candidates
