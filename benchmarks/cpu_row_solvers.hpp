// locate and rasterize of the CPU backend with either row solver of ADR 0010 D2: row_span
// (reject_first false, what tetvox::cpu runs) or its candidate with the division-free reject of
// empty rows. Both are instantiated in one translation unit, built by the C++ compiler like
// cpu.cpp, so that the launcher benchmark can time them against each other.
#pragma once

#include <cstddef>
#include <cstdint>

#include "tetvox/types.hpp"

namespace bench {

template <tetvox::Real T, std::size_t D>
void cpu_locate(bool reject_first, const tetvox::SimplexSetupView<T, D>& s,
                const tetvox::GridShape<D>& shape, int32_t* simplex_id);

template <tetvox::Real T, std::size_t D>
void cpu_rasterize(bool reject_first, const tetvox::SimplexSetupView<T, D>& s,
                   const tetvox::GridShape<D>& shape, int32_t* simplex_id, T* bary);

}  // namespace bench
