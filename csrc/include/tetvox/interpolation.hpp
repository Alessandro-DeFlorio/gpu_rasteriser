// Per-sample interpolation procedures (ADR 0015). The caller handles ownership and gathers.
#pragma once

#include "tetvox/raster.hpp"

namespace tetvox {

// Reconstruct pi_0 from the D stored weights pi_1..pi_D. Sum in storage precision
// before subtracting once. Roundoff can give a small negative pi_0, even on a face.
template <Real T, std::size_t D>
  requires SupportedDim<D>
TETVOX_HD Barycentrics<T, D> reconstruct_barycentrics(const T* stored) {
  Barycentrics<T, D> weights{};
  T sum = 0;
  for (std::size_t j = 1; j <= D; ++j) {
    weights.pi[j] = stored[j - 1];
    sum += weights.pi[j];
  }
  weights.pi[0] = T{1} - sum;
  return weights;
}

// One channel in local vertex order. Widen before multiplying and round only the result.
template <Real T, std::size_t D>
  requires SupportedDim<D>
TETVOX_HD T interpolate_channel(const Barycentrics<T, D>& weights, const T (&values)[D + 1]) {
  double sum = 0;
  for (std::size_t j = 0; j <= D; ++j) {
    sum += static_cast<double>(weights.pi[j]) * static_cast<double>(values[j]);
  }
  return static_cast<T>(sum);
}

}  // namespace tetvox
