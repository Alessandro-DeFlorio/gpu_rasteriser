// Interpolation procedures (ADR 0015). The caller handles ownership, gathers and scatters.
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

// One channel in local vertex order. CPU widens before multiplying. CUDA op 7 uses
// Accum = T for native products and sums (ADR 0017).
template <Real T, std::size_t D, Real Accum = double>
  requires SupportedDim<D>
TETVOX_HD T interpolate_channel(const Barycentrics<T, D>& weights, const T (&values)[D + 1]) {
  Accum sum = 0;
  for (std::size_t j = 0; j <= D; ++j) {
    sum += static_cast<Accum>(weights.pi[j]) * static_cast<Accum>(values[j]);
  }
  return static_cast<T>(sum);
}

// Build A^-1 once for an ok simplex. normals points at its full (D + 1, D) record.
// The gradients of the D stored barycentrics are the rows, omitting face zero.
template <Real T, std::size_t D>
  requires SupportedDim<D>
TETVOX_HD void simplex_inverse(const int64_t* normals, T bary_scale, double (&inverse)[D][D]) {
  for (std::size_t m = 0; m < D; ++m) {
    for (std::size_t d = 0; d < D; ++d) {
      inverse[m][d] =
          static_cast<double>(normals[(m + 1) * D + d]) * static_cast<double>(bary_scale);
    }
  }
}

// One corner's contribution -A^-T m, written as a row -m @ inverse.
template <Real T, std::size_t D>
  requires SupportedDim<D>
TETVOX_HD void corner_position_grad(const T* moment, const double (&inverse)[D][D],
                                    double (&grad)[D]) {
  for (std::size_t d = 0; d < D; ++d) {
    double sum = 0;
    for (std::size_t m = 0; m < D; ++m) {
      sum += static_cast<double>(moment[m]) * inverse[m][d];
    }
    grad[d] = -sum;
  }
}

}  // namespace tetvox
