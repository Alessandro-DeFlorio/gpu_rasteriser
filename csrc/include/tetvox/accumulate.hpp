// Fused CPU costs (op 12, ADR 0009). Include this header for custom cost functors.
#pragma once

#include "tetvox/detail/traversal.hpp"
#include "tetvox/interpolation.hpp"

namespace tetvox {

// Derivatives w.r.t. the D independent weights, accounting for pi_0 = 1 - sum(pi_1..pi_D).
template <std::size_t D>
struct VoxelCost {
  double value;
  double grad_bary[D];
};

template <class Cost, class T, std::size_t D>
concept VoxelCostFunction = requires(const Cost& cost, int64_t i, int64_t s,
                                     const int32_t* vertices, const Barycentrics<T, D>& weights) {
  { cost(i, s, vertices, weights) } noexcept -> std::same_as<VoxelCost<D>>;
};

namespace detail {

// Keep validation and the OpenMP loop in the library even for clients compiled without OpenMP.
// One indirect call per valid simplex. The entire voxel loop, including the cost, can inline.
template <Real T, std::size_t D>
double accumulate_impl(const SimplexSetupView<T, D>& setup, GridShape<D> shape,
                       const ConnectivityView<D>& connectivity, T* moments, const void* context,
                       double (*visit)(const void*, int64_t) noexcept);

}  // namespace detail

namespace cpu {

// cost(flat_voxel, simplex, vertex_indices, weights) must be thread-safe and nonthrowing.
// It receives D+1 indices and weights for each owned voxel passing the optional dense mask
// (nullptr selects all). The caller validates cost-specific inputs and guarantees at most
// one owner per voxel. Skipped simplices or nonfinite total cost give +inf and zero moments.
// Otherwise the (S, D+1, D) output feeds vertex_grad directly. Outputs must be disjoint.
template <class Cost, Real T, std::size_t D>
  requires VoxelCostFunction<Cost, T, D>
double accumulate(const SimplexSetupView<T, D>& setup, GridShape<D> shape,
                  const ConnectivityView<D>& connectivity, const Cost& cost, const bool* mask,
                  T* moments) {
  const auto evaluate = [&](int64_t s) noexcept {
    const auto rec = detail::load_record(setup, s);
    const int32_t* vertices = connectivity.simplices + s * (D + 1);
    double local[D + 1][D]{};
    double total = 0;
    detail::for_each_owned(rec, shape, [&](const int64_t (&x)[D], int64_t i) {
      if (mask && !mask[i]) {
        return;
      }
      const auto raw = barycentric(rec, plane_values(rec, x));
      // Match rasterize + interpolate exactly, including the rounding of the missing weight.
      const auto weights = reconstruct_barycentrics<T, D>(raw.pi + 1);
      const auto sample = cost(i, s, vertices, weights);
      total += sample.value;
      for (std::size_t j = 0; j <= D; ++j) {
        for (std::size_t m = 0; m < D; ++m) {
          local[j][m] += static_cast<double>(weights.pi[j]) * sample.grad_bary[m];
        }
      }
    });
    for (std::size_t j = 0; j <= D; ++j) {
      for (std::size_t m = 0; m < D; ++m) {
        moments[(s * (D + 1) + j) * D + m] = static_cast<T>(local[j][m]);
      }
    }
    return total;
  };
  return detail::accumulate_impl(setup, shape, connectivity, moments, &evaluate,
                                 [](const void* context, int64_t s) noexcept {
                                   return (*static_cast<const decltype(evaluate)*>(context))(s);
                                 });
}

}  // namespace cpu
}  // namespace tetvox
