// Experiment for docs/knowledge/samseg-data-term-benchmark.md (not library code): the SAMSEG
// data term of examples/python/_costs.py in C++ with OpenMP, for float32 and float64 fields
// (M, C). Arithmetic is double, as in ADR 0015. Active = owned (simplex_id >= 0) and inside the
// mask. Build: see build.sh.
#include <cmath>
#include <cstdint>

namespace {

template <class T>
double samseg_cost(const int32_t* simplex_id, const uint8_t* mask, const T* likelihoods,
                   const T* field, int64_t num_samples, int num_channels, double evidence_floor,
                   T* grad_field) {
  double cost = 0;
#pragma omp parallel for schedule(static) reduction(+ : cost)
  for (int64_t i = 0; i < num_samples; ++i) {
    T* grad = grad_field + i * num_channels;
    if (simplex_id[i] < 0 || mask[i] == 0) {
      for (int c = 0; c < num_channels; ++c) {
        grad[c] = 0;
      }
      continue;
    }
    const T* l = likelihoods + i * num_channels;
    const T* f = field + i * num_channels;
    double mixture = evidence_floor;
    for (int c = 0; c < num_channels; ++c) {
      mixture += static_cast<double>(l[c]) * static_cast<double>(f[c]);
    }
    cost -= std::log(mixture);
    const double scale = -1.0 / mixture;
    for (int c = 0; c < num_channels; ++c) {
      grad[c] = static_cast<T>(static_cast<double>(l[c]) * scale);
    }
  }
  return cost;
}

}  // namespace

extern "C" double samseg_cost_f32(const int32_t* simplex_id, const uint8_t* mask,
                                  const float* likelihoods, const float* field, int64_t num_samples,
                                  int num_channels, double evidence_floor, float* grad_field) {
  return samseg_cost(simplex_id, mask, likelihoods, field, num_samples, num_channels,
                     evidence_floor, grad_field);
}

extern "C" double samseg_cost_f64(const int32_t* simplex_id, const uint8_t* mask,
                                  const double* likelihoods, const double* field,
                                  int64_t num_samples, int num_channels, double evidence_floor,
                                  double* grad_field) {
  return samseg_cost(simplex_id, mask, likelihoods, field, num_samples, num_channels,
                     evidence_floor, grad_field);
}
