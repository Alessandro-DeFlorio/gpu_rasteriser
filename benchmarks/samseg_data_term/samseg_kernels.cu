// Experiment kernels for docs/knowledge/samseg-data-term-benchmark.md (not library code): the
// SAMSEG data term on the GPU on top of tetvox's raster, D = 3.
//
// Two routes from (simplex_id, bary) to the cost and the vertex-position gradient, named as in
// research brief R5 section D:
//   generic: interpolate -> samseg_cost -> vjp_bary -> moments -> vertex_grad   (ops 7, cost, 9-11)
//   reduced: one pass computing the cost and the corner moments -> vertex_grad
//
// Template parameters: A is the per-voxel arithmetic type and S the scatter (atomic) type, so
// (float, float) is prototype-like, (double, double) is ADR 0015, and (float, double) is in
// between. Inputs and outputs are float32. No validation anywhere: the benchmark passes arrays
// that tetvox produced.
//
// Build: see build.sh.
#include <cuda_runtime_api.h>

#include <cmath>
#include <cstdint>

#include "tetvox/interpolation.hpp"

namespace {

constexpr int kDim = 3;
constexpr int kCorners = kDim + 1;
constexpr int kMomentWidth = kCorners * kDim;
// Same block size as the tetvox kernels (rasteriser-cuda.md).
constexpr int kThreads = 128;
// The summed cost is spread over this many double slots to avoid one contended address; the
// caller adds them up.
constexpr int kCostSlots = 1024;

template <class A>
__device__ __forceinline__ A neg_log(A x) {
  if constexpr (sizeof(A) == sizeof(float)) {
    return -logf(x);
  } else {
    return -log(x);
  }
}

// Adds the warp's cost to one slot. Every lane of the warp must call this.
template <class A>
__device__ __forceinline__ void add_cost(A cost, double* cost_slots) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    cost += __shfl_down_sync(0xffffffffu, cost, offset);
  }
  if ((threadIdx.x & 31) == 0) {
    const unsigned slot = (blockIdx.x * (kThreads / 32) + threadIdx.x / 32) % kCostSlots;
    atomicAdd(cost_slots + slot, static_cast<double>(cost));
  }
}

// ---- generic route ------------------------------------------------------------------------

// Op 7. field (M, C), zero where unowned.
template <class A>
__global__ void interpolate_kernel(const int32_t* __restrict__ simplex_id,
                                   const float* __restrict__ bary,
                                   const int32_t* __restrict__ simplices,
                                   const float* __restrict__ values, int64_t num_samples,
                                   int num_channels, float* __restrict__ field) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  if (i >= num_samples) {
    return;
  }
  float* out = field + i * num_channels;
  const int32_t owner = simplex_id[i];
  if (owner < 0) {
    for (int c = 0; c < num_channels; ++c) {
      out[c] = 0.0f;
    }
    return;
  }
  const int32_t* idx = simplices + static_cast<int64_t>(owner) * kCorners;
  const float* v[kCorners];
  for (int j = 0; j < kCorners; ++j) {
    v[j] = values + static_cast<int64_t>(idx[j]) * num_channels;
  }
  const auto w = tetvox::reconstruct_barycentrics<float, kDim>(bary + i * kDim);
  for (int c = 0; c < num_channels; ++c) {
    A sum = 0;
    for (int j = 0; j < kCorners; ++j) {
      sum += static_cast<A>(w.pi[j]) * static_cast<A>(v[j][c]);
    }
    out[c] = static_cast<float>(sum);
  }
}

// The SAMSEG data term: cost = -sum log(floor + l . field) over active samples, and its field
// derivative -l / mixture (zero at inactive samples). Active = owned and inside the mask.
template <class A>
__global__ void samseg_cost_kernel(const int32_t* __restrict__ simplex_id,
                                   const uint8_t* __restrict__ mask,
                                   const float* __restrict__ likelihoods,
                                   const float* __restrict__ field, int64_t num_samples,
                                   int num_channels, float evidence_floor,
                                   float* __restrict__ grad_field, double* cost_slots) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  A cost = 0;
  if (i < num_samples) {
    float* grad = grad_field + i * num_channels;
    if (simplex_id[i] >= 0 && mask[i] != 0) {
      const float* l = likelihoods + i * num_channels;
      const float* f = field + i * num_channels;
      A mixture = evidence_floor;
      for (int c = 0; c < num_channels; ++c) {
        mixture += static_cast<A>(l[c]) * static_cast<A>(f[c]);
      }
      cost = neg_log(mixture);
      const A scale = A{-1} / mixture;
      for (int c = 0; c < num_channels; ++c) {
        grad[c] = static_cast<float>(static_cast<A>(l[c]) * scale);
      }
    } else {
      for (int c = 0; c < num_channels; ++c) {
        grad[c] = 0.0f;
      }
    }
  }
  add_cost(cost, cost_slots);
}

// Op 9. grad_bary (M, 3); zero where unowned or where the upstream vector is all zero.
template <class A>
__global__ void vjp_bary_kernel(const int32_t* __restrict__ simplex_id,
                                const int32_t* __restrict__ simplices,
                                const float* __restrict__ values,
                                const float* __restrict__ grad_field, int64_t num_samples,
                                int num_channels, float* __restrict__ grad_bary) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  if (i >= num_samples) {
    return;
  }
  A sums[kDim] = {};
  const int32_t owner = simplex_id[i];
  const float* u = grad_field + i * num_channels;
  bool active = false;
  if (owner >= 0) {
    for (int c = 0; c < num_channels; ++c) {
      active |= u[c] != 0.0f;
    }
  }
  if (active) {
    const int32_t* idx = simplices + static_cast<int64_t>(owner) * kCorners;
    const float* v[kCorners];
    for (int j = 0; j < kCorners; ++j) {
      v[j] = values + static_cast<int64_t>(idx[j]) * num_channels;
    }
    for (int c = 0; c < num_channels; ++c) {
      const A base = v[0][c];
      const A upstream = u[c];
      for (int m = 0; m < kDim; ++m) {
        sums[m] += (static_cast<A>(v[m + 1][c]) - base) * upstream;
      }
    }
  }
  for (int m = 0; m < kDim; ++m) {
    grad_bary[i * kDim + m] = static_cast<float>(sums[m]);
  }
}

// Op 10. sums (S, 4, 3) must be zero on entry.
template <class S>
__global__ void moments_kernel(const int32_t* __restrict__ simplex_id,
                               const float* __restrict__ bary, const float* __restrict__ grad_bary,
                               int64_t num_samples, S* sums) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  if (i >= num_samples) {
    return;
  }
  const int32_t owner = simplex_id[i];
  if (owner < 0) {
    return;
  }
  const float* u = grad_bary + i * kDim;
  if (u[0] == 0.0f && u[1] == 0.0f && u[2] == 0.0f) {
    return;
  }
  const auto w = tetvox::reconstruct_barycentrics<float, kDim>(bary + i * kDim);
  S* out = sums + static_cast<int64_t>(owner) * kMomentWidth;
  for (int j = 0; j < kCorners; ++j) {
    for (int m = 0; m < kDim; ++m) {
      atomicAdd(out + j * kDim + m, static_cast<S>(w.pi[j]) * static_cast<S>(u[m]));
    }
  }
}

// ---- reduced route ------------------------------------------------------------------------

// Ops 7, cost, 9 and 10 in one pass over the voxels. Never materialises field or grad_field.
template <class A, class S>
__global__ void reduced_kernel(const int32_t* __restrict__ simplex_id,
                               const float* __restrict__ bary, const uint8_t* __restrict__ mask,
                               const int32_t* __restrict__ simplices,
                               const float* __restrict__ values,
                               const float* __restrict__ likelihoods, int64_t num_samples,
                               int num_channels, float evidence_floor, S* moment_sums,
                               double* cost_slots) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  A cost = 0;
  if (i < num_samples) {
    const int32_t owner = simplex_id[i];
    if (owner >= 0 && mask[i] != 0) {
      const int32_t* idx = simplices + static_cast<int64_t>(owner) * kCorners;
      const float* v[kCorners];
      for (int j = 0; j < kCorners; ++j) {
        v[j] = values + static_cast<int64_t>(idx[j]) * num_channels;
      }
      const float* l = likelihoods + i * num_channels;
      // a_j = sum_c l_c * alpha_{v_j, c}: the likelihood of the voxel under each corner.
      A corner[kCorners] = {};
      for (int c = 0; c < num_channels; ++c) {
        const A lc = l[c];
        for (int j = 0; j < kCorners; ++j) {
          corner[j] += lc * static_cast<A>(v[j][c]);
        }
      }
      const auto w = tetvox::reconstruct_barycentrics<float, kDim>(bary + i * kDim);
      A mixture = evidence_floor;
      for (int j = 0; j < kCorners; ++j) {
        mixture += static_cast<A>(w.pi[j]) * corner[j];
      }
      cost = neg_log(mixture);
      const A scale = A{-1} / mixture;
      S grad_bary[kDim];
      for (int m = 0; m < kDim; ++m) {
        grad_bary[m] = static_cast<S>((corner[m + 1] - corner[0]) * scale);
      }
      S* out = moment_sums + static_cast<int64_t>(owner) * kMomentWidth;
      for (int j = 0; j < kCorners; ++j) {
        for (int m = 0; m < kDim; ++m) {
          atomicAdd(out + j * kDim + m, static_cast<S>(w.pi[j]) * grad_bary[m]);
        }
      }
    }
  }
  add_cost(cost, cost_slots);
}

// ---- shared tail --------------------------------------------------------------------------

// Op 11 from moments of type S (float32 array or the double sums). sums (N, 3) zero on entry.
template <class S>
__global__ void vertex_grad_kernel(const int64_t* __restrict__ normals,
                                   const float* __restrict__ bary_scale,
                                   const uint8_t* __restrict__ status,
                                   const int32_t* __restrict__ simplices,
                                   const S* __restrict__ moments, int64_t num_simplices,
                                   double* sums) {
  const int64_t s = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  if (s >= num_simplices || status[s] != 0) {
    return;
  }
  double inverse[kDim][kDim];
  tetvox::simplex_inverse<float, kDim>(normals + s * kMomentWidth, bary_scale[s], inverse);
  for (int j = 0; j < kCorners; ++j) {
    const S* moment = moments + s * kMomentWidth + j * kDim;
    if (moment[0] == 0 && moment[1] == 0 && moment[2] == 0) {
      continue;
    }
    double* out = sums + static_cast<int64_t>(simplices[s * kCorners + j]) * kDim;
    for (int d = 0; d < kDim; ++d) {
      double sum = 0;
      for (int m = 0; m < kDim; ++m) {
        sum += static_cast<double>(moment[m]) * inverse[m][d];
      }
      atomicAdd(out + d, -sum);
    }
  }
}

__global__ void narrow_kernel(const double* __restrict__ in, int64_t count,
                              float* __restrict__ out) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  if (i < count) {
    out[i] = static_cast<float>(in[i]);
  }
}

unsigned blocks(int64_t count) { return static_cast<unsigned>((count + kThreads - 1) / kThreads); }

cudaStream_t as_stream(void* stream) { return static_cast<cudaStream_t>(stream); }

int last_error() { return static_cast<int>(cudaPeekAtLastError()); }

}  // namespace

// ---- C entry points (ctypes). Every pointer is device memory; the caller zeroes the scatter
// buffers and the cost slots. Suffix: arithmetic type, then scatter type where there is one.

#define BENCH_EXPORT_ARITH(NAME, A)                                                              \
  extern "C" int bench_interpolate_##NAME(                                                       \
      const void* simplex_id, const void* bary, const void* simplices, const void* values,       \
      int64_t num_samples, int num_channels, void* field, void* stream) {                        \
    interpolate_kernel<A><<<blocks(num_samples), kThreads, 0, as_stream(stream)>>>(              \
        static_cast<const int32_t*>(simplex_id), static_cast<const float*>(bary),                \
        static_cast<const int32_t*>(simplices), static_cast<const float*>(values), num_samples,  \
        num_channels, static_cast<float*>(field));                                               \
    return last_error();                                                                         \
  }                                                                                              \
  extern "C" int bench_samseg_cost_##NAME(                                                       \
      const void* simplex_id, const void* mask, const void* likelihoods, const void* field,      \
      int64_t num_samples, int num_channels, float evidence_floor, void* grad_field,             \
      void* cost_slots, void* stream) {                                                          \
    samseg_cost_kernel<A><<<blocks(num_samples), kThreads, 0, as_stream(stream)>>>(              \
        static_cast<const int32_t*>(simplex_id), static_cast<const uint8_t*>(mask),              \
        static_cast<const float*>(likelihoods), static_cast<const float*>(field), num_samples,   \
        num_channels, evidence_floor, static_cast<float*>(grad_field),                           \
        static_cast<double*>(cost_slots));                                                       \
    return last_error();                                                                         \
  }                                                                                              \
  extern "C" int bench_vjp_bary_##NAME(                                                          \
      const void* simplex_id, const void* simplices, const void* values, const void* grad_field, \
      int64_t num_samples, int num_channels, void* grad_bary, void* stream) {                    \
    vjp_bary_kernel<A><<<blocks(num_samples), kThreads, 0, as_stream(stream)>>>(                 \
        static_cast<const int32_t*>(simplex_id), static_cast<const int32_t*>(simplices),         \
        static_cast<const float*>(values), static_cast<const float*>(grad_field), num_samples,   \
        num_channels, static_cast<float*>(grad_bary));                                           \
    return last_error();                                                                         \
  }

#define BENCH_EXPORT_SCATTER(NAME, S)                                                         \
  extern "C" int bench_moments_##NAME(const void* simplex_id, const void* bary,               \
                                      const void* grad_bary, int64_t num_samples, void* sums, \
                                      void* stream) {                                         \
    moments_kernel<S><<<blocks(num_samples), kThreads, 0, as_stream(stream)>>>(               \
        static_cast<const int32_t*>(simplex_id), static_cast<const float*>(bary),             \
        static_cast<const float*>(grad_bary), num_samples, static_cast<S*>(sums));            \
    return last_error();                                                                      \
  }                                                                                           \
  extern "C" int bench_vertex_grad_##NAME(                                                    \
      const void* normals, const void* bary_scale, const void* status, const void* simplices, \
      const void* moments, int64_t num_simplices, void* sums, void* stream) {                 \
    vertex_grad_kernel<S><<<blocks(num_simplices), kThreads, 0, as_stream(stream)>>>(         \
        static_cast<const int64_t*>(normals), static_cast<const float*>(bary_scale),          \
        static_cast<const uint8_t*>(status), static_cast<const int32_t*>(simplices),          \
        static_cast<const S*>(moments), num_simplices, static_cast<double*>(sums));           \
    return last_error();                                                                      \
  }

#define BENCH_EXPORT_REDUCED(NAME, A, S)                                                        \
  extern "C" int bench_reduced_##NAME(                                                          \
      const void* simplex_id, const void* bary, const void* mask, const void* simplices,        \
      const void* values, const void* likelihoods, int64_t num_samples, int num_channels,       \
      float evidence_floor, void* moment_sums, void* cost_slots, void* stream) {                \
    reduced_kernel<A, S><<<blocks(num_samples), kThreads, 0, as_stream(stream)>>>(              \
        static_cast<const int32_t*>(simplex_id), static_cast<const float*>(bary),               \
        static_cast<const uint8_t*>(mask), static_cast<const int32_t*>(simplices),              \
        static_cast<const float*>(values), static_cast<const float*>(likelihoods), num_samples, \
        num_channels, evidence_floor, static_cast<S*>(moment_sums),                             \
        static_cast<double*>(cost_slots));                                                      \
    return last_error();                                                                        \
  }

BENCH_EXPORT_ARITH(f32, float)
BENCH_EXPORT_ARITH(f64, double)
BENCH_EXPORT_SCATTER(f32, float)
BENCH_EXPORT_SCATTER(f64, double)
BENCH_EXPORT_REDUCED(f32_f32, float, float)
BENCH_EXPORT_REDUCED(f32_f64, float, double)
BENCH_EXPORT_REDUCED(f64_f64, double, double)

extern "C" int bench_narrow(const void* in, int64_t count, void* out, void* stream) {
  narrow_kernel<<<blocks(count), kThreads, 0, as_stream(stream)>>>(static_cast<const double*>(in),
                                                                   count, static_cast<float*>(out));
  return last_error();
}

extern "C" int bench_cost_slots() { return kCostSlots; }
