// Host checks shared by CPU and CUDA interpolation, and the per-sample bodies of the CPU ops
// (ADRs 0015 and 0017). The CUDA kernels are in interpolation_cuda.cu.
#pragma once

#include <initializer_list>

#include "common.hpp"
#include "tetvox/interpolation.hpp"

namespace tetvox::detail {

// Contiguous arrays on a single device. Counts have already been checked for sign.
struct ByteRange {
  std::uintptr_t start;
  std::size_t bytes;

  template <class V>
  ByteRange(const V* data, int64_t rows, int64_t columns = 1)
      : start(reinterpret_cast<std::uintptr_t>(data)) {
    check_size<V>(rows, columns);
    bytes = static_cast<std::size_t>(rows * columns) * sizeof(V);
  }
};

inline void check_disjoint(ByteRange out, std::initializer_list<ByteRange> inputs) {
  for (const auto in : inputs) {
    if (out.bytes == 0 || in.bytes == 0) {
      continue;
    }
    // Compare the distance from the lower address, avoiding end-address overflow.
    if (in.start <= out.start ? out.start - in.start < in.bytes
                              : in.start - out.start < out.bytes) {
      throw std::invalid_argument("out overlaps an input");
    }
  }
}

template <Real T, std::size_t D>
void check_disjoint(ByteRange out, const SimplexSetupView<T, D>& setup) {
  const auto s = setup.num_simplices;
  check_disjoint(out, {{setup.normals, s, (D + 1) * D},
                       {setup.offsets, s, D + 1},
                       {setup.fractions, s, D + 1},
                       {setup.bary_scale, s},
                       {setup.box_lo, s, D},
                       {setup.box_hi, s, D},
                       {setup.status, s}});
}

struct ChannelStrides {
  int64_t row;
  int64_t channel;

  TETVOX_HD int64_t operator()(int64_t i, int64_t c) const { return i * row + c * channel; }
};

template <std::size_t D>
ChannelStrides check_interpolation(const ConnectivityView<D>& connectivity, int64_t num_samples,
                                   int64_t num_channels, ChannelLayout layout) {
  check_connectivity_counts(connectivity.num_vertices, connectivity.num_simplices);
  if (num_samples < 0 || num_channels < 0) {
    throw std::invalid_argument("num_samples and num_channels must be nonnegative");
  }
  if (layout != ChannelLayout::last && layout != ChannelLayout::first) {
    throw std::invalid_argument("invalid channel layout");
  }
  return layout == ChannelLayout::last ? ChannelStrides{num_channels, 1}
                                       : ChannelStrides{1, num_samples};
}

template <Real T, std::size_t D, Real Accum>
struct InterpolateSample {
  const int32_t* simplex_id;
  const T* bary;
  const int32_t* simplices;
  const T* values;
  int64_t num_channels;
  ChannelStrides sample;
  T* field;

  TETVOX_HD void operator()(int64_t i) const {
    const int64_t owner = simplex_id[i];
    if (owner == -1) {
      for (int64_t c = 0; c < num_channels; ++c) {
        field[sample(i, c)] = T{0};
      }
      return;
    }
    const auto weights = reconstruct_barycentrics<T, D>(bary + i * D);
    const int32_t* indices = simplices + owner * (D + 1);
    // Load connectivity once. Indexing simplices inside the channel loop made nvcc
    // reload the same D + 1 indices and recompute each vertex offset for every channel.
    const T* rows[D + 1];
    for (std::size_t j = 0; j <= D; ++j) {
      rows[j] = values + indices[j] * num_channels;
    }
    for (int64_t c = 0; c < num_channels; ++c) {
      T local[D + 1];
      for (std::size_t j = 0; j <= D; ++j) {
        local[j] = rows[j][c];
      }
      field[sample(i, c)] = interpolate_channel<T, D, Accum>(weights, local);
    }
  }
};

// The host checks of op 7 on both backends. Only the CPU also validates the contents of the
// connectivity and owner arrays.
template <Real T, std::size_t D>
ChannelStrides check_interpolate(const int32_t* simplex_id, const T* bary,
                                 const ConnectivityView<D>& connectivity, const T* values,
                                 int64_t num_samples, int64_t num_channels, ChannelLayout layout,
                                 const T* field) {
  const auto sample = check_interpolation(connectivity, num_samples, num_channels, layout);
  check_disjoint({field, num_samples, num_channels},
                 {{simplex_id, num_samples},
                  {bary, num_samples, D},
                  {connectivity.simplices, connectivity.num_simplices, D + 1},
                  {values, connectivity.num_vertices, num_channels}});
  return sample;
}

template <Real Accum, Real T, std::size_t D>
InterpolateSample<T, D, Accum> make_interpolator(const int32_t* simplex_id, const T* bary,
                                                 const ConnectivityView<D>& connectivity,
                                                 const T* values, int64_t num_samples,
                                                 int64_t num_channels, ChannelLayout layout,
                                                 T* field) {
  const auto sample = check_interpolate(simplex_id, bary, connectivity, values, num_samples,
                                        num_channels, layout, field);
  return {simplex_id, bary, connectivity.simplices, values, num_channels, sample, field};
}

// An inactive sample must not read nonfinite weights or values (ADR 0015). A single nonzero
// component, including NaN, enables ordinary arithmetic on every channel.
template <Real T>
TETVOX_HD bool zero_upstream(const T* grad_field, ChannelStrides sample, int64_t i,
                             int64_t num_channels) {
  for (int64_t c = 0; c < num_channels; ++c) {
    if (grad_field[sample(i, c)] != T{0}) {
      return false;
    }
  }
  return true;
}

// The host checks of op 8 on both backends. The scatter sums in double even for float output,
// so the double buffer's byte size is checked for both dtypes.
template <Real T, std::size_t D>
ChannelStrides check_vjp_values(const int32_t* simplex_id, const T* bary,
                                const ConnectivityView<D>& connectivity, const T* grad_field,
                                int64_t num_samples, int64_t num_channels, ChannelLayout layout,
                                const T* grad_values) {
  const auto sample = check_interpolation(connectivity, num_samples, num_channels, layout);
  check_size<double>(connectivity.num_vertices, num_channels);
  check_disjoint({grad_values, connectivity.num_vertices, num_channels},
                 {{simplex_id, num_samples},
                  {bary, num_samples, D},
                  {connectivity.simplices, connectivity.num_simplices, D + 1},
                  {grad_field, num_samples, num_channels}});
  return sample;
}

// Op 9 for one sample on the CPU: D dot products of values[m] - values[0] with the upstream
// vector, in local corner order, widened to Accum = double before differencing. The whole
// upstream vector is tested once. Individual zero components of an active sample still
// multiply their values, so nonfinite values propagate.
template <Real T, std::size_t D, Real Accum>
struct VjpBarySample {
  const int32_t* simplex_id;
  const int32_t* simplices;
  const T* values;
  const T* grad_field;
  int64_t num_channels;
  ChannelStrides sample;
  T* grad_bary;

  TETVOX_HD void operator()(int64_t i) const {
    const int64_t owner = simplex_id[i];
    Accum sums[D]{};
    if (owner != -1 && !zero_upstream(grad_field, sample, i, num_channels)) {
      const int32_t* indices = simplices + owner * (D + 1);
      const T* rows[D + 1];
      for (std::size_t j = 0; j <= D; ++j) {
        rows[j] = values + indices[j] * num_channels;
      }
      for (int64_t c = 0; c < num_channels; ++c) {
        const Accum u = grad_field[sample(i, c)];
        const Accum base = rows[0][c];
        for (std::size_t m = 0; m < D; ++m) {
          const Accum value = rows[m + 1][c];
          sums[m] += (value - base) * u;
        }
      }
    }
    for (std::size_t m = 0; m < D; ++m) {
      grad_bary[i * D + m] = static_cast<T>(sums[m]);
    }
  }
};

// The host checks of op 9 on both backends. Only the CPU also validates the contents of the
// connectivity and owner arrays.
template <Real T, std::size_t D>
ChannelStrides check_vjp_bary(const int32_t* simplex_id, const ConnectivityView<D>& connectivity,
                              const T* values, const T* grad_field, int64_t num_samples,
                              int64_t num_channels, ChannelLayout layout, const T* grad_bary) {
  const auto sample = check_interpolation(connectivity, num_samples, num_channels, layout);
  check_disjoint({grad_bary, num_samples, D},
                 {{simplex_id, num_samples},
                  {connectivity.simplices, connectivity.num_simplices, D + 1},
                  {values, connectivity.num_vertices, num_channels},
                  {grad_field, num_samples, num_channels}});
  return sample;
}

template <Real Accum, Real T, std::size_t D>
VjpBarySample<T, D, Accum> make_vjp_bary(const int32_t* simplex_id,
                                         const ConnectivityView<D>& connectivity, const T* values,
                                         const T* grad_field, int64_t num_samples,
                                         int64_t num_channels, ChannelLayout layout, T* grad_bary) {
  const auto sample = check_vjp_bary(simplex_id, connectivity, values, grad_field, num_samples,
                                     num_channels, layout, grad_bary);
  return {simplex_id, connectivity.simplices, values, grad_field, num_channels, sample, grad_bary};
}

// Ops 10 and 11 return the checked number of output elements. The double sums must fit
// even for float output and empty reductions. Only the CPU validates the
// index and owner-status preconditions by reading the arrays.
template <Real T, std::size_t D>
int64_t check_simplex_moments(const SimplexSetupView<T, D>& setup, const int32_t* simplex_id,
                              const T* bary, const T* grad_bary, int64_t num_samples,
                              const T* moments) {
  const int64_t count = setup.num_simplices;
  if (count < 0 || count > INT32_MAX) {
    throw std::invalid_argument("num_simplices must lie in [0, 2^31 - 1]");
  }
  if (num_samples < 0) {
    throw std::invalid_argument("num_samples must be nonnegative");
  }
  constexpr int64_t width = (D + 1) * D;
  check_size<double>(count, width);
  const ByteRange out{moments, count, width};
  check_disjoint(out,
                 {{simplex_id, num_samples}, {bary, num_samples, D}, {grad_bary, num_samples, D}});
  check_disjoint(out, setup);
  return count * width;
}

template <Real T, std::size_t D>
int64_t check_vertex_grad(const SimplexSetupView<T, D>& setup,
                          const ConnectivityView<D>& connectivity, const T* moments,
                          const T* grad_positions) {
  const int64_t n = connectivity.num_vertices;
  const int64_t count = connectivity.num_simplices;
  check_connectivity_counts(n, count);
  if (setup.num_simplices != count) {
    throw std::invalid_argument("setup and simplices disagree on the number of simplices");
  }
  constexpr int64_t width = (D + 1) * D;
  check_size<double>(n, D);
  const ByteRange out{grad_positions, n, D};
  check_disjoint(out, {{connectivity.simplices, count, D + 1}, {moments, count, width}});
  check_disjoint(out, setup);
  return n * static_cast<int64_t>(D);
}

}  // namespace tetvox::detail
