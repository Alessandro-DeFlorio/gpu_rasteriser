// Shared host checks and per-sample forward computation (ADRs 0015 and 0017).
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

// Only the CPU also validates the contents of the connectivity and owner arrays.
template <Real Accum, Real T, std::size_t D>
InterpolateSample<T, D, Accum> make_interpolator(const int32_t* simplex_id, const T* bary,
                                                 const ConnectivityView<D>& connectivity,
                                                 const T* values, int64_t num_samples,
                                                 int64_t num_channels, ChannelLayout layout,
                                                 T* field) {
  const auto sample = check_interpolation(connectivity, num_samples, num_channels, layout);
  check_disjoint({field, num_samples, num_channels},
                 {{simplex_id, num_samples},
                  {bary, num_samples, D},
                  {connectivity.simplices, connectivity.num_simplices, D + 1},
                  {values, connectivity.num_vertices, num_channels}});
  return {simplex_id, bary, connectivity.simplices, values, num_channels, sample, field};
}

}  // namespace tetvox::detail
