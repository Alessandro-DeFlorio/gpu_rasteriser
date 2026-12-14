// CUDA backend of the rasterisation ops (ADR 0007, 0009, 0010, 0012). Every kernel is a loop over
// the shared procedures of tetvox/raster.hpp and the helpers of common.hpp, as in the CPU backend
// (cpu.cpp), so the two backends agree bit for bit.
//
// Ownership is found with K3 (ADR 0006): one work item per row, along the last axis, of each
// simplex's grid-clipped box. The row procedure and the three candidate launchers of ADR 0010 D1
// are in k3_launchers.cuh; locate and rasterize use launcher (a) until the owner chooses one
// (draft ADR 0013).
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "common.hpp"
#include "cuda_common.cuh"
#include "k3_launchers.cuh"
#include "tetvox/cuda.hpp"
#include "tetvox/raster.hpp"

namespace tetvox::cuda {
namespace {

// The K3 launcher and row solver of locate and rasterize: launcher (a) and row_span, as built in
// phase 1 of the CUDA item, until the owner decides on the benchmark (draft ADR 0013).
using Launcher = detail::ScanLauncher<detail::threads_per_block>;
constexpr bool reject_first = false;

// Queues body(i) for every i in [0, n), one thread per index.
template <class Body>
void for_each(int64_t n, const Body& body, cudaStream_t stream) {
  detail::for_each<detail::threads_per_block>(n, body, stream);
}

// Sets a flag where valid(i) fails. Every writer stores the same value, so the plain store is safe.
template <class Valid>
struct FlagInvalid {
  Valid valid;
  int* flag;

  __device__ void operator()(int64_t i) const {
    if (!valid(i)) {
      *flag = 1;
    }
  }
};

// Whether valid(i) fails for some i in [0, n). The validation pre-pass of ADR 0012: it runs on the
// device and waits for the stream, so the op can throw before it writes anything.
template <class Valid>
bool any_invalid(int64_t n, const Valid& valid, cudaStream_t stream) {
  if (n <= 0) {
    return false;
  }
  const detail::Temporary<int> flag(1, stream);
  detail::fill_bytes(flag.get(), 1, detail::zero_byte, stream);
  for_each(n, FlagInvalid<Valid>{valid, flag.get()}, stream);
  return detail::read_back(flag.get(), stream) != 0;
}

struct ValidVertexIndex {
  const int32_t* simplices;
  int64_t num_vertices;

  __device__ bool operator()(int64_t i) const {
    return detail::valid_vertex(simplices[i], num_vertices);
  }
};

template <Real T, std::size_t D>
struct SetupSimplex {
  MeshView<T, D> mesh;
  int snap_bits;
  SimplexSetupView<T, D> out;

  __device__ void operator()(int64_t t) const { detail::setup_simplex_of(mesh, snap_bits, out, t); }
};

struct SkippedCounts {
  unsigned long long inverted;
  unsigned long long outside_window;
};

// Counts with one atomic per skipped simplex; a valid mesh has none.
struct CountSkipped {
  const SimplexStatus* status;
  SkippedCounts* counts;

  __device__ void operator()(int64_t t) const {
    if (status[t] == SimplexStatus::inverted) {
      atomicAdd(&counts->inverted, 1ULL);
    } else if (status[t] == SimplexStatus::outside_window) {
      atomicAdd(&counts->outside_window, 1ULL);
    }
  }
};

// x of the voxel with C-order element index `index`.
template <std::size_t D>
__device__ void voxel_indices(const detail::Extents<D>& shape, int64_t index, int64_t (&x)[D]) {
  x[D - 1] = index % shape[D - 1];
  detail::row_indices(shape, index / shape[D - 1], x);
}

template <Real T, std::size_t D>
struct ValidSimplexId {
  SimplexSetupView<T, D> s;
  detail::Extents<D> shape;
  const int32_t* simplex_id;

  __device__ bool operator()(int64_t index) const {
    int64_t x[D];
    voxel_indices(shape, index, x);
    return detail::valid_simplex_id(s, simplex_id[index], x);
  }
};

// π_1..π_D of one voxel in the simplex simplex_id names, 0 where it names none.
template <Real T, std::size_t D>
struct BarycentricsOfVoxel {
  SimplexSetupView<T, D> s;
  detail::Extents<D> shape;
  const int32_t* simplex_id;
  T* bary;

  __device__ void operator()(int64_t index) const {
    const int32_t t = simplex_id[index];
    T* const out = bary + index * static_cast<int64_t>(D);
    if (t < 0) {
      for (std::size_t j = 0; j < D; ++j) {
        out[j] = T{0};
      }
      return;
    }
    int64_t x[D];
    voxel_indices(shape, index, x);
    detail::store_barycentrics(detail::load_record(s, t), x, out);
  }
};

// Adds one claim at every voxel of the simplex's clipped box where the inside test holds. It does
// not use row_span, so it checks row_span against owns (ADR 0009).
template <Real T, std::size_t D>
struct CountClaims {
  SimplexSetupView<T, D> s;
  detail::Extents<D> shape;
  int32_t* claims;

  __device__ void operator()(int64_t t) const {
    const SimplexRecord<T, D> rec = detail::load_record(s, t);
    if (rec.status != SimplexStatus::ok) {
      return;
    }
    detail::for_each_in_box<D>(detail::clipped_box(rec, shape), [&](auto... all) {
      const int64_t x[D] = {all...};
      if (owns(plane_values(rec, x))) {
        atomicAdd(&claims[detail::voxel_index(shape, x)], 1);
      }
    });
  }
};

}  // namespace

template <Real T, std::size_t D>
void setup_simplices(const MeshView<T, D>& mesh, int snap_bits, const SimplexSetupView<T, D>& out,
                     cudaStream_t stream) {
  detail::check_setup_arguments(mesh, snap_bits);
  constexpr int64_t corners = D + 1;
  if (any_invalid(mesh.num_simplices * corners, ValidVertexIndex{mesh.simplices, mesh.num_vertices},
                  stream)) {
    throw std::invalid_argument(detail::bad_simplex_index_message);
  }
  for_each(mesh.num_simplices, SetupSimplex<T, D>{mesh, snap_bits, out}, stream);
}

SkippedSimplices count_skipped(const SimplexStatus* status, int64_t num_simplices,
                               cudaStream_t stream) {
  if (num_simplices <= 0) {
    return SkippedSimplices{0, 0};
  }
  const detail::Temporary<SkippedCounts> counts(1, stream);
  detail::fill_bytes(counts.get(), 1, detail::zero_byte, stream);
  for_each(num_simplices, CountSkipped{status, counts.get()}, stream);
  const SkippedCounts skipped = detail::read_back(counts.get(), stream);
  return SkippedSimplices{static_cast<int64_t>(skipped.inverted),
                          static_cast<int64_t>(skipped.outside_window)};
}

template <Real T, std::size_t D>
void locate(const SimplexSetupView<T, D>& s, GridShape<D> shape, int32_t* simplex_id,
            cudaStream_t stream) {
  detail::raster<Launcher, false, reject_first, T, D>(s, shape, simplex_id, nullptr, stream);
}

template <Real T, std::size_t D>
void barycentrics(const SimplexSetupView<T, D>& s, GridShape<D> shape, const int32_t* simplex_id,
                  T* bary, cudaStream_t stream) {
  detail::check_shape(shape);
  const int64_t voxels = detail::num_voxels(shape);
  const detail::Extents<D> extents = detail::to_extents(shape);
  if (any_invalid(voxels, ValidSimplexId<T, D>{s, extents, simplex_id}, stream)) {
    throw std::invalid_argument(detail::bad_simplex_id_message);
  }
  for_each(voxels, BarycentricsOfVoxel<T, D>{s, extents, simplex_id, bary}, stream);
}

template <Real T, std::size_t D>
void rasterize(const SimplexSetupView<T, D>& s, GridShape<D> shape, int32_t* simplex_id, T* bary,
               cudaStream_t stream) {
  detail::raster<Launcher, true, reject_first, T, D>(s, shape, simplex_id, bary, stream);
}

template <Real T, std::size_t D>
void count_claims(const SimplexSetupView<T, D>& s, GridShape<D> shape, int32_t* claims,
                  cudaStream_t stream) {
  detail::check_shape(shape);
  const int64_t voxels = detail::num_voxels(shape);
  if (voxels == 0) {
    return;
  }
  detail::fill_bytes(claims, voxels, detail::zero_byte, stream);
  for_each(s.num_simplices, CountClaims<T, D>{s, detail::to_extents(shape), claims}, stream);
}

#define TETVOX_INSTANTIATE_CUDA(T, D)                                                              \
  template void setup_simplices<T, D>(const MeshView<T, D>&, int, const SimplexSetupView<T, D>&,   \
                                      cudaStream_t);                                               \
  template void locate<T, D>(const SimplexSetupView<T, D>&, GridShape<D>, int32_t*, cudaStream_t); \
  template void barycentrics<T, D>(const SimplexSetupView<T, D>&, GridShape<D>, const int32_t*,    \
                                   T*, cudaStream_t);                                              \
  template void rasterize<T, D>(const SimplexSetupView<T, D>&, GridShape<D>, int32_t*, T*,         \
                                cudaStream_t);                                                     \
  template void count_claims<T, D>(const SimplexSetupView<T, D>&, GridShape<D>, int32_t*,          \
                                   cudaStream_t);
TETVOX_INSTANTIATE_CUDA(float, 1)
TETVOX_INSTANTIATE_CUDA(float, 2)
TETVOX_INSTANTIATE_CUDA(float, 3)
TETVOX_INSTANTIATE_CUDA(double, 1)
TETVOX_INSTANTIATE_CUDA(double, 2)
TETVOX_INSTANTIATE_CUDA(double, 3)
#undef TETVOX_INSTANTIATE_CUDA

}  // namespace tetvox::cuda
