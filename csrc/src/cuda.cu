// CUDA backend of the rasterisation ops (ADR 0007, 0009, 0010, 0012). Every kernel is a loop over
// the shared procedures of tetvox/raster.hpp and the helpers of common.hpp, as in the CPU backend
// (cpu.cpp), so the two backends agree bit for bit.
//
// Ownership is found with K3 (ADR 0006): one work item per row, along the last axis, of each
// simplex's grid-clipped box; row_span solves the row and the thread writes the voxels the simplex
// owns. Each voxel has one writer, so these writes need no atomics. Rows reach threads through
// launcher (a) of ADR 0010 D1: count the box rows of each simplex, exclusive-scan the counts, read
// the total back, then launch one thread per row, which finds its simplex by binary search in the
// scanned counts. The other candidates are built beside it and timed before one is chosen.
#include <cuda_runtime.h>

#include <climits>
#include <cstddef>
#include <cstdint>
#include <cub/device/device_scan.cuh>
#include <stdexcept>
#include <string>

#include "common.hpp"
#include "tetvox/cuda.hpp"
#include "tetvox/raster.hpp"

namespace tetvox::cuda {
namespace {

// Threads per block of every kernel. A common starting value, kept by the owner (2026-12-14) until
// the launcher benchmark of the CUDA item tunes it (ADR 0010 D4). It does not affect any result.
constexpr int threads_per_block = 256;

// Most blocks of one launch: the largest first dimension of a grid of thread blocks (2^31 − 1 on
// every compute capability; CUDA C++ Programming Guide, "Compute Capabilities").
constexpr int64_t max_blocks = INT32_MAX;

// Bytes that cudaMemset repeats to fill an output: all bits clear is 0 for integers and reals, all
// bits set is −1 for int32.
constexpr int zero_byte = 0x00;
constexpr int minus_one_byte = 0xFF;

void check(cudaError_t status) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(status));
  }
}

// One thread per index: thread i of the launch calls body(i).
template <class Body>
__global__ void for_each_kernel(int64_t n, Body body) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    body(i);
  }
}

// Queues body(i) for every i in [0, n). Launches nothing when the range is empty (n <= 0, as a
// CPU loop over it). Work that needs more than one launch throws: left as it is by the owner
// (2026-12-14) until the K3 launcher is chosen, since only launcher (a)'s row count can get there.
template <class Body>
void for_each(int64_t n, const Body& body, cudaStream_t stream) {
  if (n <= 0) {
    return;
  }
  const int64_t blocks = (n + threads_per_block - 1) / threads_per_block;
  if (blocks > max_blocks) {
    throw std::runtime_error("the work does not fit one CUDA launch (more than 2^31 - 1 blocks)");
  }
  for_each_kernel<<<static_cast<unsigned int>(blocks), threads_per_block, 0, stream>>>(n, body);
  check(cudaGetLastError());
}

// A temporary device buffer, allocated and freed in stream order from the device's default memory
// pool (ADR 0012). The free is queued too, so it follows every kernel queued before it.
template <class V>
class Temporary {
 public:
  Temporary(int64_t count, cudaStream_t stream) : stream_(stream) {
    check(cudaMallocAsync(&data_, static_cast<std::size_t>(count) * sizeof(V), stream));
  }
  ~Temporary() { cudaFreeAsync(data_, stream_); }
  Temporary(const Temporary&) = delete;
  Temporary& operator=(const Temporary&) = delete;

  V* get() const { return static_cast<V*>(data_); }

 private:
  void* data_ = nullptr;
  cudaStream_t stream_;
};

// Sets every byte of n elements to `byte`.
template <class V>
void fill_bytes(V* data, int64_t n, int byte, cudaStream_t stream) {
  check(cudaMemsetAsync(data, byte, static_cast<std::size_t>(n) * sizeof(V), stream));
}

// The value at a device address once the work queued on the stream is done: waits for the stream.
template <class V>
V read_back(const V* device, cudaStream_t stream) {
  V host;
  check(cudaMemcpyAsync(&host, device, sizeof(V), cudaMemcpyDeviceToHost, stream));
  check(cudaStreamSynchronize(stream));
  return host;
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
  const Temporary<int> flag(1, stream);
  fill_bytes(flag.get(), 1, zero_byte, stream);
  for_each(n, FlagInvalid<Valid>{valid, flag.get()}, stream);
  return read_back(flag.get(), stream) != 0;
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

// The number of rows of the box, 0 when the box is empty on some axis.
template <std::size_t D>
__device__ int64_t num_box_rows(const detail::Box<D>& box) {
  int64_t rows = 1;
  for (std::size_t d = 0; d < D; ++d) {
    if (box.hi[d] < box.lo[d]) {
      return 0;
    }
    if (d + 1 < D) {
      rows *= box.hi[d] - box.lo[d] + 1;
    }
  }
  return rows;
}

// x of the first voxel of row r of a non-empty box, rows numbered in C order: x[D−1] is 0.
template <std::size_t D>
__device__ void box_row_indices(const detail::Box<D>& box, int64_t r, int64_t (&x)[D]) {
  detail::Extents<D> size{};
  for (std::size_t d = 0; d < D; ++d) {
    size.extent[d] = box.hi[d] - box.lo[d] + 1;
  }
  detail::row_indices(size, r, x);
  for (std::size_t d = 0; d + 1 < D; ++d) {
    x[d] += box.lo[d];
  }
  x[D - 1] = 0;
}

template <Real T, std::size_t D>
__device__ void store_barycentrics(const SimplexRecord<T, D>& rec, const int64_t (&x)[D], T* bary) {
  const Barycentrics<T, D> b = barycentric(rec, plane_values(rec, x));
  for (std::size_t j = 1; j <= D; ++j) {
    bary[j - 1] = b.pi[j];
  }
}

// rows[t] = the number of box rows of simplex t on the grid, 0 for a skipped simplex. The extra
// element rows[num_simplices] = 0 makes the exclusive scan end with the total.
template <Real T, std::size_t D>
struct CountRows {
  SimplexSetupView<T, D> s;
  detail::Extents<D> shape;
  int64_t* rows;  // (num_simplices + 1)

  __device__ void operator()(int64_t t) const {
    rows[t] = t < s.num_simplices && s.status[t] == SimplexStatus::ok
                  ? num_box_rows(detail::clipped_box(detail::load_record(s, t), shape))
                  : 0;
  }
};

// The simplex whose rows include global row r: the last t with row_offsets[t] <= r.
__device__ inline int64_t simplex_of_row(const int64_t* row_offsets, int64_t num_simplices,
                                         int64_t r) {
  int64_t lo = 0;
  int64_t hi = num_simplices;  // row_offsets[lo] <= r < row_offsets[hi]
  while (hi - lo > 1) {
    const int64_t mid = lo + (hi - lo) / 2;
    if (row_offsets[mid] <= r) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return lo;
}

// The K3 row procedure for global row r: writes the id of the row's simplex at the voxels it owns
// and, with Bary, their π_1..π_D.
template <Real T, std::size_t D, bool Bary>
struct RasterRow {
  SimplexSetupView<T, D> s;
  detail::Extents<D> shape;
  const int64_t* row_offsets;  // (num_simplices + 1) exclusive scan of the row counts
  int32_t* simplex_id;
  T* bary;  // read only with Bary

  __device__ void operator()(int64_t r) const {
    const int64_t t = simplex_of_row(row_offsets, s.num_simplices, r);
    const SimplexRecord<T, D> rec = detail::load_record(s, t);
    int64_t x[D];
    box_row_indices(detail::clipped_box(rec, shape), r - row_offsets[t], x);
    const RowSpan span = row_span(rec, x, shape[D - 1]);
    const int64_t row_start = detail::voxel_index(shape, x);
    for (int64_t i = span.first; i <= span.last; ++i) {
      simplex_id[row_start + i] = static_cast<int32_t>(t);
      if constexpr (Bary) {
        x[D - 1] = i;
        store_barycentrics(rec, x, bary + (row_start + i) * static_cast<int64_t>(D));
      }
    }
  }
};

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
    store_barycentrics(detail::load_record(s, t), x, out);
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

// In-place exclusive prefix sum of n values.
void exclusive_scan(int64_t* values, int64_t n, cudaStream_t stream) {
  std::size_t bytes = 0;
  check(cub::DeviceScan::ExclusiveSum(nullptr, bytes, values, values, n, stream));
  const Temporary<char> storage(static_cast<int64_t>(bytes), stream);
  check(cub::DeviceScan::ExclusiveSum(storage.get(), bytes, values, values, n, stream));
}

// locate (Bary false) and rasterize (Bary true) with launcher (a): clears the outputs, then one
// thread per box row. Waits for the stream once, to read the number of rows.
template <Real T, std::size_t D, bool Bary>
void raster(const SimplexSetupView<T, D>& s, const GridShape<D>& shape, int32_t* simplex_id,
            T* bary, cudaStream_t stream) {
  detail::check_shape(shape);
  const int64_t voxels = detail::num_voxels(shape);
  if (voxels == 0) {
    return;
  }
  fill_bytes(simplex_id, voxels, minus_one_byte, stream);
  if constexpr (Bary) {
    fill_bytes(bary, voxels * static_cast<int64_t>(D), zero_byte, stream);
  }
  if (s.num_simplices <= 0) {
    return;
  }
  const detail::Extents<D> extents = detail::to_extents(shape);
  const Temporary<int64_t> row_offsets(s.num_simplices + 1, stream);
  for_each(s.num_simplices + 1, CountRows<T, D>{s, extents, row_offsets.get()}, stream);
  exclusive_scan(row_offsets.get(), s.num_simplices + 1, stream);
  const int64_t rows = read_back(row_offsets.get() + s.num_simplices, stream);
  for_each(rows, RasterRow<T, D, Bary>{s, extents, row_offsets.get(), simplex_id, bary}, stream);
}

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
  const Temporary<SkippedCounts> counts(1, stream);
  fill_bytes(counts.get(), 1, zero_byte, stream);
  for_each(num_simplices, CountSkipped{status, counts.get()}, stream);
  const SkippedCounts skipped = read_back(counts.get(), stream);
  return SkippedSimplices{static_cast<int64_t>(skipped.inverted),
                          static_cast<int64_t>(skipped.outside_window)};
}

template <Real T, std::size_t D>
void locate(const SimplexSetupView<T, D>& s, GridShape<D> shape, int32_t* simplex_id,
            cudaStream_t stream) {
  raster<T, D, false>(s, shape, simplex_id, nullptr, stream);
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
  raster<T, D, true>(s, shape, simplex_id, bary, stream);
}

template <Real T, std::size_t D>
void count_claims(const SimplexSetupView<T, D>& s, GridShape<D> shape, int32_t* claims,
                  cudaStream_t stream) {
  detail::check_shape(shape);
  const int64_t voxels = detail::num_voxels(shape);
  if (voxels == 0) {
    return;
  }
  fill_bytes(claims, voxels, zero_byte, stream);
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
