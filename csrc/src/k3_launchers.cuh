// K3 (ADR 0006): one work item per row, along the last axis, of each simplex's grid-clipped box.
// The row procedure solves the row and writes the voxels the simplex owns; each voxel has one
// writer, so the writes need no atomics.
//
// How rows reach threads is the open choice of ADR 0010 D1. Its three candidates are built here
// side by side, as types with one static `launch`, so that the launcher benchmark
// (benchmarks/k3_launchers.cu) times them in one binary and the owner decides on the numbers
// (draft ADR 0013). They write the same output.
//
// Launchers (b) and (c) use persistent thread blocks that fetch work through a device-side counter
// with one atomic per chunk: the scheme of Laine & Karras, "High-Performance Software Rasterization
// on GPUs" (HPG 2011), also used by Laine et al., "Modular Primitives for High-Performance
// Differentiable Rendering" (ACM TOG 39(6), 2020). The idea is taken from the papers; no code of
// theirs is used (ADR 0010 D5, R4 §5).
//
// Private to the library: not installed.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cub/device/device_scan.cuh>

#include "common.hpp"
#include "cuda_common.cuh"
#include "tetvox/raster.hpp"

namespace tetvox::cuda::detail {

// What the row procedure reads and writes.
template <Real T, std::size_t D>
struct RasterJob {
  SimplexSetupView<T, D> s;
  Extents<D> shape;
  int32_t* simplex_id;
  T* bary;  // read only with Bary
};

// The number of rows of the box, 0 when the box is empty on some axis.
template <std::size_t D>
__device__ int64_t num_box_rows(const Box<D>& box) {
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

// The number of K3 rows of simplex t: its box rows on the grid, 0 for a skipped simplex.
template <Real T, std::size_t D>
__device__ int64_t num_rows_of(const RasterJob<T, D>& job, int64_t t) {
  return job.s.status[t] == SimplexStatus::ok
             ? num_box_rows(clipped_box(load_record(job.s, t), job.shape))
             : 0;
}

// x of the first voxel of row r of a non-empty box, rows numbered in C order: x[D−1] is 0.
template <std::size_t D>
__device__ void box_row_indices(const Box<D>& box, int64_t r, int64_t (&x)[D]) {
  Extents<D> size{};
  for (std::size_t d = 0; d < D; ++d) {
    size.extent[d] = box.hi[d] - box.lo[d] + 1;
  }
  row_indices(size, r, x);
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

// The K3 row procedure for box row `row` of simplex t: writes t at the voxels the row owns and,
// with Bary, their π_1..π_D. RejectFirst selects the row solver (ADR 0010 D2).
template <bool Bary, bool RejectFirst, Real T, std::size_t D>
__device__ void raster_row(const RasterJob<T, D>& job, int64_t t, int64_t row) {
  const SimplexRecord<T, D> rec = load_record(job.s, t);
  int64_t x[D];
  box_row_indices(clipped_box(rec, job.shape), row, x);
  const RowSpan span = solve_row<RejectFirst>(rec, x, job.shape[D - 1]);
  const int64_t row_start = voxel_index(job.shape, x);
  for (int64_t i = span.first; i <= span.last; ++i) {
    job.simplex_id[row_start + i] = static_cast<int32_t>(t);
    if constexpr (Bary) {
      x[D - 1] = i;
      store_barycentrics(rec, x, job.bary + (row_start + i) * static_cast<int64_t>(D));
    }
  }
}

// The entry whose rows include row r: the last i in [0, count) with row_offsets[i] <= r.
// Precondition: row_offsets[0] <= r < row_offsets[count].
__device__ inline int64_t simplex_of_row(const int64_t* row_offsets, int64_t count, int64_t r) {
  int64_t lo = 0;
  int64_t hi = count;  // row_offsets[lo] <= r < row_offsets[hi]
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

// rows[t] = the number of K3 rows of simplex t. The extra element rows[num_simplices] = 0 makes the
// exclusive scan end with the total.
template <Real T, std::size_t D>
struct CountRows {
  RasterJob<T, D> job;
  int64_t* rows;  // (num_simplices + 1)

  __device__ void operator()(int64_t t) const {
    rows[t] = t < job.s.num_simplices ? num_rows_of(job, t) : 0;
  }
};

// In-place exclusive prefix sum of n values.
inline void exclusive_scan(int64_t* values, int64_t n, cudaStream_t stream) {
  std::size_t bytes = 0;
  check(cub::DeviceScan::ExclusiveSum(nullptr, bytes, values, values, n, stream));
  const Temporary<char> storage(static_cast<int64_t>(bytes), stream);
  check(cub::DeviceScan::ExclusiveSum(storage.get(), bytes, values, values, n, stream));
}

// Queues the row counts of every simplex and their exclusive scan: row_offsets[t] is the first
// global row of simplex t and row_offsets[num_simplices] the number of rows.
template <Real T, std::size_t D>
void scan_row_counts(const RasterJob<T, D>& job, int64_t* row_offsets, cudaStream_t stream) {
  const int64_t count = job.s.num_simplices + 1;
  for_each<threads_per_block>(count, CountRows<T, D>{job, row_offsets}, stream);
  exclusive_scan(row_offsets, count, stream);
}

// The number of blocks of a persistent launch: as many as the device keeps resident at once, from
// the occupancy query (ADR 0010 D4). More blocks would only wait for a multiprocessor.
template <class Kernel>
int resident_blocks(Kernel kernel, int threads) {
  int per_multiprocessor = 0;
  check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_multiprocessor, kernel, threads, 0));
  int device = 0;
  check(cudaGetDevice(&device));
  int multiprocessors = 0;
  check(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device));
  return per_multiprocessor * multiprocessors;
}

// A device-side work counter, starting at 0.
class WorkCounter {
 public:
  explicit WorkCounter(cudaStream_t stream) : next_(1, stream) {
    fill_bytes(next_.get(), 1, zero_byte, stream);
  }
  unsigned long long* get() const { return next_.get(); }

 private:
  Temporary<unsigned long long> next_;
};

// Takes the next `count` work items: the index of the first.
__device__ inline int64_t take(unsigned long long* next, int count) {
  return static_cast<int64_t>(atomicAdd(next, static_cast<unsigned long long>(count)));
}

// ---- Launcher (a): global scan, total read back, one thread per row. ----

template <bool Bary, bool RejectFirst, Real T, std::size_t D>
struct RowOfScan {
  RasterJob<T, D> job;
  const int64_t* row_offsets;  // (num_simplices + 1)

  __device__ void operator()(int64_t r) const {
    const int64_t t = simplex_of_row(row_offsets, job.s.num_simplices, r);
    raster_row<Bary, RejectFirst>(job, t, r - row_offsets[t]);
  }
};

// Counts the rows of each simplex, scans the counts, reads the total back (waits for the stream
// once) and launches one thread per row, in blocks of Threads; the thread finds its simplex by
// binary search in the scan.
template <int Threads>
struct ScanLauncher {
  template <bool Bary, bool RejectFirst, Real T, std::size_t D>
  static void launch(const RasterJob<T, D>& job, cudaStream_t stream) {
    const int64_t num_simplices = job.s.num_simplices;
    const Temporary<int64_t> row_offsets(num_simplices + 1, stream);
    scan_row_counts(job, row_offsets.get(), stream);
    const int64_t rows = read_back(row_offsets.get() + num_simplices, stream);
    for_each<Threads>(rows, RowOfScan<Bary, RejectFirst, T, D>{job, row_offsets.get()}, stream);
  }
};

// ---- Launcher (b): global scan, persistent blocks taking chunks of rows. ----

// Every block takes ChunkRows consecutive global rows at a time until the rows run out; the total
// is read on the device. Thread i of the block handles rows i, i + Threads, … of the chunk.
template <bool Bary, bool RejectFirst, int Threads, int ChunkRows, Real T, std::size_t D>
__global__ void row_chunks_kernel(RasterJob<T, D> job, const int64_t* row_offsets,
                                  unsigned long long* next_row) {
  __shared__ int64_t taken;
  const int64_t rows = row_offsets[job.s.num_simplices];
  while (true) {
    if (threadIdx.x == 0) {
      taken = take(next_row, ChunkRows);
    }
    __syncthreads();
    const int64_t first = taken;
    if (first >= rows) {
      return;
    }
    const int64_t end = min64(first + ChunkRows, rows);
    for (int64_t r = first + threadIdx.x; r < end; r += Threads) {
      const int64_t t = simplex_of_row(row_offsets, job.s.num_simplices, r);
      raster_row<Bary, RejectFirst>(job, t, r - row_offsets[t]);
    }
    __syncthreads();  // every thread has read `taken` before thread 0 replaces it
  }
}

template <int Threads, int ChunkRows>
struct RowChunkLauncher {
  template <bool Bary, bool RejectFirst, Real T, std::size_t D>
  static void launch(const RasterJob<T, D>& job, cudaStream_t stream) {
    const Temporary<int64_t> row_offsets(job.s.num_simplices + 1, stream);
    scan_row_counts(job, row_offsets.get(), stream);
    const WorkCounter next_row(stream);
    const auto kernel = row_chunks_kernel<Bary, RejectFirst, Threads, ChunkRows, T, D>;
    kernel<<<resident_blocks(kernel, Threads), Threads, 0, stream>>>(job, row_offsets.get(),
                                                                     next_row.get());
    check(cudaGetLastError());
  }
};

// ---- Launcher (c): persistent blocks taking batches of simplices. ----

// Fewest batches a block of launcher (c) should get, for a mesh small enough for the choice to
// exist: a small mesh is cut into smaller batches than BatchSimplices, since with few batches per
// block the blocks that take the last ones finish long after the others (and with fewer batches
// than blocks, some blocks get none). Chosen on 8192 triangles of 64 rows each and on 6 and 48
// tetrahedra covering 256^3 voxels (docs/knowledge/rasteriser-cuda.md).
inline constexpr int min_batches_per_block = 16;

// Every block takes `batch` consecutive simplices at a time until the simplices run out. It counts
// their rows, scans the counts in shared memory and deals the batch's rows to its threads: thread i
// handles rows i, i + Threads, … and finds the simplex of each by binary search in the batch's
// scan. No global scan, no temporary but the counter, no search over all simplices.
// Precondition: 1 <= batch <= BatchSimplices.
template <bool Bary, bool RejectFirst, int Threads, int BatchSimplices, Real T, std::size_t D>
__global__ void simplex_batches_kernel(RasterJob<T, D> job, unsigned long long* next_simplex,
                                       int batch) {
  __shared__ int64_t taken;
  __shared__ int64_t row_offsets[BatchSimplices + 1];
  while (true) {
    if (threadIdx.x == 0) {
      taken = take(next_simplex, batch);
    }
    __syncthreads();
    const int64_t first = taken;
    if (first >= job.s.num_simplices) {
      return;
    }
    for (int j = threadIdx.x; j < batch; j += Threads) {
      const int64_t t = first + j;
      row_offsets[j] = t < job.s.num_simplices ? num_rows_of(job, t) : 0;
    }
    __syncthreads();
    if (threadIdx.x == 0) {  // exclusive scan in place; row_offsets[batch] is the total
      int64_t sum = 0;
      for (int j = 0; j < batch; ++j) {
        const int64_t count = row_offsets[j];
        row_offsets[j] = sum;
        sum += count;
      }
      row_offsets[batch] = sum;
    }
    __syncthreads();
    const int64_t rows = row_offsets[batch];
    for (int64_t r = threadIdx.x; r < rows; r += Threads) {
      const int64_t j = simplex_of_row(row_offsets, batch, r);
      raster_row<Bary, RejectFirst>(job, first + j, r - row_offsets[j]);
    }
    __syncthreads();  // every thread is done with the shared scan before the next batch
  }
}

template <int Threads, int BatchSimplices, int MinBatchesPerBlock = min_batches_per_block>
struct SimplexBatchLauncher {
  template <bool Bary, bool RejectFirst, Real T, std::size_t D>
  static void launch(const RasterJob<T, D>& job, cudaStream_t stream) {
    const WorkCounter next_simplex(stream);
    const auto kernel = simplex_batches_kernel<Bary, RejectFirst, Threads, BatchSimplices, T, D>;
    const int64_t resident = resident_blocks(kernel, Threads);
    const int64_t batch =
        max64(1, min64(BatchSimplices, job.s.num_simplices / (resident * MinBatchesPerBlock)));
    const int64_t batches = (job.s.num_simplices + batch - 1) / batch;
    const auto blocks = static_cast<unsigned int>(min64(resident, batches));
    kernel<<<blocks, Threads, 0, stream>>>(job, next_simplex.get(), static_cast<int>(batch));
    check(cudaGetLastError());
  }
};

// locate (Bary false) and rasterize (Bary true): clears the outputs, then queues the rows through
// Launch.
template <class Launch, bool Bary, bool RejectFirst, Real T, std::size_t D>
void raster(const SimplexSetupView<T, D>& s, const GridShape<D>& shape, int32_t* simplex_id,
            T* bary, cudaStream_t stream) {
  check_shape(shape);
  const int64_t voxels = num_voxels(shape);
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
  const RasterJob<T, D> job{s, to_extents(shape), simplex_id, bary};
  Launch::template launch<Bary, RejectFirst>(job, stream);
}

}  // namespace tetvox::cuda::detail
