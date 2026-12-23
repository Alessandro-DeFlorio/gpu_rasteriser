// The fused CUDA traversal of op 12 (ADR 0018, decisions 7 and 13–17). Persistent blocks take K3's
// batches of simplices (ADR 0013) and evaluate the SAMSEG cost at every owned, selected voxel. No
// raster is stored. Nothing is written per voxel, so simplices that claim the same voxel cannot
// race: each adds its own term.
//
// Private to the library: not installed. The benchmark (benchmarks/accumulate.cu) instantiates the
// same kernels to report their registers and shared memory.
#pragma once

#include <cuda_runtime.h>

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "accumulate_common.hpp"
#include "cuda_common.cuh"
#include "fast_row_span.hpp"
#include "k3_launchers.cuh"
#include "tetvox/interpolation.hpp"

namespace tetvox::cuda::detail {

// Rows a lane solves per round, measured on the real seven-class snapshot (ADR 0018, decision 13):
// 8 was as fast, 32 slower. Threads per block and simplices per batch are K3's.
inline constexpr int max_rows_per_lane = 16;
inline constexpr int round_capacity = batch_threads * max_rows_per_lane;

// Classes whose alphas a lane keeps in registers, D + 1 values each. It reads the others from
// memory at every voxel (ADR 0018, decisions 14 and 15).
template <Real T>
inline constexpr int held_classes = std::same_as<T, float> ? 8 : 0;

// It adds these others in chunks. The loop over a chunk is unrolled, so the compiler can issue all
// its loads before the first addition, and a chunk then costs one wait for memory. It has as many
// classes as fit in a 32-byte cache sector. At 44 classes on the development GPU half as many
// floats took 2 to 8 % longer and twice as many doubles up to 4 %
// (docs/knowledge/samseg-data-term-benchmark.md, "Loads per voxel").
inline constexpr int cache_sector_bytes = 32;
template <Real T>
inline constexpr int classes_at_once = cache_sector_bytes / sizeof(T);

// The lanes add their costs to this many double slots, so that no single address takes every
// atomic. The host adds the slots up.
inline constexpr int cost_slots = 1024;

// The shared memory of a block. Span holds an index along a grid row and the length of a row.
template <class Span>
struct BlockMemory {
  int64_t first_simplex;                     // of the batch
  int64_t row_offsets[batch_simplices + 1];  // box rows before each simplex of the batch
  Span span_first[round_capacity];           // last-axis index of each row's first selected voxel
  Span span_count[round_capacity];           // selected voxels of each row
  int64_t lane_offsets[batch_threads + 1];   // selected voxels before each lane's rows
};

// The hardware takes shared memory from the L1 cache of the multiprocessor, and with more than
// this the likelihoods and alphas no longer fit in what is left. On the development GPU 800 bytes
// more cost 70 % at 44 classes, 30 % at 8 classes first and 2 to 18 % on the real snapshot
// (docs/knowledge/samseg-data-term-benchmark.md, "What limited F3").
inline constexpr std::size_t max_shared_bytes = 9752;
static_assert(sizeof(BlockMemory<uint16_t>) <= max_shared_bytes);

// A number of selected voxels of one round. With 16-bit spans it fits in 32 bits. The registers
// this saves let the compiler issue all loads of a chunk of classes together.
template <class Span>
using Count = std::conditional_t<std::same_as<Span, uint16_t>, int, int64_t>;
static_assert(int64_t{round_capacity} * UINT16_MAX <= INT32_MAX);

// What the traversal reads and writes. Layout is that of the likelihoods. The alphas are (N, C).
template <Real T, std::size_t D, ChannelLayout Layout>
struct SamsegJob {
  SimplexSetupView<T, D> s;
  Extents<D> shape;
  const int32_t* simplices;
  const T* alphas;
  const T* likelihoods;
  const bool* mask;  // null selects every voxel
  int64_t num_channels;
  int64_t num_voxels;
  T floor;
  double* sums;   // (S, D + 1, D), zeroed
  double* slots;  // cost_slots, zeroed

  __device__ bool selected(int64_t voxel) const { return mask == nullptr || mask[voxel]; }

  // The likelihood of class c at a voxel is likelihoods_at(voxel)[c * channel_stride()].
  __device__ const T* likelihoods_at(int64_t voxel) const {
    return likelihoods + (Layout == ChannelLayout::last ? voxel * num_channels : voxel);
  }
  __device__ int64_t channel_stride() const {
    return Layout == ChannelLayout::last ? 1 : num_voxels;
  }
};

// Rows [first_row, first_row + rows) of a batch, handled together.
struct Round {
  int64_t first_simplex;  // of the batch
  int batch;              // simplices of the batch
  int64_t first_row;
  int rows;           // at most round_capacity
  int rows_per_lane;  // consecutive rows of the round that each lane solves
};

// static_cast<T>(t), same bits, without the slow 64-bit conversion where float allows it.
template <Real T>
__device__ __forceinline__ T to_real(int64_t t) {
  if constexpr (std::same_as<T, float>) {
    if (is_fast_operand(t)) {
      return nearest_float(t);
    }
  }
  return static_cast<T>(t);
}

// A voxel of a grid row inside a simplex. The plane values advance by exact integer steps, so
// every voxel gets the weights of rasterize, bit for bit.
template <Real T, std::size_t D>
struct RowWalk {
  int64_t voxel;     // C-order element index
  int64_t plane[D];  // t_1..t_D
  int64_t step[D];
  T fraction[D];
  T scale;
};

// Points the walk at last-axis index i of box row `row`, inside the simplex.
template <Real T, std::size_t D>
__device__ __forceinline__ void start_walk(const SimplexRecord<T, D>& rec, const Extents<D>& shape,
                                           int64_t row, int64_t i, RowWalk<T, D>& walk) {
  int64_t x[D];
  box_row_indices(clipped_box(rec, shape), row, x);
  x[D - 1] = i;
  walk.voxel = voxel_index(shape, x);
  const PlaneValues<D> planes = plane_values(rec, x);
  for (std::size_t m = 0; m < D; ++m) {
    walk.plane[m] = planes.t[m + 1];
    walk.step[m] = rec.normal[m + 1][D - 1];
    walk.fraction[m] = rec.fraction[m + 1];
  }
  walk.scale = rec.bary_scale;
}

template <Real T, std::size_t D>
__device__ __forceinline__ void next_voxel(RowWalk<T, D>& walk) {
  ++walk.voxel;
  for (std::size_t m = 0; m < D; ++m) {
    walk.plane[m] += walk.step[m];
  }
}

// The weights at the current voxel: π_1..π_D as rasterize stores them, then π_0 from them.
template <Real T, std::size_t D>
__device__ __forceinline__ Barycentrics<T, D> weights_at(const RowWalk<T, D>& walk) {
  T stored[D];
  for (std::size_t m = 0; m < D; ++m) {
    stored[m] = (to_real<T>(walk.plane[m]) + walk.fraction[m]) * walk.scale;
  }
  return reconstruct_barycentrics<T, D>(stored);
}

// The alphas of a lane's current simplex. Neighbouring lanes are on different simplices, so each
// read of an alpha is a memory access of its own, (D + 1) C of them per voxel. The lane reads
// those of the first held_classes once per simplex instead.
template <Real T, std::size_t D>
struct LaneAlphas {
  const T* row[D + 1];
  T value[D + 1][held_classes<T> > 0 ? held_classes<T> : 1];  // zero beyond the classes
};

// What a lane adds up before it touches the shared sums: its cost and the moments of its current
// simplex.
template <Real T, std::size_t D>
struct Lane {
  double cost = 0;
  double moment[(D + 1) * D] = {};
  bool pending = false;  // `moment` holds terms
  int32_t simplex = -1;  // of `moment` and `alphas`
  LaneAlphas<T, D> alphas;
};

template <Real T, std::size_t D>
struct VoxelTerm {
  double cost;
  T grad_bary[D];
};

template <Real T, std::size_t D, ChannelLayout Layout>
__device__ __forceinline__ void load_alphas(const SamsegJob<T, D, Layout>& job, int64_t simplex,
                                            LaneAlphas<T, D>& alphas) {
  const int32_t* vertices = job.simplices + simplex * static_cast<int64_t>(D + 1);
  for (std::size_t j = 0; j <= D; ++j) {
    alphas.row[j] = job.alphas + static_cast<int64_t>(vertices[j]) * job.num_channels;
  }
  for (std::size_t j = 0; j <= D; ++j) {
    for (int c = 0; c < held_classes<T>; ++c) {
      alphas.value[j][c] = c < job.num_channels ? alphas.row[j][c] : T{0};
    }
  }
}

// Adds the classes [first, first + Chunk), read from memory, to l.
template <int Chunk, Real T, std::size_t D>
__device__ __forceinline__ void add_classes(const T* likelihood, int64_t stride,
                                            const LaneAlphas<T, D>& alphas, int64_t first,
                                            T (&l)[D + 1]) {
#pragma unroll
  for (int k = 0; k < Chunk; ++k) {
    const T value = likelihood[(first + k) * stride];
    for (std::size_t j = 0; j <= D; ++j) {
      l[j] += value * alphas.row[j][first + k];
    }
  }
}

// l_j = sum_c likelihood_c alpha_{j,c} at a voxel, in T. The classes are added in their order.
template <Real T, std::size_t D, ChannelLayout Layout>
__device__ __forceinline__ void contract(const SamsegJob<T, D, Layout>& job, int64_t voxel,
                                         const LaneAlphas<T, D>& alphas, T (&l)[D + 1]) {
  const T* likelihood = job.likelihoods_at(voxel);
  const int64_t stride = job.channel_stride();
  for (std::size_t j = 0; j <= D; ++j) {
    l[j] = T{0};
  }
  for (int c = 0; c < held_classes<T>; ++c) {
    const T value = c < job.num_channels ? likelihood[c * stride] : T{0};
    for (std::size_t j = 0; j <= D; ++j) {
      l[j] += value * alphas.value[j][c];
    }
  }
  constexpr int chunk = classes_at_once<T>;
  int64_t first = held_classes<T>;
  for (; first + chunk <= job.num_channels; first += chunk) {
    add_classes<chunk>(likelihood, stride, alphas, first, l);
  }
  if (first < job.num_channels) {  // the last chunk, with fewer classes
#pragma unroll
    for (int k = 0; k < chunk - 1; ++k) {
      if (first + k < job.num_channels) {
        add_classes<1>(likelihood, stride, alphas, first + k, l);
      }
    }
  }
}

// Adds the walk's voxel to the lane's sums. The products π_j · grad_m are widened before they
// are multiplied, as on the CPU.
template <Real T, std::size_t D, ChannelLayout Layout>
__device__ __forceinline__ void add_voxel(const SamsegJob<T, D, Layout>& job,
                                          const RowWalk<T, D>& walk, Lane<T, D>& lane) {
  const Barycentrics<T, D> weights = weights_at(walk);
  T l[D + 1];
  contract(job, walk.voxel, lane.alphas, l);
  const auto term = mixture_cost<VoxelTerm<T, D>>(weights, l, job.floor);
  lane.cost += term.cost;
  for (std::size_t j = 0; j <= D; ++j) {
    for (std::size_t m = 0; m < D; ++m) {
      lane.moment[j * D + m] +=
          static_cast<double>(weights.pi[j]) * static_cast<double>(term.grad_bary[m]);
    }
  }
  lane.pending = true;
}

// Adds the lane's moments to the sums of its simplex and clears them.
template <Real T, std::size_t D>
__device__ __forceinline__ void flush_moments(double* sums, Lane<T, D>& lane) {
  if (!lane.pending) {
    return;
  }
  constexpr int width = (D + 1) * D;
  double* row = sums + static_cast<int64_t>(lane.simplex) * width;
  for (int k = 0; k < width; ++k) {
    atomicAdd(row + k, lane.moment[k]);
    lane.moment[k] = 0;
  }
  lane.pending = false;
}

// Replaces count[0 … n−1] by the sums before each entry and stores the total in count[n].
__device__ __forceinline__ void scan_in_place(int64_t* count, int n) {
  int64_t sum = 0;
  for (int k = 0; k < n; ++k) {
    const int64_t next = count[k];
    count[k] = sum;
    sum += next;
  }
  count[n] = sum;
}

// Takes the block's next batch and scans the box rows of its simplices. A skipped simplex has no
// rows and an infinite cost (ADR 0018, decision 4), so rejecting it needs no pass of its own over
// the status array and no wait before the traversal. Returns false when no simplex is left.
template <Real T, std::size_t D, ChannelLayout Layout, class Span>
__device__ __forceinline__ bool take_batch(const SamsegJob<T, D, Layout>& job,
                                           unsigned long long* next_simplex, int batch,
                                           BlockMemory<Span>& block, double& cost) {
  if (threadIdx.x == 0) {
    block.first_simplex = take(next_simplex, batch);
  }
  __syncthreads();
  const int64_t first = block.first_simplex;
  if (first >= job.s.num_simplices) {
    return false;
  }
  for (int j = threadIdx.x; j < batch; j += batch_threads) {
    const int64_t t = first + j;
    int64_t rows = 0;
    if (t < job.s.num_simplices) {
      if (job.s.status[t] == SimplexStatus::ok) {
        rows = num_box_rows(clipped_box(load_record(job.s, t), job.shape));
      } else {
        cost = rejected;
      }
    }
    block.row_offsets[j] = rows;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    scan_in_place(block.row_offsets, batch);
  }
  __syncthreads();
  return true;
}

// Pass 1: every lane solves an equal run of consecutive rows and stores each row's first selected
// voxel and their number. Then lane_offsets counts the selected voxels before each run. (Dealing
// the rows as K3 does, so that the record loads of a warp coincide, was 6 % slower: it needs a
// search per row and a second pass over the counts.)
template <Real T, std::size_t D, ChannelLayout Layout, class Span>
__device__ __forceinline__ void solve_rows(const SamsegJob<T, D, Layout>& job, const Round& round,
                                           BlockMemory<Span>& block) {
  int64_t selected = 0;
  const int64_t run_begin = threadIdx.x * round.rows_per_lane;
  const int64_t run_end = min64(run_begin + round.rows_per_lane, round.rows);
  int64_t entry = 0;  // batch entry of the row at hand
  for (int64_t k = run_begin; k < run_end; ++k) {
    const int64_t row = round.first_row + k;
    if (k == run_begin) {
      entry = simplex_of_row(block.row_offsets, round.batch, row);
    }
    while (row >= block.row_offsets[entry + 1]) {
      ++entry;
    }
    const SimplexRecord<T, D> rec = load_record(job.s, round.first_simplex + entry);
    int64_t x[D];
    box_row_indices(clipped_box(rec, job.shape), row - block.row_offsets[entry], x);
    const RowSpan span = fast_row_span(rec, x, job.shape[D - 1]);
    int64_t first = span.first;
    int64_t count = max64(span.last - span.first + 1, 0);
    if (job.mask != nullptr) {
      const bool* mask = job.mask + voxel_index(job.shape, x);
      count = 0;
      for (int64_t i = span.last; i >= span.first; --i) {
        if (mask[i]) {
          first = i;
          ++count;
        }
      }
    }
    block.span_first[k] = static_cast<Span>(first);
    block.span_count[k] = static_cast<Span>(count);
    selected += count;
  }
  block.lane_offsets[threadIdx.x] = selected;
  __syncthreads();
  if (threadIdx.x == 0) {
    scan_in_place(block.lane_offsets, batch_threads);
  }
  __syncthreads();
}

// Where a lane is in its share of the round's selected voxels.
template <class Span>
struct Cursor {
  int k = 0;             // row of the round
  int entry = 0;         // batch entry of the row
  Count<Span> left = 0;  // selected voxels of the row from the walk on
  Count<Span> skip = 0;  // selected voxels of the next row that precede the share
};

// The cursor before selected voxel `voxel` of the round: the first call of next_row starts there.
template <class Span>
__device__ __forceinline__ Cursor<Span> find_voxel(const Round& round,
                                                   const BlockMemory<Span>& block, int64_t voxel) {
  Cursor<Span> at;
  const int lane = static_cast<int>(simplex_of_row(block.lane_offsets, batch_threads, voxel));
  at.k = lane * round.rows_per_lane;
  at.skip = static_cast<Count<Span>>(voxel - block.lane_offsets[lane]);
  while (at.skip >= block.span_count[at.k]) {
    at.skip -= block.span_count[at.k];
    ++at.k;
  }
  at.entry =
      static_cast<int>(simplex_of_row(block.row_offsets, round.batch, round.first_row + at.k));
  --at.k;  // next_row starts row k + 1
  return at;
}

// Moves the lane to the next row that has selected voxels. If that row is of another simplex, the
// lane first adds its moments to the shared sums and loads the alphas.
template <Real T, std::size_t D, ChannelLayout Layout, class Span>
__device__ __forceinline__ void next_row(const SamsegJob<T, D, Layout>& job, const Round& round,
                                         const BlockMemory<Span>& block, Cursor<Span>& at,
                                         RowWalk<T, D>& walk, Lane<T, D>& lane) {
  do {
    ++at.k;
  } while (block.span_count[at.k] == 0);
  const int64_t row = round.first_row + at.k;
  while (row >= block.row_offsets[at.entry + 1]) {
    ++at.entry;
  }
  const int32_t simplex = static_cast<int32_t>(round.first_simplex + at.entry);
  if (simplex != lane.simplex) {
    flush_moments(job.sums, lane);
    lane.simplex = simplex;
    load_alphas(job, simplex, lane.alphas);
  }
  // Without a mask the voxels before the share are consecutive, so one step passes them all. In 1D
  // many lanes share one long row.
  const Count<Span> offset = job.mask == nullptr ? at.skip : 0;
  start_walk(load_record(job.s, simplex), job.shape, row - block.row_offsets[at.entry],
             block.span_first[at.k] + offset, walk);
  at.left = block.span_count[at.k] - at.skip;
  for (at.skip -= offset; at.skip > 0; next_voxel(walk)) {
    if (job.selected(walk.voxel)) {
      --at.skip;
    }
  }
}

// Pass 2: the round's selected voxels are numbered in row order and dealt in equal consecutive
// shares, so every lane runs the voxel code as often as the others. A warp barrier before it makes
// the lanes meet there. A share runs through consecutive rows, so it stays on one simplex for a
// while.
template <Real T, std::size_t D, ChannelLayout Layout, class Span>
__device__ __forceinline__ void add_voxels(const SamsegJob<T, D, Layout>& job, const Round& round,
                                           const BlockMemory<Span>& block, Lane<T, D>& lane) {
  const int64_t total = block.lane_offsets[batch_threads];
  const int64_t begin = total * threadIdx.x / batch_threads;
  const int64_t end = total * (threadIdx.x + 1) / batch_threads;
  const auto share = static_cast<Count<Span>>(end - begin);
  const auto steps =  // of the largest share
      static_cast<Count<Span>>((total + batch_threads - 1) / batch_threads);
  Cursor<Span> at;
  if (share > 0) {
    at = find_voxel(round, block, begin);
  }
  RowWalk<T, D> walk;
  for (Count<Span> step = 0; step < steps; ++step) {
    const bool work = step < share;
    if (work) {
      if (at.left == 0) {
        next_row(job, round, block, at, walk, lane);
      }
      while (!job.selected(walk.voxel)) {
        next_voxel(walk);
      }
    }
    __syncwarp();
    if (work) {
      add_voxel(job, walk, lane);
      --at.left;
      next_voxel(walk);
    }
  }
}

// Every block takes batches until none is left and handles each in rounds of at most
// round_capacity rows. Both passes of a round keep the warps full.
// Precondition: 1 <= batch <= batch_simplices, and the grid's last extent fits in Span.
template <class Span, Real T, std::size_t D, ChannelLayout Layout>
__global__ void samseg_kernel(SamsegJob<T, D, Layout> job, unsigned long long* next_simplex,
                              int batch) {
  __shared__ BlockMemory<Span> block;
  Lane<T, D> lane;
  while (take_batch(job, next_simplex, batch, block, lane.cost)) {
    const int64_t num_rows = block.row_offsets[batch];
    for (int64_t row = 0; row < num_rows; row += round_capacity) {
      const int rows = static_cast<int>(min64(round_capacity, num_rows - row));
      // first_simplex is read here because after a batch without rows, thread 0 may already be
      // writing the next one.
      const Round round{block.first_simplex, batch, row, rows,
                        (rows + batch_threads - 1) / batch_threads};
      solve_rows(job, round, block);
      add_voxels(job, round, block, lane);
      __syncthreads();  // every lane is done with the round's rows before the next pass 1
    }
  }
  flush_moments(job.sums, lane);
  if (lane.cost != 0) {
    atomicAdd(job.slots + (blockIdx.x * blockDim.x + threadIdx.x) % cost_slots, lane.cost);
  }
}

}  // namespace tetvox::cuda::detail
