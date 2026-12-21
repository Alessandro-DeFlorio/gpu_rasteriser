// Phase 5A candidates that walk the K3 rows themselves (brief I5): the mask-aware raster of
// M and the fused traversals F1, F2 and F3, which evaluate the cost at each owned selected
// voxel and store no raster. Benchmark code, not library code.
#pragma once

#include "candidates_common.cuh"
#include "fast_row_span.hpp"

namespace candidates {

// `exact` is tetvox::row_span, `fast` is fast_row_span. Both give the same spans.
enum class Solver { exact, fast };

template <Solver Solve, Real T>
__device__ __forceinline__ tetvox::RowSpan solve_row(const SimplexRecord<T, dim>& rec,
                                                     const int64_t (&x)[dim], int64_t extent) {
  if constexpr (Solve == Solver::fast) {
    return fast_row_span(rec, x, extent);
  } else {
    return tetvox::row_span(rec, x, extent);
  }
}

// static_cast<T>(t), same bits, without the slow conversion where float allows it.
template <Real T>
__device__ __forceinline__ T real_of(int64_t t) {
  if constexpr (std::same_as<T, float>) {
    if (detail::is_fast_operand(t)) {
      return detail::nearest_float(t);
    }
  }
  return static_cast<T>(t);
}

// One box row of one simplex, walked voxel by voxel along the last axis. The plane values
// advance by exact integer steps, so every voxel gets the weights of tetvox::barycentric.
template <Real T>
struct RowWalk {
  int64_t voxel;       // flat index of the current voxel
  int64_t end;         // one past the row's last owned voxel
  int64_t plane[dim];  // t_1 .. t_D at the current voxel
  int64_t step[dim];
  T fraction[dim];
  T scale;
};

// Points the walk at the voxels the simplex owns in box row `row`; none leaves voxel == end.
template <Solver Solve, Real T>
__device__ __forceinline__ void start_row(const SimplexRecord<T, dim>& rec,
                                          const gpu::Extents<dim>& shape, int64_t row,
                                          RowWalk<T>& walk) {
  int64_t x[dim];
  gpu::box_row_indices(gpu::clipped_box(rec, shape), row, x);
  const tetvox::RowSpan span = solve_row<Solve>(rec, x, shape[dim - 1]);
  if (span.first > span.last) {
    walk.voxel = 0;
    walk.end = 0;
    return;
  }
  const int64_t row_start = gpu::voxel_index(shape, x);
  walk.voxel = row_start + span.first;
  walk.end = row_start + span.last + 1;
  x[dim - 1] = span.first;
  const tetvox::PlaneValues<dim> planes = tetvox::plane_values(rec, x);
  for (std::size_t m = 0; m < dim; ++m) {
    walk.plane[m] = planes.t[m + 1];
    walk.step[m] = rec.normal[m + 1][dim - 1];
    walk.fraction[m] = rec.fraction[m + 1];
  }
  walk.scale = rec.bary_scale;
}

template <Real T>
__device__ __forceinline__ void next_voxel(RowWalk<T>& walk) {
  ++walk.voxel;
  for (std::size_t m = 0; m < dim; ++m) {
    walk.plane[m] += walk.step[m];
  }
}

// pi_1 .. pi_D at the current voxel, as rasterize stores them.
template <Real T>
__device__ __forceinline__ void stored_weights(const RowWalk<T>& walk, T (&stored)[dim]) {
  for (std::size_t m = 0; m < dim; ++m) {
    stored[m] = (real_of<T>(walk.plane[m]) + walk.fraction[m]) * walk.scale;
  }
}

// Classes whose alphas an F3 lane keeps in registers (4 per class). Covers the seven classes
// of the real snapshot; chosen for it, not tuned. Phase 5A.1 compares other sizes
// (candidates.cu).
inline constexpr int held_channels = 8;

// What a lane that holds the alphas of Held classes does with more classes than that.
enum class Excess {
  branch,  // reads every alpha from memory, decided inside the kernel (Phase 5A's F3)
  none,    // cannot happen: the launch chose this kernel for at most Held classes
  memory   // reads the alphas of the classes from Held on from memory, holds the others
};

// The alpha rows of a lane's current simplex. In F2 and F3 every lane of a warp is on another
// simplex, so each lane's load of an alpha is a memory access of its own, 4 C of them per
// voxel. With Held > 0 the lane keeps the rows of up to Held classes in registers instead and
// loads them once per simplex.
template <Real T, int Held>
struct LaneAlphas {
  const T* row[corners];
  T value[corners][Held > 0 ? Held : 1];  // zero beyond the classes
};

template <Excess Beyond, class Data, Real T, int Held>
__device__ __forceinline__ void load_alphas(const Data& data, int64_t simplex,
                                            LaneAlphas<T, Held>& alpha) {
  alpha_rows(data, simplex, alpha.row);
  if (Beyond != Excess::branch || data.num_channels <= Held) {
    for (int j = 0; j < corners; ++j) {
      for (int c = 0; c < Held; ++c) {
        alpha.value[j][c] = c < data.num_channels ? alpha.row[j][c] : T{0};
      }
    }
  }
}

// l_j = sum_c l_c alpha_{j,c} with the lane's alphas. The classes are added in their order and
// the padded terms are zero times zero, so every variant gives the same bits.
template <Excess Beyond, class Data, Real T, int Held>
__device__ __forceinline__ void lane_likelihoods(const Data& data, int64_t voxel,
                                                 const LaneAlphas<T, Held>& alpha,
                                                 T (&l)[corners]) {
  for (int j = 0; j < corners; ++j) {
    l[j] = T{0};
  }
  if (Beyond == Excess::branch && data.num_channels > Held) {
    add_classes(data, voxel, alpha.row, 0, data.num_channels, l);
    return;
  }
  const T* likelihood = data.likelihoods_at(voxel);
  const int64_t stride = data.channel_stride();
  for (int c = 0; c < Held; ++c) {
    const T lc = c < data.num_channels ? likelihood[c * stride] : T{0};
    for (int j = 0; j < corners; ++j) {
      l[j] += lc * alpha.value[j][c];
    }
  }
  if constexpr (Beyond == Excess::memory) {
    add_classes(data, voxel, alpha.row, Held, data.num_channels, l);
  }
}

// Adds one selected voxel to a lane's sums: the cost, and the twelve products pi_j grad_m
// widened before they are multiplied, as on the CPU (accumulate.hpp).
template <Excess Beyond, bool Moments = true, class Data, Real T, int Held>
__device__ __forceinline__ void add_voxel(const Data& data, const RowWalk<T>& walk,
                                          const LaneAlphas<T, Held>& alpha, double (&moment)[width],
                                          double& cost) {
  T stored[dim];
  stored_weights(walk, stored);
  const auto weights = tetvox::reconstruct_barycentrics<T, dim>(stored);
  T l[corners];
  lane_likelihoods<Beyond>(data, walk.voxel, alpha, l);
  const auto term = voxel_term(l, weights, data.floor);
  cost += term.cost;
  if constexpr (Moments) {
    for (int j = 0; j < corners; ++j) {
      for (std::size_t m = 0; m < dim; ++m) {
        moment[j * dim + m] +=
            static_cast<double>(weights.pi[j]) * static_cast<double>(term.grad[m]);
      }
    }
  } else {
    cost += static_cast<double>(term.grad[0] + term.grad[1] + term.grad[2]);
  }
}

// Adds a lane's sums for one simplex to the shared double sums and clears them.
__device__ __forceinline__ void flush_moments(double (&moment)[width], double* sums,
                                              int64_t simplex) {
  double* row = sums + simplex * width;
  for (int k = 0; k < width; ++k) {
    atomicAdd(row + k, moment[k]);
    moment[k] = 0;
  }
}

// One lane's summed cost goes to a slot of its own, as far as there are slots.
__device__ __forceinline__ void add_lane_cost(double cost, double* slots) {
  if (cost != 0) {
    atomicAdd(slots + (blockIdx.x * blockDim.x + threadIdx.x) % cost_slots, cost);
  }
}

// The K3 rows of simplex t, or 0 rows and a rejected cost for a skipped simplex (ADR 0018,
// decision 4): no separate pass over the status array and no wait before the traversal.
template <Real T>
__device__ __forceinline__ int64_t rows_or_reject(const SimplexSetupView<T, dim>& s,
                                                  const gpu::Extents<dim>& shape, int64_t t,
                                                  double& cost) {
  if (s.status[t] != SimplexStatus::ok) {
    cost = rejected;
    return 0;
  }
  return gpu::num_box_rows(gpu::clipped_box(gpu::load_record(s, t), shape));
}

// What a fused traversal reads and writes.
template <class Data>
struct FusedJob {
  using Input = typename Data::Input;
  SimplexSetupView<Input, dim> s;
  gpu::Extents<dim> shape;
  Data data;
  double* sums;  // (S, 4, 3), zeroed
  double* cost_slots;
  double* counts;  // num_counts entries, zeroed; read only when counting
};

// ---- F1: the cost inside the K3 row procedure ------------------------------------------------

// `voxel` adds every voxel's twelve products to the shared sums, `row` keeps them in registers
// until the end of the row.
enum class Flush { voxel, row };

// Rows for batch_rows_kernel (candidates.cu): K3 unchanged, with the voxel loop of raster_row
// replaced by the cost.
template <class Job, Solver Solve, Flush When>
struct FusedRows {
  using T = typename Job::Input;
  struct State {
    double cost;
  };
  Job job;

  __device__ int64_t num_simplices() const { return job.s.num_simplices; }
  __device__ int64_t num_rows(int64_t t, State& state) const {
    return rows_or_reject(job.s, job.shape, t, state.cost);
  }
  __device__ void row(int64_t t, int64_t row, State& state) const {
    RowWalk<T> walk;
    start_row<Solve>(gpu::load_record(job.s, t), job.shape, row, walk);
    LaneAlphas<T, 0> alpha;
    load_alphas<Excess::memory>(job.data, t, alpha);
    double moment[width] = {};
    bool pending = false;
    for (; walk.voxel < walk.end; next_voxel(walk)) {
      if (!job.data.selected(walk.voxel)) {
        continue;
      }
      add_voxel<Excess::memory>(job.data, walk, alpha, moment, state.cost);
      if constexpr (When == Flush::voxel) {
        flush_moments(moment, job.sums, t);
      } else {
        pending = true;
      }
    }
    if (pending) {
      flush_moments(moment, job.sums, t);
    }
  }
  __device__ void finish(const State& state) const { add_lane_cost(state.cost, job.cost_slots); }
};

// ---- F2: persistent lanes --------------------------------------------------------------------

// What a counting build of F2 reports, summed over lanes. A warp step is one execution of a
// code block by a warp, whatever the number of its lanes that take part: on the development
// GPU that is what costs time.
enum Count : int {
  count_rows,         // rows solved
  count_filled_rows,  // rows with an owned voxel
  count_owned,        // owned voxels visited
  count_selected,     // owned voxels the mask selects
  count_voxel_steps,  // warp steps of the voxel block
  count_row_steps,    // warp steps of the row block
  count_flushes,      // (lane, simplex) pairs flushed with twelve atomics
  count_claims,       // F2: row chunks claimed. F3: warp steps of pass 1
  num_counts
};

template <bool Counting>
struct LaneCounts {
  float value[Counting ? num_counts : 1] = {};

  __device__ __forceinline__ void add(Count which) {
    if constexpr (Counting) {
      value[which] += 1.0f;
    }
  }
  // One warp step shared among the lanes that take it.
  __device__ __forceinline__ void add_step(Count which) {
    if constexpr (Counting) {
      value[which] += 1.0f / static_cast<float>(__popc(__activemask()));
    }
  }
  __device__ __forceinline__ void store(double* counts) const {
    if constexpr (Counting) {
      for (int k = 0; k < num_counts; ++k) {
        atomicAdd(counts + k, static_cast<double>(value[k]));
      }
    }
  }
};

// K3's batches (ADR 0013) with a different inner loop. In K3 a lane solves a row and loops
// over its voxels, so a warp steps through the voxel code as often as its longest row needs
// and most lanes idle. Here every lane keeps a current row, and a warp runs the voxel block
// only when each of its lanes has a selected voxel or has run out of rows. The cheap part
// (solving rows, skipping voxels outside the mask) fills in between.
//
// A lane claims RowChunk consecutive rows of the batch at a time from a counter in shared
// memory, so lanes with short rows take more of them, and it keeps the twelve sums of its
// current simplex in registers. It adds them to the shared sums when it moves to another
// simplex: twelve atomics per (lane, simplex) pair instead of twelve per voxel.
//
// Nothing is written per voxel, so two simplices claiming one voxel cannot race (ADR 0014):
// both add their terms.
//
// Without Sync nothing makes the lanes of a warp meet at the voxel block, and they do not:
// the hardware runs it for whichever lanes arrive (7 of 32 on the real snapshot). With Sync a
// warp vote before the block makes every lane wait there for the slowest search.
template <class Job, Solver Solve, int Threads, int BatchSimplices, int RowChunk, bool Sync,
          bool Counting>
__global__ void fused_kernel(Job job, unsigned long long* next_simplex, int batch) {
  using T = typename Job::Input;
  __shared__ int64_t taken;
  __shared__ int64_t row_offsets[BatchSimplices + 1];
  __shared__ unsigned long long next_row;
  double moment[width] = {};
  double cost = 0;
  LaneCounts<Counting> counts;
  while (true) {
    if (threadIdx.x == 0) {
      taken = gpu::take(next_simplex, batch);
    }
    __syncthreads();
    const int64_t first = taken;
    if (first >= job.s.num_simplices) {
      break;
    }
    for (int j = threadIdx.x; j < batch; j += Threads) {
      const int64_t t = first + j;
      row_offsets[j] = t < job.s.num_simplices ? rows_or_reject(job.s, job.shape, t, cost) : 0;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      int64_t sum = 0;
      for (int j = 0; j < batch; ++j) {
        const int64_t count = row_offsets[j];
        row_offsets[j] = sum;
        sum += count;
      }
      row_offsets[batch] = sum;
      next_row = 0;
    }
    __syncthreads();
    const int64_t num_rows = row_offsets[batch];

    int64_t row = 0;  // the lane holds rows [row, row_end) of the batch
    int64_t row_end = 0;
    bool more = true;      // the batch may have unclaimed rows
    int64_t entry = 0;     // batch entry of `row`
    int64_t simplex = -1;  // the simplex of `moment` and `alpha`
    bool pending = false;  // `moment` holds terms
    LaneAlphas<T, 0> alpha;
    RowWalk<T> walk;
    walk.voxel = 0;
    walk.end = 0;
    while (true) {
      bool found = false;
      while (true) {
        if (walk.voxel < walk.end) {
          counts.add(count_owned);
          if (job.data.selected(walk.voxel)) {
            found = true;
            break;
          }
          next_voxel(walk);
          continue;
        }
        if (row == row_end) {
          if (!more) {
            break;
          }
          row =
              static_cast<int64_t>(atomicAdd(&next_row, static_cast<unsigned long long>(RowChunk)));
          if (row >= num_rows) {
            more = false;
            row_end = row;
            break;
          }
          counts.add(count_claims);
          row_end = gpu::min64(row + RowChunk, num_rows);
          entry = gpu::simplex_of_row(row_offsets, batch, row);
        } else {
          while (row >= row_offsets[entry + 1]) {
            ++entry;
          }
        }
        const int64_t t = first + entry;
        if (t != simplex) {
          if (pending) {
            counts.add(count_flushes);
            flush_moments(moment, job.sums, simplex);
            pending = false;
          }
          simplex = t;
          load_alphas<Excess::memory>(job.data, t, alpha);
        }
        counts.add(count_rows);
        counts.add_step(count_row_steps);
        start_row<Solve>(gpu::load_record(job.s, t), job.shape, row - row_offsets[entry], walk);
        if (walk.voxel < walk.end) {
          counts.add(count_filled_rows);
        }
        ++row;
      }
      if constexpr (Sync) {
        if (__ballot_sync(gpu::full_warp, found) == 0) {
          break;
        }
      } else if (!found) {
        break;
      }
      if (found) {
        counts.add(count_selected);
        counts.add_step(count_voxel_steps);
        add_voxel<Excess::memory>(job.data, walk, alpha, moment, cost);
        pending = true;
        next_voxel(walk);
      }
    }
    if (pending) {
      counts.add(count_flushes);
      flush_moments(moment, job.sums, simplex);
    }
    __syncthreads();  // every lane is done with the shared scan before the next batch
  }
  add_lane_cost(cost, job.cost_slots);
  counts.store(job.counts);
}

// ---- F3: rows first, then voxels in equal shares ------------------------------------------------

// Ablations of F3, cumulative: pass 1 only, pass 2 without the voxel term, with the loads and
// the contraction, with the term but no moments, everything.
enum class Part { rows, walk, loads, cost, all };

// Points the walk at index `first` of box row `row`, which the simplex owns.
template <Real T>
__device__ __forceinline__ void start_row_at(const SimplexRecord<T, dim>& rec,
                                             const gpu::Extents<dim>& shape, int64_t row,
                                             int64_t first, RowWalk<T>& walk) {
  int64_t x[dim];
  gpu::box_row_indices(gpu::clipped_box(rec, shape), row, x);
  x[dim - 1] = first;
  walk.voxel = gpu::voxel_index(shape, x);
  const tetvox::PlaneValues<dim> planes = tetvox::plane_values(rec, x);
  for (std::size_t m = 0; m < dim; ++m) {
    walk.plane[m] = planes.t[m + 1];
    walk.step[m] = rec.normal[m + 1][dim - 1];
    walk.fraction[m] = rec.fraction[m + 1];
  }
  walk.scale = rec.bary_scale;
}

// K3's batches (ADR 0013), each handled in rounds of at most Threads * RowsPerLane rows, and
// every round in two passes that each keep the warps full:
//   1. rows: every lane solves an equal run of consecutive rows and stores, per row, its
//      first selected voxel and the number of selected voxels (shared memory);
//   2. voxels: the round's selected voxels are numbered in row order and dealt in equal
//      consecutive shares, so every lane runs the voxel block the same number of times. A
//      warp barrier before the block makes the lanes meet there.
// A lane's share runs through consecutive rows, so it stays on one simplex for a while: it
// keeps that simplex's twelve sums in registers and adds them to the shared sums when it
// moves on, as F2 does.
//
// Nothing is written per voxel, so two simplices claiming one voxel cannot race (ADR 0014):
// both add their terms.
//
// The spans take most of the block's shared memory, which the hardware takes from the L1 cache
// of the multiprocessor in coarse steps. With 32-bit spans the likelihoods and alphas no longer
// fit in what is left (docs/knowledge/samseg-data-term-benchmark.md, Phase 5A.1), hence the
// choice of Span. Padding adds shared memory that nothing needs, for that ablation.
// Precondition: an index along a grid row and the length of a row fit in Span.
template <class Job, Solver Solve, int Threads, int BatchSimplices, int RowsPerLane, int Held,
          Excess Beyond, class Span, int Padding, bool Counting, Part Parts>
__global__ void queued_kernel(Job job, unsigned long long* next_simplex, int batch) {
  using T = typename Job::Input;
  constexpr int capacity = Threads * RowsPerLane;
  __shared__ int64_t taken;
  __shared__ int64_t row_offsets[BatchSimplices + 1];
  __shared__ Span span_first[capacity];  // last-axis index of the row's first selected voxel
  __shared__ Span span_count[capacity];  // the row's selected voxels
  __shared__ int64_t lane_offsets[Threads + 1];  // selected voxels before each lane's rows
  if constexpr (Padding > 0) {
    __shared__ char padding[Padding];
    padding[threadIdx.x] = static_cast<char>(batch);
    if (padding[(threadIdx.x + 1) % Padding] != 0 && batch < 0) {  // never true
      return;
    }
  }
  double moment[width] = {};
  double cost = 0;
  int64_t simplex = -1;  // the simplex of `moment` and `alpha`
  bool pending = false;  // `moment` holds terms
  LaneAlphas<T, Held> alpha;
  LaneCounts<Counting> counts;
  while (true) {
    if (threadIdx.x == 0) {
      taken = gpu::take(next_simplex, batch);
    }
    __syncthreads();
    const int64_t first = taken;
    if (first >= job.s.num_simplices) {
      break;
    }
    for (int j = threadIdx.x; j < batch; j += Threads) {
      const int64_t t = first + j;
      row_offsets[j] = t < job.s.num_simplices ? rows_or_reject(job.s, job.shape, t, cost) : 0;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      int64_t sum = 0;
      for (int j = 0; j < batch; ++j) {
        const int64_t count = row_offsets[j];
        row_offsets[j] = sum;
        sum += count;
      }
      row_offsets[batch] = sum;
    }
    __syncthreads();
    const int64_t num_rows = row_offsets[batch];

    for (int64_t round = 0; round < num_rows; round += capacity) {
      const int64_t round_rows = gpu::min64(capacity, num_rows - round);
      const int64_t run = (round_rows + Threads - 1) / Threads;  // rows per lane

      // Pass 1: this lane's run of consecutive rows. (Dealing the rows as K3 does, so that
      // the record loads of a warp coincide, was 6 % slower: it needs a search per row and a
      // second pass over the counts.)
      int64_t selected = 0;
      const int64_t run_end = gpu::min64((threadIdx.x + 1) * run, round_rows);
      int64_t entry = 0;  // batch entry of the row at hand
      for (int64_t k = threadIdx.x * run; k < run_end; ++k) {
        const int64_t row = round + k;
        if (k == threadIdx.x * run) {
          entry = gpu::simplex_of_row(row_offsets, batch, row);
        }
        while (row >= row_offsets[entry + 1]) {
          ++entry;
        }
        const SimplexRecord<T, dim> rec = gpu::load_record(job.s, first + entry);
        int64_t x[dim];
        gpu::box_row_indices(gpu::clipped_box(rec, job.shape), row - row_offsets[entry], x);
        const tetvox::RowSpan span = solve_row<Solve>(rec, x, job.shape[dim - 1]);
        int64_t first_selected = span.first;
        int64_t count = gpu::max64(span.last - span.first + 1, 0);
        counts.add(count_rows);
        counts.add_step(count_claims);
        if constexpr (Counting) {
          counts.value[count_owned] += static_cast<float>(count);
        }
        if (job.data.mask != nullptr) {
          const int64_t row_start = gpu::voxel_index(job.shape, x);
          count = 0;
          for (int64_t i = span.last; i >= span.first; --i) {
            if (job.data.mask[row_start + i] != 0) {
              first_selected = i;
              ++count;
            }
          }
        }
        span_first[k] = static_cast<Span>(first_selected);
        span_count[k] = static_cast<Span>(count);
        selected += count;
        if (count > 0) {
          counts.add(count_filled_rows);
        }
      }
      lane_offsets[threadIdx.x] = selected;
      __syncthreads();
      if (threadIdx.x == 0) {
        int64_t sum = 0;
        for (int lane = 0; lane < Threads; ++lane) {
          const int64_t count = lane_offsets[lane];
          lane_offsets[lane] = sum;
          sum += count;
        }
        lane_offsets[Threads] = sum;
      }
      __syncthreads();

      // Pass 2: this lane's share [begin, begin + share) of the round's selected voxels.
      const int64_t total = lane_offsets[Threads];
      const int64_t begin = total * threadIdx.x / Threads;
      const int64_t share = total * (threadIdx.x + 1) / Threads - begin;
      const int64_t steps = Parts == Part::rows ? 0 : (total + Threads - 1) / Threads;
      int64_t k = 0;     // the row of the walk
      int64_t left = 0;  // selected voxels of row k at or after the walk
      int64_t skip = 0;  // selected voxels of row k before the share
      RowWalk<T> walk;
      if (share > 0) {
        // The run that holds voxel `begin`: the last one starting at or before it.
        int low = 0;
        int high = Threads;
        while (high - low > 1) {
          const int mid = (low + high) / 2;
          if (lane_offsets[mid] <= begin) {
            low = mid;
          } else {
            high = mid;
          }
        }
        k = low * run;
        skip = begin - lane_offsets[low];
        while (skip >= span_count[k]) {
          skip -= span_count[k];
          ++k;
        }
        entry = gpu::simplex_of_row(row_offsets, batch, round + k);
        --k;  // the first step starts row k + 1
      }
      for (int64_t step = 0; step < steps; ++step) {
        const bool work = step < share;
        if (work) {
          if (left == 0) {
            do {
              ++k;
            } while (span_count[k] == 0);
            const int64_t row = round + k;
            while (row >= row_offsets[entry + 1]) {
              ++entry;
            }
            const int64_t t = first + entry;
            if (t != simplex) {
              if (pending) {
                counts.add(count_flushes);
                flush_moments(moment, job.sums, simplex);
                pending = false;
              }
              simplex = t;
              load_alphas<Beyond>(job.data, t, alpha);
            }
            counts.add_step(count_row_steps);
            start_row_at(gpu::load_record(job.s, t), job.shape, row - row_offsets[entry],
                         span_first[k], walk);
            left = span_count[k];
            for (; skip > 0; next_voxel(walk)) {
              if (job.data.selected(walk.voxel)) {
                --skip;
                --left;
              }
            }
          }
          while (!job.data.selected(walk.voxel)) {
            next_voxel(walk);
          }
        }
        __syncwarp();
        if (work) {
          counts.add(count_selected);
          if constexpr (Parts == Part::all) {
            add_voxel<Beyond>(job.data, walk, alpha, moment, cost);
            counts.add_step(count_voxel_steps);
            pending = true;
          } else if constexpr (Parts == Part::cost) {
            double unused[width] = {};
            add_voxel<Beyond, false>(job.data, walk, alpha, unused, cost);
          } else if constexpr (Parts == Part::loads) {
            T l[corners];
            lane_likelihoods<Beyond>(job.data, walk.voxel, alpha, l);
            cost += static_cast<double>(l[0] + l[1] + l[2] + l[3]);
          } else {
            cost += static_cast<double>(walk.plane[0] ^ walk.plane[1] ^ walk.plane[2]);
          }
          --left;
          next_voxel(walk);
        }
      }
      __syncthreads();  // every lane is done with the round's rows before the next pass 1
    }
  }
  if (pending) {
    counts.add(count_flushes);
    flush_moments(moment, job.sums, simplex);
  }
  add_lane_cost(cost, job.cost_slots);
  counts.store(job.counts);
}

// ---- M: a raster that skips voxels outside the mask ------------------------------------------

// Rows for batch_rows_kernel: rasterize, storing the id and pi_1..pi_D only at selected
// voxels (every owned voxel with Masked false).
template <Real T, Solver Solve, bool Masked>
struct MaskedRasterRows {
  struct State {};
  gpu::RasterJob<T, dim> job;
  const uint8_t* mask;

  __device__ int64_t num_simplices() const { return job.s.num_simplices; }
  __device__ int64_t num_rows(int64_t t, State&) const { return gpu::num_rows_of(job, t); }
  __device__ void row(int64_t t, int64_t row, State&) const {
    RowWalk<T> walk;
    start_row<Solve>(gpu::load_record(job.s, t), job.shape, row, walk);
    for (; walk.voxel < walk.end; next_voxel(walk)) {
      if constexpr (Masked) {
        if (mask != nullptr && mask[walk.voxel] == 0) {
          continue;
        }
      }
      job.simplex_id[walk.voxel] = static_cast<int32_t>(t);
      T stored[dim];
      stored_weights(walk, stored);
      for (std::size_t m = 0; m < dim; ++m) {
        job.bary[walk.voxel * static_cast<int64_t>(dim) + static_cast<int64_t>(m)] = stored[m];
      }
    }
  }
  __device__ void finish(const State&) const {}
};

}  // namespace candidates
