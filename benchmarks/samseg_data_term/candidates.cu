// Phase 5A and 5A.1 candidates for CUDA accumulate_samseg (ADR 0018, brief I5). Every candidate is
// a complete operation: skipped simplices, the data term, moments (S, 4, 3) in T and the cost as a
// host double with the evidence test. setup_simplices and vertex_grad are the public ops, called by
// the driver (bench_candidates.py). Benchmark code, not library code.
//
// Build: see build.sh.
#include "candidates_common.cuh"
#include "fused.cuh"

namespace candidates {
namespace {

// ---- K3 with a caller-supplied row procedure ------------------------------------------------

// simplex_batches_kernel of the library (k3_launchers.cuh) with the row procedure and a
// per-thread state taken from Rows:
//   State                       per-thread accumulators, value-initialised
//   num_rows(t, state)          K3 rows of simplex t
//   row(t, row, state)          one box row
//   finish(state)               once per thread, every thread of the block
template <class Rows, int Threads, int BatchSimplices>
__global__ void batch_rows_kernel(Rows rows, unsigned long long* next_simplex, int batch) {
  __shared__ int64_t taken;
  __shared__ int64_t row_offsets[BatchSimplices + 1];
  typename Rows::State state{};
  while (true) {
    if (threadIdx.x == 0) {
      taken = gpu::take(next_simplex, batch);
    }
    __syncthreads();
    const int64_t first = taken;
    if (first >= rows.num_simplices()) {
      break;
    }
    for (int j = threadIdx.x; j < batch; j += Threads) {
      const int64_t t = first + j;
      row_offsets[j] = t < rows.num_simplices() ? rows.num_rows(t, state) : 0;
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
    for (int64_t r = threadIdx.x; r < num_rows; r += Threads) {
      const int64_t j = gpu::simplex_of_row(row_offsets, batch, r);
      rows.row(first + j, r - row_offsets[j], state);
    }
    __syncthreads();
  }
  rows.finish(state);
}

template <class Rows, int Threads = gpu::batch_threads, int BatchSimplices = gpu::batch_simplices>
void launch_rows(const Rows& rows, int64_t num_simplices, cudaStream_t stream) {
  const int64_t capacity =
      gpu::resident_blocks(batch_rows_kernel<Rows, Threads, BatchSimplices>, Threads);
  const int batch = static_cast<int>(gpu::max64(
      1, gpu::min64(BatchSimplices, num_simplices / (capacity * gpu::min_batches_per_block))));
  const int64_t batches = (num_simplices + batch - 1) / batch;
  const auto blocks = static_cast<unsigned int>(gpu::min64(capacity, batches));
  const gpu::WorkCounter next_simplex(stream);
  batch_rows_kernel<Rows, Threads, BatchSimplices>
      <<<blocks, Threads, 0, stream>>>(rows, next_simplex.get(), batch);
  gpu::check(cudaGetLastError());
}

// ---- R: the shipped rasterize into temporaries, then one thread per voxel ------------------

// How the voxel kernel handles its twelve products. `atomics` is the candidate. The other two
// are ablations: `sink` keeps the products without storing them, `none` drops them.
enum class Scatter { atomics, sink, none };

// One voxel of a stored raster: the reduced kernel of the first experiment with the CPU
// formula, the evidence test and a double cost reduction.
template <Real T, Real Z, ChannelLayout Layout, Scatter Mode, bool Channels>
struct ReducedVoxel {
  const int32_t* simplex_id;
  const T* bary;
  CostData<T, Z, Layout> data;
  int64_t num_voxels;
  double* sums;  // (S, 4, 3), zeroed
  double* cost_slots;

  __device__ void operator()(int64_t i) const {
    double cost = 0;
    if (i < num_voxels) {
      const int64_t owner = simplex_id[i];
      if (owner >= 0 && data.selected(i)) {
        const T* alpha[corners];
        alpha_rows(data, owner, alpha);
        T l[corners] = {};
        add_classes(data, i, alpha, 0, Channels ? data.num_channels : 1, l);
        const auto weights = tetvox::reconstruct_barycentrics<T, dim>(bary + i * dim);
        const VoxelTerm<Z> term = voxel_term(l, weights, data.floor);
        cost = term.cost;
        if constexpr (Mode != Scatter::none) {
          double* row = sums + owner * width;
          long long sink = 0;
          for (int j = 0; j < corners; ++j) {
            for (std::size_t m = 0; m < dim; ++m) {
              const double product =
                  static_cast<double>(weights.pi[j]) * static_cast<double>(term.grad[m]);
              if constexpr (Mode == Scatter::atomics) {
                atomicAdd(row + j * dim + m, product);
              } else {
                sink ^= __double_as_longlong(product);
              }
            }
          }
          // Never true in practice. It keeps the products alive in the ablation.
          if (sink == 0x7ff8dead0000beefLL) {
            cost += 1;
          }
        }
      }
    }
    add_warp_cost(cost, cost_slots);
  }
};

// The shipped rasterize: it clears both outputs first.
struct ShippedRaster {
  template <Real T>
  static void run(const SamsegCall& call, int32_t* simplex_id, T* bary, cudaStream_t stream) {
    gpu::raster<gpu::Launcher, true, T, dim>(setup_of<T>(call), shape_of(call), simplex_id, bary,
                                             stream);
  }
};

// K3 with the row procedure of fused.cuh. Only the ids are cleared: the voxel kernel reads
// weights where it finds an owner.
template <Solver Solve, bool Masked>
struct RowRaster {
  template <Real T>
  static void run(const SamsegCall& call, int32_t* simplex_id, T* bary, cudaStream_t stream) {
    gpu::fill_bytes(simplex_id, voxels_of(call), gpu::minus_one_byte, stream);
    const gpu::RasterJob<T, dim> job{setup_of<T>(call), gpu::to_extents(shape_of(call)), simplex_id,
                                     bary};
    launch_rows(MaskedRasterRows<T, Solve, Masked>{job, call.mask}, call.num_simplices, stream);
  }
};

// R and M: a raster into temporaries, then one thread per voxel. Skipped simplices are
// rejected before the raster launches: a folded trial can make two simplices claim one voxel,
// and K3's ordinary stores would then race (ADR 0014).
template <Real T, Real Z, ChannelLayout Layout = ChannelLayout::last, class Raster = ShippedRaster,
          Scatter Mode = Scatter::atomics, bool Channels = true, bool CheckSkipped = true>
double accumulate_raster(const SamsegCall& call, StageTimes* times) {
  const auto stream = static_cast<cudaStream_t>(call.stream);
  T* const moments = static_cast<T*>(call.moments);
  const int64_t size = call.num_simplices * width;
  const int64_t voxels = voxels_of(call);
  Stages stages(times, stream);
  if constexpr (CheckSkipped) {
    if (any_skipped(call, stream)) {
      return finish<T>(rejected, call, stream);
    }
  }
  stages.mark();
  const gpu::Temporary<int32_t> simplex_id(voxels, stream);
  const gpu::Temporary<T> bary(voxels * static_cast<int64_t>(dim), stream);
  stages.mark();
  Raster::run(call, simplex_id.get(), bary.get(), stream);
  stages.mark();
  const DoubleSums<T> sums(moments, size, stream);
  const CostSlots cost(stream);
  stages.mark();
  gpu::for_each_thread(voxels,
                       ReducedVoxel<T, Z, Layout, Mode, Channels>{simplex_id.get(), bary.get(),
                                                                  CostData<T, Z, Layout>(call),
                                                                  voxels, sums.get(), cost.get()},
                       stream);
  stages.mark();
  sums.narrow();
  stages.mark();
  const double total = cost.read();
  stages.mark();
  return finish<T>(total, call, stream);
}

// ---- F: the cost inside the traversal --------------------------------------------------------

template <class Data>
FusedJob<Data> fused_job(const SamsegCall& call, double* sums, double* cost_slots, double* counts) {
  return {setup_of<typename Data::Input>(call),
          gpu::to_extents(shape_of(call)),
          Data(call),
          sums,
          cost_slots,
          counts};
}

// F1: K3 with the cost as its row procedure.
template <Solver Solve, Flush When>
struct RowFusion {
  template <class Job>
  static void launch(const Job& job, cudaStream_t stream) {
    launch_rows(FusedRows<Job, Solve, When>{job}, job.s.num_simplices, stream);
  }
};

// The launch of K3 (ADR 0013) for a kernel with its signature.
template <class Job>
void launch_batches(void (*kernel)(Job, unsigned long long*, int), int threads, int batch_simplices,
                    const Job& job, cudaStream_t stream) {
  const int64_t capacity = gpu::resident_blocks(kernel, threads);
  const int batch = static_cast<int>(gpu::max64(
      1,
      gpu::min64(batch_simplices, job.s.num_simplices / (capacity * gpu::min_batches_per_block))));
  const int64_t batches = (job.s.num_simplices + batch - 1) / batch;
  const auto blocks = static_cast<unsigned int>(gpu::min64(capacity, batches));
  const gpu::WorkCounter next_simplex(stream);
  kernel<<<blocks, threads, 0, stream>>>(job, next_simplex.get(), batch);
  gpu::check(cudaGetLastError());
}

// F2: persistent lanes.
template <Solver Solve, int Threads, int BatchSimplices, int RowChunk, bool Sync,
          bool Counting = false>
struct LaneFusion {
  template <class Job>
  static void launch(const Job& job, cudaStream_t stream) {
    launch_batches(fused_kernel<Job, Solve, Threads, BatchSimplices, RowChunk, Sync, Counting>,
                   Threads, BatchSimplices, job, stream);
  }
};

// The tunable sizes of F3 as measured on the real snapshot: K3's block and batch (ADR 0013)
// and the rows a lane solves per round (8 was as fast, 32 slower).
inline constexpr int queue_threads = 128;
inline constexpr int queue_batch = 64;
inline constexpr int queue_rows_per_lane = 16;

// Registers, bytes of local memory (stack and spills) and of shared memory per block, and
// blocks a multiprocessor keeps resident.
inline constexpr int num_resources = 4;

template <class Kernel>
void kernel_resources(Kernel kernel, int threads, double* out) {
  cudaFuncAttributes attributes{};
  gpu::check(cudaFuncGetAttributes(&attributes, kernel));
  int blocks = 0;
  gpu::check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, threads, 0));
  out[0] = attributes.numRegs;
  out[1] = static_cast<double>(attributes.localSizeBytes);
  out[2] = static_cast<double>(attributes.sharedSizeBytes);
  out[3] = blocks;
}

// F3: rows first, then voxels in equal shares.
template <Solver Solve, int Threads, int BatchSimplices, int RowsPerLane, int Held,
          Excess Beyond = Excess::branch, class Span = int32_t, int Padding = 0,
          bool Counting = false, Part Parts = Part::all>
struct QueueFusion {
  template <class Job>
  static void launch(const Job& job, cudaStream_t stream) {
    launch_batches(queued_kernel<Job, Solve, Threads, BatchSimplices, RowsPerLane, Held, Beyond,
                                 Span, Padding, Counting, Parts>,
                   Threads, BatchSimplices, job, stream);
  }
  template <class Job>
  static void resources(double* out) {
    kernel_resources(queued_kernel<Job, Solve, Threads, BatchSimplices, RowsPerLane, Held, Beyond,
                                   Span, Padding, Counting, Parts>,
                     Threads, out);
  }
};

// F3 with the measured sizes: which alphas a lane holds and how it stores the row spans.
template <int Held, Excess Beyond, class Span = int32_t, int Padding = 0>
using HeldFusion = QueueFusion<Solver::fast, queue_threads, queue_batch, queue_rows_per_lane, Held,
                               Beyond, Span, Padding>;

// 32-bit spans, for every grid.
template <int Held, Excess Beyond>
struct LongSpans : HeldFusion<Held, Beyond> {};

// 16-bit spans, or 32-bit ones on a grid whose rows are too long for them.
template <int Held, Excess Beyond>
struct ShortSpans {
  template <class Job>
  static void launch(const Job& job, cudaStream_t stream) {
    if (job.shape[dim - 1] <= UINT16_MAX) {
      HeldFusion<Held, Beyond, uint16_t>::launch(job, stream);
    } else {
      HeldFusion<Held, Beyond>::launch(job, stream);
    }
  }
  template <class Job>
  static void resources(double* out) {
    HeldFusion<Held, Beyond, uint16_t>::template resources<Job>(out);
  }
};

// F3 with a kernel chosen at launch: up to Held classes one that holds every alpha, beyond
// that one that holds none. Neither has the other's code or registers.
template <int Held, template <int, Excess> class Spans>
struct SelectedFusion {
  template <class Job>
  static void launch(const Job& job, cudaStream_t stream) {
    if (job.data.num_channels <= Held) {
      Spans<Held, Excess::none>::launch(job, stream);
    } else {
      Spans<0, Excess::memory>::launch(job, stream);
    }
  }
  template <class Job>
  static void resources(double* out) {
    Spans<Held, Excess::none>::template resources<Job>(out);
  }
};

// F: F3 while a lane can hold the alpha rows, F1 with per-row sums for more classes.
struct ClassFusion {
  template <class Job>
  static void launch(const Job& job, cudaStream_t stream) {
    if (job.data.num_channels <= held_channels) {
      HeldFusion<held_channels, Excess::branch>::launch(job, stream);
    } else {
      RowFusion<Solver::fast, Flush::row>::launch(job, stream);
    }
  }
};

// A fused candidate: one traversal that leaves double sums and the cost slots. It also runs on
// an empty grid, where every simplex has no rows, because counting the rows is what detects a
// skipped simplex. `counts` receives num_counts values from a counting build.
template <Real T, Real Z, ChannelLayout Layout, class Fusion, Reads Read = Reads::all>
double accumulate_fused(const SamsegCall& call, StageTimes* times, double* counts = nullptr) {
  const auto stream = static_cast<cudaStream_t>(call.stream);
  Stages stages(times, stream);
  const DoubleSums<T> sums(static_cast<T*>(call.moments), call.num_simplices * width, stream);
  const CostSlots cost(stream);
  const gpu::Temporary<double> device_counts(num_counts, stream);
  gpu::fill_bytes(device_counts.get(), num_counts, gpu::zero_byte, stream);
  stages.mark();
  if (call.num_simplices > 0) {
    Fusion::launch(
        fused_job<CostData<T, Z, Layout, Read>>(call, sums.get(), cost.get(), device_counts.get()),
        stream);
  }
  stages.mark();
  sums.narrow();
  stages.mark();
  const double total = cost.read();
  stages.mark();
  if (counts != nullptr) {
    gpu::check(cudaMemcpy(counts, device_counts.get(), num_counts * sizeof(double),
                          cudaMemcpyDeviceToHost));
  }
  return finish<T>(total, call, stream);
}

// Ablations of the K3 traversal, cumulative up to `weights`: row counts and scan only, the row
// solve, the id stores (locate) and the weights (rasterize). `fast_solve` is `solve` with
// fast_row_span.
enum class Traversal { counts, search, load, indices, solve, ids, weights, fast_solve };

template <Real T, Traversal Stage>
struct TraversalRows {
  struct State {
    int64_t owned;
  };
  gpu::RasterJob<T, dim> job;
  unsigned long long* total_owned;

  __device__ int64_t num_simplices() const { return job.s.num_simplices; }
  __device__ int64_t num_rows(int64_t t, State&) const { return gpu::num_rows_of(job, t); }
  __device__ void row(int64_t t, int64_t row, State& state) const {
    if constexpr (Stage == Traversal::counts) {
      return;
    } else if constexpr (Stage == Traversal::search) {
      state.owned += t + row;
    } else if constexpr (Stage == Traversal::load) {
      const SimplexRecord<T, dim> rec = gpu::load_record(job.s, t);
      int64_t sum = rec.box_lo[0] ^ rec.box_hi[0] ^ rec.box_lo[1] ^ rec.box_hi[1] ^ rec.box_lo[2] ^
                    rec.box_hi[2] ^ row;
      for (int j = 0; j < corners; ++j) {
        sum ^= rec.offset[j] ^ rec.normal[j][0] ^ rec.normal[j][1] ^ rec.normal[j][2];
      }
      state.owned += sum;
    } else if constexpr (Stage == Traversal::indices) {
      const SimplexRecord<T, dim> rec = gpu::load_record(job.s, t);
      int64_t x[dim];
      gpu::box_row_indices(gpu::clipped_box(rec, job.shape), row, x);
      int64_t sum = x[0] ^ x[1];
      for (int j = 0; j < corners; ++j) {
        sum ^= rec.offset[j] ^ rec.normal[j][0] ^ rec.normal[j][1] ^ rec.normal[j][2];
      }
      state.owned += sum;
    } else if constexpr (Stage == Traversal::solve || Stage == Traversal::fast_solve) {
      const SimplexRecord<T, dim> rec = gpu::load_record(job.s, t);
      int64_t x[dim];
      gpu::box_row_indices(gpu::clipped_box(rec, job.shape), row, x);
      constexpr Solver solver = Stage == Traversal::solve ? Solver::exact : Solver::fast;
      const tetvox::RowSpan span = solve_row<solver>(rec, x, job.shape[dim - 1]);
      state.owned += gpu::max64(span.last - span.first + 1, 0);
    } else {
      gpu::raster_row<Stage == Traversal::weights>(job, t, row);
    }
  }
  __device__ void finish(const State& state) const {
    if (state.owned != 0) {
      atomicAdd(total_owned, static_cast<unsigned long long>(state.owned));
    }
  }
};

// Counts what the fast path gets wrong on a mesh: rows whose span differs from row_span's
// (two empty spans are equal) and owned voxels whose walked weights differ in a bit from
// tetvox::barycentric.
struct CompareRows {
  using T = float;
  struct State {
    int64_t owned;  // mismatches
  };
  gpu::RasterJob<T, dim> job;
  unsigned long long* total_owned;

  __device__ int64_t num_simplices() const { return job.s.num_simplices; }
  __device__ int64_t num_rows(int64_t t, State&) const { return gpu::num_rows_of(job, t); }
  __device__ void row(int64_t t, int64_t row, State& state) const {
    const SimplexRecord<T, dim> rec = gpu::load_record(job.s, t);
    int64_t x[dim];
    gpu::box_row_indices(gpu::clipped_box(rec, job.shape), row, x);
    const tetvox::RowSpan exact = tetvox::row_span(rec, x, job.shape[dim - 1]);
    const tetvox::RowSpan fast = solve_row<Solver::fast>(rec, x, job.shape[dim - 1]);
    const bool empty = exact.first > exact.last;
    if (empty != (fast.first > fast.last) ||
        (!empty && (exact.first != fast.first || exact.last != fast.last))) {
      ++state.owned;
    }
    RowWalk<T> walk;
    start_row<Solver::exact>(rec, job.shape, row, walk);
    for (int64_t i = exact.first; i <= exact.last; ++i, next_voxel(walk)) {
      x[dim - 1] = i;
      const Barycentrics<T, dim> reference = tetvox::barycentric(rec, tetvox::plane_values(rec, x));
      T stored[dim];
      stored_weights(walk, stored);
      for (std::size_t m = 0; m < dim; ++m) {
        // Bits, not values: a NaN must not pass.
        if (__float_as_uint(stored[m]) != __float_as_uint(reference.pi[m + 1])) {
          ++state.owned;
        }
      }
    }
  }
  __device__ void finish(const State& state) const {
    if (state.owned != 0) {
      atomicAdd(total_owned, static_cast<unsigned long long>(state.owned));
    }
  }
};

template <Real T, class Rows>
int64_t count_over_rows(const SamsegCall& call, int32_t* simplex_id, T* bary) {
  const auto stream = static_cast<cudaStream_t>(call.stream);
  const gpu::Temporary<unsigned long long> owned(1, stream);
  gpu::fill_bytes(owned.get(), 1, gpu::zero_byte, stream);
  const gpu::RasterJob<T, dim> job{setup_of<T>(call), gpu::to_extents(shape_of(call)), simplex_id,
                                   bary};
  launch_rows(Rows{job, owned.get()}, call.num_simplices, stream);
  return static_cast<int64_t>(gpu::read_back(owned.get(), stream));
}

template <class Call>
double guarded(const Call& call) {
  try {
    return call();
  } catch (const std::exception& error) {
    std::fprintf(stderr, "candidate failed: %s\n", error.what());
    return std::numeric_limits<double>::quiet_NaN();
  }
}

}  // namespace
}  // namespace candidates

using candidates::ChannelLayout;
using candidates::Excess;
using candidates::Flush;
using candidates::HeldFusion;
using candidates::LaneFusion;
using candidates::LongSpans;
using candidates::Part;
using candidates::QueueFusion;
using candidates::Reads;
using candidates::RowFusion;
using candidates::RowRaster;
using candidates::SamsegCall;
using candidates::Scatter;
using candidates::SelectedFusion;
using candidates::ShippedRaster;
using candidates::ShortSpans;
using candidates::Solver;
using candidates::StageTimes;
using candidates::Traversal;

// ---- C entry points (ctypes) ----------------------------------------------------------------

inline constexpr ChannelLayout last = ChannelLayout::last;
inline constexpr ChannelLayout first = ChannelLayout::first;

#define CANDIDATE(NAME, ...)                                                           \
  extern "C" double candidate_##NAME(const SamsegCall* call, StageTimes* times) {      \
    return candidates::guarded([&] { return candidates::__VA_ARGS__(*call, times); }); \
  }

// R: the baseline. Per-voxel arithmetic in float, mixture in float (R) or double (R_zd).
CANDIDATE(R, accumulate_raster<float, float>)
CANDIDATE(R_zd, accumulate_raster<float, double>)
CANDIDATE(R_f64, accumulate_raster<double, double>)
// Ablations of R, not valid operations.
CANDIDATE(R_no_skip_check,
          accumulate_raster<float, float, last, ShippedRaster, Scatter::atomics, true, false>)
CANDIDATE(R_sink, accumulate_raster<float, float, last, ShippedRaster, Scatter::sink>)
CANDIDATE(R_no_products, accumulate_raster<float, float, last, ShippedRaster, Scatter::none>)
CANDIDATE(R_one_channel,
          accumulate_raster<float, float, last, ShippedRaster, Scatter::atomics, false>)
CANDIDATE(R_one_channel_sink,
          accumulate_raster<float, float, last, ShippedRaster, Scatter::sink, false>)
// R with the fast row solver and no clearing of the weights.
CANDIDATE(R_fast, accumulate_raster<float, float, last, RowRaster<Solver::fast, false>>)
// M: the raster skips voxels outside the mask.
CANDIDATE(M, accumulate_raster<float, float, last, RowRaster<Solver::exact, true>>)
CANDIDATE(M_fast, accumulate_raster<float, float, last, RowRaster<Solver::fast, true>>)
// Likelihoods (C, X, Y, Z).
CANDIDATE(R_first, accumulate_raster<float, float, first>)
CANDIDATE(R_fast_first, accumulate_raster<float, float, first, RowRaster<Solver::fast, false>>)

// F1: the cost as K3's row procedure.
CANDIDATE(F1, accumulate_fused<float, float, last, RowFusion<Solver::exact, Flush::voxel>>)
CANDIDATE(F1_fast, accumulate_fused<float, float, last, RowFusion<Solver::fast, Flush::voxel>>)
CANDIDATE(F1_row, accumulate_fused<float, float, last, RowFusion<Solver::fast, Flush::row>>)
CANDIDATE(F1_row_first, accumulate_fused<float, float, first, RowFusion<Solver::fast, Flush::row>>)

// F2: persistent lanes without and with the warp vote (128 threads, 64 simplices per batch;
// the name gives the rows per claim).
#define F2_CANDIDATE(NAME, CHUNK, SYNC) \
  CANDIDATE(NAME,                       \
            accumulate_fused<float, float, last, LaneFusion<Solver::fast, 128, 64, CHUNK, SYNC>>)

F2_CANDIDATE(F2, 4, false)
F2_CANDIDATE(F2_sync, 4, true)
F2_CANDIDATE(F2_sync_c1, 1, true)
F2_CANDIDATE(F2_sync_c16, 16, true)

// F3: rows first, then voxels in equal shares. The name gives threads per block, simplices
// per batch and rows per lane and round where they differ from 128, 64 and 16.
#define F3_CANDIDATE(NAME, T, Z, SOLVE, THREADS, BATCH, ROWS, HELD) \
  CANDIDATE(NAME, accumulate_fused<T, Z, last, QueueFusion<SOLVE, THREADS, BATCH, ROWS, HELD>>)

F3_CANDIDATE(F3_exact, float, float, Solver::exact, 128, 64, 16, 8)
F3_CANDIDATE(F3_zd, float, double, Solver::fast, 128, 64, 16, 8)
// Other sizes of F3: rows per lane and round, simplices per batch, threads per block.
F3_CANDIDATE(F3_r8, float, float, Solver::fast, 128, 64, 8, 8)
F3_CANDIDATE(F3_r32, float, float, Solver::fast, 128, 64, 32, 8)
F3_CANDIDATE(F3_b128, float, float, Solver::fast, 128, 128, 16, 8)
F3_CANDIDATE(F3_b256, float, float, Solver::fast, 128, 256, 16, 8)
F3_CANDIDATE(F3_t64, float, float, Solver::fast, 64, 64, 16, 8)
F3_CANDIDATE(F3_t256, float, float, Solver::fast, 256, 64, 16, 8)
// Ablations of F3, not valid operations.
#define F3_PART(NAME, PART)   \
  CANDIDATE(                  \
      NAME,                   \
      accumulate_fused<       \
          float, float, last, \
          QueueFusion<Solver::fast, 128, 64, 16, 8, Excess::branch, int32_t, 0, false, PART>>)
F3_PART(F3_rows, Part::rows)
F3_PART(F3_walk, Part::walk)
F3_PART(F3_loads, Part::loads)
F3_PART(F3_cost, Part::cost)

// F: F3 up to held_channels classes, F1_row beyond.
CANDIDATE(F, accumulate_fused<float, float, last, candidates::ClassFusion>)
CANDIDATE(F_zd, accumulate_fused<float, double, last, candidates::ClassFusion>)
CANDIDATE(F_f64, accumulate_fused<double, double, last, candidates::ClassFusion>)
CANDIDATE(R_fast_f64, accumulate_raster<double, double, last, RowRaster<Solver::fast, false>>)
CANDIDATE(R_fast_zd, accumulate_raster<float, double, last, RowRaster<Solver::fast, false>>)
CANDIDATE(R_fast_first_f64,
          accumulate_raster<double, double, first, RowRaster<Solver::fast, false>>)

// Phase 5A.1: F3 by likelihood layout, dtype, stored spans and the alphas a lane holds. Each also
// reports the resources of its kernel. F3 stores 32-bit spans, F3s 16-bit ones. The suffix says
// which alphas the lane holds, the number for how many classes:
//   h  all of them up to that count, else none, decided inside the kernel. h0 holds none and has
//      no such branch. F3 alone is h8, the candidate of Phase 5A.
//   c  the same, but decided at launch between two kernels.
//   p  those of the first classes. The others are read from memory.
#define F3_HELD(NAME, T, LAYOUT, ...)                                   \
  CANDIDATE(NAME, accumulate_fused<T, T, LAYOUT, __VA_ARGS__>)          \
  extern "C" double resources_##NAME(double* out) {                     \
    return candidates::guarded([&]() -> double {                        \
      using Data = candidates::CostData<T, T, LAYOUT>;                  \
      __VA_ARGS__::template resources<candidates::FusedJob<Data>>(out); \
      return 0;                                                         \
    });                                                                 \
  }
#define F3_LAYOUTS(NAME, ...)             \
  F3_HELD(NAME, float, last, __VA_ARGS__) \
  F3_HELD(NAME##_first, float, first, __VA_ARGS__)
#define F3_LAYOUTS_F64(NAME, ...)                \
  F3_HELD(NAME##_f64, double, last, __VA_ARGS__) \
  F3_HELD(NAME##_first_f64, double, first, __VA_ARGS__)

F3_LAYOUTS(F3, LongSpans<8, Excess::branch>)
F3_LAYOUTS(F3_h0, LongSpans<0, Excess::memory>)
F3_LAYOUTS(F3_p8, LongSpans<8, Excess::memory>)
F3_HELD(F3_c8, float, last, SelectedFusion<8, LongSpans>)
F3_HELD(F3_c12, float, last, SelectedFusion<12, LongSpans>)
F3_HELD(F3_c16, float, last, SelectedFusion<16, LongSpans>)
F3_LAYOUTS(F3s_h0, ShortSpans<0, Excess::memory>)
F3_LAYOUTS(F3s_p8, ShortSpans<8, Excess::memory>)
F3_LAYOUTS(F3s_c8, SelectedFusion<8, ShortSpans>)
F3_LAYOUTS(F3s_c12, SelectedFusion<12, ShortSpans>)
F3_HELD(F3s_c16, float, last, SelectedFusion<16, ShortSpans>)

F3_LAYOUTS_F64(F3, LongSpans<8, Excess::branch>)
F3_LAYOUTS_F64(F3_h4, LongSpans<4, Excess::branch>)
F3_LAYOUTS_F64(F3_p4, LongSpans<4, Excess::memory>)
F3_LAYOUTS_F64(F3_h0, LongSpans<0, Excess::memory>)
F3_LAYOUTS_F64(F3s_p8, ShortSpans<8, Excess::memory>)
F3_LAYOUTS_F64(F3s_p4, ShortSpans<4, Excess::memory>)
F3_LAYOUTS_F64(F3s_h0, ShortSpans<0, Excess::memory>)

// Ablations of the likelihood reads of F3 with channels first, not valid operations.
CANDIDATE(F3_one_class_first,
          accumulate_fused<float, float, first, LongSpans<8, Excess::branch>, Reads::one_class>)
CANDIDATE(F3_window_first,
          accumulate_fused<float, float, first, LongSpans<8, Excess::branch>, Reads::window>)
// F3s_p8 with shared memory that nothing needs: 800 bytes, and what 32-bit spans would take.
F3_LAYOUTS(F3s_pad800, HeldFusion<8, Excess::memory, uint16_t, 800>)
F3_LAYOUTS(F3s_pad8192, HeldFusion<8, Excess::memory, uint16_t, 8192>)

// The counters of a fused candidate (fused.cuh, Count) for one call, in `counts`:
// F2 without the vote, F2 with it, F3.
extern "C" double fused_counts(const SamsegCall* call, int which, double* counts) {
  return candidates::guarded([&] {
    using candidates::accumulate_fused;
    using candidates::QueueFusion;
    switch (which) {
      case 0:
        return accumulate_fused<float, float, last,
                                LaneFusion<Solver::fast, 128, 64, 4, false, true>>(*call, nullptr,
                                                                                   counts);
      case 1:
        return accumulate_fused<float, float, last,
                                LaneFusion<Solver::fast, 128, 64, 4, true, true>>(*call, nullptr,
                                                                                  counts);
      default:
        return accumulate_fused<
            float, float, last,
            QueueFusion<Solver::fast, 128, 64, 16, 8, Excess::branch, int32_t, 0, true>>(
            *call, nullptr, counts);
    }
  });
}

// The K3 traversal up to a stage, on caller buffers. Returns the owned voxels the solve
// counted (0 for the other stages), after waiting for the stream.
extern "C" double traversal_stage(const SamsegCall* call, int stage, void* simplex_id, void* bary) {
  return candidates::guarded([&]() -> double {
    auto* ids = static_cast<int32_t*>(simplex_id);
    auto* weights = static_cast<float*>(bary);
    using candidates::count_over_rows;
    using candidates::TraversalRows;
    switch (stage) {
      case 0:
        return count_over_rows<float, TraversalRows<float, Traversal::counts>>(*call, ids, weights);
      case 1:
        return count_over_rows<float, TraversalRows<float, Traversal::search>>(*call, ids, weights);
      case 2:
        return count_over_rows<float, TraversalRows<float, Traversal::load>>(*call, ids, weights);
      case 3:
        return count_over_rows<float, TraversalRows<float, Traversal::indices>>(*call, ids,
                                                                                weights);
      case 4:
        return count_over_rows<float, TraversalRows<float, Traversal::solve>>(*call, ids, weights);
      case 5:
        return count_over_rows<float, TraversalRows<float, Traversal::ids>>(*call, ids, weights);
      case 6:
        return count_over_rows<float, TraversalRows<float, Traversal::weights>>(*call, ids,
                                                                                weights);
      default:
        return count_over_rows<float, TraversalRows<float, Traversal::fast_solve>>(*call, ids,
                                                                                   weights);
    }
  });
}

// Rows and weights the fast path gets wrong (CompareRows); 0 on every mesh tried.
extern "C" double compare_fast_path(const SamsegCall* call) {
  return candidates::guarded([&]() -> double {
    return candidates::count_over_rows<float, candidates::CompareRows>(*call, nullptr, nullptr);
  });
}

// The most bytes of the device's default memory pool in use at once so far in this process.
extern "C" double pool_high_bytes() {
  return candidates::guarded([]() -> double {
    namespace gpu = candidates::gpu;
    int device = 0;
    gpu::check(cudaGetDevice(&device));
    cudaMemPool_t pool = nullptr;
    gpu::check(cudaDeviceGetDefaultMemPool(&pool, device));
    uint64_t bytes = 0;
    gpu::check(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &bytes));
    return static_cast<double>(bytes);
  });
}

extern "C" int stage_capacity() { return candidates::max_stages; }
extern "C" int count_capacity() { return candidates::num_counts; }
extern "C" int resource_capacity() { return candidates::num_resources; }
