// K3 launcher benchmark (ADR 0010 D1, D2, D4; draft ADR 0013). Method and results:
// docs/knowledge/rasteriser-cuda.md.
//
//   k3_launchers check              every candidate against the CPU rasterize, bit for bit
//                                   (scripts/check.sh runs it)
//   k3_launchers time [section …]   timings, by hand; sections: launchers tune cpu loop (default:
//                                   all of them)
//
// The candidates are the three launchers of csrc/src/k3_launchers.cuh, each with row_span and with
// its reject-first candidate (ADR 0010 D2). The time mode reads the adult atlas and the mcrib run
// from atlases/ and data/ of the repository; a case whose file is missing is skipped with a
// message.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cpu_row_solvers.hpp"
#include "cuda_common.cuh"
#include "k3_launchers.cuh"
#include "meshes.hpp"
#include "npz.hpp"
#include "tetvox/cpu.hpp"
#include "tetvox/cuda.hpp"
#include "tetvox/types.hpp"

namespace {

namespace k3 = tetvox::cuda::detail;
using bench::Mesh;
using tetvox::GridShape;
using tetvox::Real;
using tetvox::SimplexSetupView;

// ---- Constants of the candidates ----

// The constants each launcher is compared with: the best of the tuning grid on the adult atlas
// (`time tune`; docs/knowledge/rasteriser-cuda.md). ADR 0010 D4: compile-time, no result depends
// on them.
constexpr int scan_threads = 128;
constexpr int chunk_threads = 128;
constexpr int chunk_rows = 512;
constexpr int batch_threads = 128;
constexpr int batch_simplices = 64;

// Second and third sizes for the check (ADR 0010 D4: tests run with two chunk sizes). They take the
// paths the sizes above do not: a chunk smaller than a block, a chunk that is not a multiple of the
// block, a batch of a few simplices, and a batch larger than its block. The last one asks for one
// batch per block only, so that the small meshes of the check keep the batch that large.
constexpr int check_small_chunk_rows = 100;
constexpr int check_odd_chunk_rows = 1000;
constexpr int check_small_batch_simplices = 3;
constexpr int check_wide_batch_threads = 64;
constexpr int check_wide_batch_simplices = 200;
constexpr int check_wide_min_batches_per_block = 1;

// The tuning grid, at 64, 128, 256 and 512 threads per block: chunk sizes in multiples of the
// thread count, and batch sizes.
constexpr int tuning_chunk_blocks[] = {1, 4, 16};
constexpr int tuning_batch_simplices[] = {16, 64, 256, 1024};
// The row solver the tuning grid runs with.
constexpr bool tuning_reject_first = false;

// ---- Constants of the measurement ----

// Timed repetitions per candidate and untimed ones before them (the first launch of a kernel in a
// process loads its module, docs/knowledge/rasteriser-cuda.md).
constexpr int repetitions = 60;
constexpr int warm_up_repetitions = 5;
// The untimed repetitions go on for at least this long, so that an idle GPU or CPU reaches its
// working clock before the first timed one (the laptop GPU idles at 180 MHz).
constexpr double min_warm_up_ms = 1000.0;
// Seed of the order in which the candidates take their turns. Any value does.
constexpr uint64_t order_seed = 13;
// Rounds of the CPU comparison and untimed ones.
constexpr int cpu_rounds = 60;
constexpr int cpu_warm_up_rounds = 3;
// The deformation loop of examples/python/deformation_loop.py: steps per loop, timed loops per
// candidate and untimed ones.
constexpr int loop_steps = 100;
constexpr int loop_rounds = 5;
constexpr int loop_warm_up_rounds = 1;

// Byte written over the outputs before a checked call, so that a voxel the op leaves unwritten
// shows.
constexpr int poison_byte = 0x5A;

// Kuhn grids of the check: cells per axis for D = 1, 2, 3. Large enough for the persistent blocks
// to take several chunks each.
constexpr int64_t check_cells_on_centres[] = {50000, 300, 40};
constexpr int64_t check_cells_jittered[] = {20000, 200, 16};
// Cell size in voxels and jitter of the jittered grids, as in tests/test_raster.py.
constexpr double jittered_cell = 4.0;
constexpr double jitter_fraction = 0.15;
// Shift of the clipped case, in voxels: the grid then cuts the mesh on every side.
constexpr double clipped_shift = -2.5;
constexpr int64_t clipped_margin = 7;
// The coarse case of the check: cells per axis and cell size in voxels. Fewer simplices than
// blocks, with many rows each.
constexpr int64_t check_coarse_cells = 2;
constexpr double check_coarse_cell = 16.0;

// The 2D timing cases: grid extent and triangle leg lengths in voxels.
constexpr int64_t plane_extent = 4096;
constexpr int64_t small_triangle_leg = 4;
constexpr int64_t large_triangle_leg = 64;
// Extent of the scaled adult atlas case.
constexpr int64_t scaled_extent = 256;
// The coarse cases: Kuhn grids of 1 and 2^D cubes covering the whole grid, that is 6 and 48
// tetrahedra on coarse_extent^3 voxels and 2 and 8 triangles on plane_extent^2. Few simplices with
// many rows each, where taking whole simplices balances worst; the triangles also have the longest
// rows (R3, open question 3).
constexpr int64_t coarse_cells[] = {1, 2};
constexpr int64_t coarse_extent = 256;

// ---- Device and host storage ----

template <class V>
class DeviceArray {
 public:
  explicit DeviceArray(int64_t count) : count_(count) { k3::check(cudaMalloc(&data_, bytes())); }
  explicit DeviceArray(const std::vector<V>& host)
      : DeviceArray(static_cast<int64_t>(host.size())) {
    k3::check(cudaMemcpy(data_, host.data(), bytes(), cudaMemcpyHostToDevice));
  }
  ~DeviceArray() { cudaFree(data_); }
  DeviceArray(const DeviceArray&) = delete;
  DeviceArray& operator=(const DeviceArray&) = delete;

  V* get() const { return static_cast<V*>(data_); }
  int64_t count() const { return count_; }
  void poison() const { k3::check(cudaMemset(data_, poison_byte, bytes())); }
  std::vector<V> download() const {
    std::vector<V> host(static_cast<std::size_t>(count_));
    k3::check(cudaMemcpy(host.data(), data_, bytes(), cudaMemcpyDeviceToHost));
    return host;
  }

 private:
  std::size_t bytes() const { return static_cast<std::size_t>(count_) * sizeof(V); }

  void* data_ = nullptr;
  int64_t count_;
};

template <Real T, std::size_t D>
struct HostSetup {
  explicit HostSetup(int64_t n)
      : normals(n * (D + 1) * D),
        offsets(n * (D + 1)),
        fractions(n * (D + 1)),
        bary_scale(n),
        box_lo(n * D),
        box_hi(n * D),
        status(n) {}

  SimplexSetupView<T, D> view() {
    return {static_cast<int64_t>(status.size()),
            normals.data(),
            offsets.data(),
            fractions.data(),
            bary_scale.data(),
            box_lo.data(),
            box_hi.data(),
            status.data()};
  }

  std::vector<int64_t> normals, offsets;
  std::vector<T> fractions, bary_scale;
  std::vector<int64_t> box_lo, box_hi;
  std::vector<tetvox::SimplexStatus> status;
};

template <Real T, std::size_t D>
struct DeviceSetup {
  explicit DeviceSetup(const HostSetup<T, D>& host)
      : normals(host.normals),
        offsets(host.offsets),
        fractions(host.fractions),
        bary_scale(host.bary_scale),
        box_lo(host.box_lo),
        box_hi(host.box_hi),
        status(host.status) {}

  SimplexSetupView<T, D> view() const {
    return {status.count(),   normals.get(), offsets.get(), fractions.get(),
            bary_scale.get(), box_lo.get(),  box_hi.get(),  status.get()};
  }

  DeviceArray<int64_t> normals, offsets;
  DeviceArray<T> fractions, bary_scale;
  DeviceArray<int64_t> box_lo, box_hi;
  DeviceArray<tetvox::SimplexStatus> status;
};

template <Real T, std::size_t D>
HostSetup<T, D> cpu_setup(const Mesh<T, D>& mesh) {
  HostSetup<T, D> setup(mesh.num_simplices());
  tetvox::cpu::setup_simplices(mesh.view(), tetvox::default_snap_bits, setup.view());
  return setup;
}

template <std::size_t D>
int64_t num_voxels(const GridShape<D>& shape) {
  int64_t voxels = 1;
  for (const int64_t extent : shape) {
    voxels *= extent;
  }
  return voxels;
}

template <std::size_t D>
GridShape<D> cube_shape(int64_t extent) {
  GridShape<D> shape{};
  shape.fill(extent);
  return shape;
}

template <std::size_t D>
std::string to_string(const GridShape<D>& shape) {
  std::string text;
  for (const int64_t extent : shape) {
    text += (text.empty() ? "" : "x") + std::to_string(extent);
  }
  return text;
}

template <Real T>
const char* dtype_name() {
  return sizeof(T) == sizeof(float) ? "float32" : "float64";
}

// The outputs of rasterize on the host.
template <Real T>
struct Raster {
  std::vector<int32_t> simplex_id;
  std::vector<T> bary;
};

template <class V>
bool same_bits(const std::vector<V>& a, const std::vector<V>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(V)) == 0;
}

// rasterize of the CPU backend: the reference of every comparison.
template <Real T, std::size_t D>
Raster<T> cpu_reference(HostSetup<T, D>& setup, const GridShape<D>& shape) {
  const auto voxels = static_cast<std::size_t>(num_voxels(shape));
  Raster<T> out{std::vector<int32_t>(voxels), std::vector<T>(voxels * D)};
  tetvox::cpu::rasterize(setup.view(), shape, out.simplex_id.data(), out.bary.data());
  return out;
}

// ---- Candidates ----

template <Real T, std::size_t D>
struct Candidate {
  std::string name;
  void (*locate)(const SimplexSetupView<T, D>&, const GridShape<D>&, int32_t*, cudaStream_t);
  void (*rasterize)(const SimplexSetupView<T, D>&, const GridShape<D>&, int32_t*, T*, cudaStream_t);
};

template <class Launch, bool RejectFirst, Real T, std::size_t D>
Candidate<T, D> candidate(std::string name) {
  return {std::move(name),
          [](const SimplexSetupView<T, D>& s, const GridShape<D>& shape, int32_t* simplex_id,
             cudaStream_t stream) {
            k3::raster<Launch, false, RejectFirst, T, D>(s, shape, simplex_id, nullptr, stream);
          },
          [](const SimplexSetupView<T, D>& s, const GridShape<D>& shape, int32_t* simplex_id,
             T* bary, cudaStream_t stream) {
            k3::raster<Launch, true, RejectFirst, T, D>(s, shape, simplex_id, bary, stream);
          }};
}

// Adds the launcher with row_span and with the reject-first row solver.
template <class Launch, Real T, std::size_t D>
void add_both_solvers(std::vector<Candidate<T, D>>& list, const std::string& name) {
  list.push_back(candidate<Launch, false, T, D>(name));
  list.push_back(candidate<Launch, true, T, D>(name + " +reject"));
}

// Launches nothing: with it, locate and rasterize only clear their outputs. A floor for the
// timings.
struct ClearOnly {
  template <bool Bary, bool RejectFirst, Real T, std::size_t D>
  static void launch(const k3::RasterJob<T, D>&, cudaStream_t) {}
};

std::string scan_name(int threads) { return "a scan, " + std::to_string(threads) + " threads"; }
std::string chunk_name(int threads, int rows) {
  return "b row chunks, " + std::to_string(threads) + " threads, " + std::to_string(rows) + " rows";
}
std::string batch_name(int threads, int simplices) {
  return "c simplex batches, " + std::to_string(threads) + " threads, " +
         std::to_string(simplices) + " simplices";
}

// The three launchers with their compared constants and both row solvers.
template <Real T, std::size_t D>
std::vector<Candidate<T, D>> compared_candidates() {
  std::vector<Candidate<T, D>> list;
  add_both_solvers<k3::ScanLauncher<scan_threads>>(list, scan_name(scan_threads));
  add_both_solvers<k3::RowChunkLauncher<chunk_threads, chunk_rows>>(
      list, chunk_name(chunk_threads, chunk_rows));
  add_both_solvers<k3::SimplexBatchLauncher<batch_threads, batch_simplices>>(
      list, batch_name(batch_threads, batch_simplices));
  return list;
}

// The compared candidates and the extra chunk and batch sizes of the check.
template <Real T, std::size_t D>
std::vector<Candidate<T, D>> checked_candidates() {
  std::vector<Candidate<T, D>> list = compared_candidates<T, D>();
  add_both_solvers<k3::RowChunkLauncher<chunk_threads, check_small_chunk_rows>>(
      list, chunk_name(chunk_threads, check_small_chunk_rows));
  add_both_solvers<k3::RowChunkLauncher<chunk_threads, check_odd_chunk_rows>>(
      list, chunk_name(chunk_threads, check_odd_chunk_rows));
  add_both_solvers<k3::SimplexBatchLauncher<batch_threads, check_small_batch_simplices>>(
      list, batch_name(batch_threads, check_small_batch_simplices));
  add_both_solvers<k3::SimplexBatchLauncher<check_wide_batch_threads, check_wide_batch_simplices,
                                            check_wide_min_batches_per_block>>(
      list, batch_name(check_wide_batch_threads, check_wide_batch_simplices));
  return list;
}

template <int Threads, Real T, std::size_t D>
void add_tuning_candidates(std::vector<Candidate<T, D>>& list) {
  constexpr bool reject = tuning_reject_first;
  list.push_back(candidate<k3::ScanLauncher<Threads>, reject, T, D>(scan_name(Threads)));
  list.push_back(
      candidate<k3::RowChunkLauncher<Threads, tuning_chunk_blocks[0] * Threads>, reject, T, D>(
          chunk_name(Threads, tuning_chunk_blocks[0] * Threads)));
  list.push_back(
      candidate<k3::RowChunkLauncher<Threads, tuning_chunk_blocks[1] * Threads>, reject, T, D>(
          chunk_name(Threads, tuning_chunk_blocks[1] * Threads)));
  list.push_back(
      candidate<k3::RowChunkLauncher<Threads, tuning_chunk_blocks[2] * Threads>, reject, T, D>(
          chunk_name(Threads, tuning_chunk_blocks[2] * Threads)));
  list.push_back(
      candidate<k3::SimplexBatchLauncher<Threads, tuning_batch_simplices[0]>, reject, T, D>(
          batch_name(Threads, tuning_batch_simplices[0])));
  list.push_back(
      candidate<k3::SimplexBatchLauncher<Threads, tuning_batch_simplices[1]>, reject, T, D>(
          batch_name(Threads, tuning_batch_simplices[1])));
  list.push_back(
      candidate<k3::SimplexBatchLauncher<Threads, tuning_batch_simplices[2]>, reject, T, D>(
          batch_name(Threads, tuning_batch_simplices[2])));
  list.push_back(
      candidate<k3::SimplexBatchLauncher<Threads, tuning_batch_simplices[3]>, reject, T, D>(
          batch_name(Threads, tuning_batch_simplices[3])));
}

// The tuning grid: every launcher at 64, 128, 256 and 512 threads per block, with the chunk and
// batch sizes above.
template <Real T, std::size_t D>
std::vector<Candidate<T, D>> tuning_candidates() {
  std::vector<Candidate<T, D>> list;
  add_tuning_candidates<64>(list);
  add_tuning_candidates<128>(list);
  add_tuning_candidates<256>(list);
  add_tuning_candidates<512>(list);
  return list;
}

template <int MinBatches, Real T, std::size_t D>
void add_small_mesh_candidate(std::vector<Candidate<T, D>>& list) {
  using Launch = k3::SimplexBatchLauncher<batch_threads, batch_simplices, MinBatches>;
  list.push_back(candidate<Launch, false, T, D>("c simplex batches, at least " +
                                                std::to_string(MinBatches) + " per block"));
}

// Launcher (c) with its compared constants and at least 1 to 32 batches per block on small meshes,
// beside launcher (a).
template <Real T, std::size_t D>
std::vector<Candidate<T, D>> small_mesh_candidates() {
  std::vector<Candidate<T, D>> list;
  list.push_back(candidate<k3::ScanLauncher<scan_threads>, false, T, D>(scan_name(scan_threads)));
  add_small_mesh_candidate<1>(list);
  add_small_mesh_candidate<2>(list);
  add_small_mesh_candidate<4>(list);
  add_small_mesh_candidate<8>(list);
  add_small_mesh_candidate<16>(list);
  add_small_mesh_candidate<32>(list);
  return list;
}

// ---- Check mode ----

// Whether the candidate's locate and rasterize equal the CPU reference bit for bit.
template <Real T, std::size_t D>
bool matches_reference(const Candidate<T, D>& candidate, const DeviceSetup<T, D>& setup,
                       const GridShape<D>& shape, const Raster<T>& reference, cudaStream_t stream) {
  const DeviceArray<int32_t> simplex_id(num_voxels(shape));
  const DeviceArray<T> bary(num_voxels(shape) * static_cast<int64_t>(D));
  simplex_id.poison();
  candidate.locate(setup.view(), shape, simplex_id.get(), stream);
  k3::check(cudaStreamSynchronize(stream));
  const bool located = same_bits(simplex_id.download(), reference.simplex_id);
  simplex_id.poison();
  bary.poison();
  candidate.rasterize(setup.view(), shape, simplex_id.get(), bary.get(), stream);
  k3::check(cudaStreamSynchronize(stream));
  return located && same_bits(simplex_id.download(), reference.simplex_id) &&
         same_bits(bary.download(), reference.bary);
}

// Whether the CPU loops with the reject-first row solver equal the reference bit for bit.
template <Real T, std::size_t D>
bool cpu_reject_first_matches(HostSetup<T, D>& setup, const GridShape<D>& shape,
                              const Raster<T>& reference) {
  Raster<T> out{std::vector<int32_t>(reference.simplex_id.size()),
                std::vector<T>(reference.bary.size())};
  bench::cpu_locate(true, setup.view(), shape, out.simplex_id.data());
  const bool located = same_bits(out.simplex_id, reference.simplex_id);
  bench::cpu_rasterize(true, setup.view(), shape, out.simplex_id.data(), out.bary.data());
  return located && same_bits(out.simplex_id, reference.simplex_id) &&
         same_bits(out.bary, reference.bary);
}

// Compares every candidate with the CPU rasterize on one mesh and grid; prints the failures.
template <Real T, std::size_t D>
bool check_case(const std::string& name, const Mesh<T, D>& mesh, const GridShape<D>& shape,
                const std::vector<Candidate<T, D>>& candidates, cudaStream_t stream) {
  HostSetup<T, D> host = cpu_setup(mesh);
  const Raster<T> reference = cpu_reference(host, shape);
  const auto owned = std::count_if(reference.simplex_id.begin(), reference.simplex_id.end(),
                                   [](int32_t id) { return id >= 0; });
  bool ok = owned > 0;  // a reference that owns nothing would check nothing
  if (!cpu_reject_first_matches(host, shape, reference)) {
    std::printf("  MISMATCH %s: CPU +reject\n", name.c_str());
    ok = false;
  }
  const DeviceSetup<T, D> setup(host);
  for (const Candidate<T, D>& candidate : candidates) {
    if (!matches_reference(candidate, setup, shape, reference, stream)) {
      std::printf("  MISMATCH %s: %s\n", name.c_str(), candidate.name.c_str());
      ok = false;
    }
  }
  std::printf("%s %dD %s %s: %lld simplices, grid %s, %lld owned voxels, %zu candidates\n",
              ok ? "ok  " : "FAIL", static_cast<int>(D), dtype_name<T>(), name.c_str(),
              static_cast<long long>(mesh.num_simplices()), to_string(shape).c_str(),
              static_cast<long long>(owned), candidates.size());
  return ok;
}

template <Real T, std::size_t D>
bool check_dimension(cudaStream_t stream) {
  const std::vector<Candidate<T, D>> candidates = checked_candidates<T, D>();
  const int64_t centred_cells = check_cells_on_centres[D - 1];
  const int64_t jittered_cells = check_cells_jittered[D - 1];
  const auto jittered_extent = static_cast<int64_t>(jittered_cell) * jittered_cells;
  bool ok = check_case("Kuhn grid on voxel centres", bench::kuhn_grid<T, D>(centred_cells, 1.0, 0),
                       cube_shape<D>(centred_cells + 1), candidates, stream);
  Mesh<T, D> jittered =
      bench::kuhn_grid<T, D>(jittered_cells, jittered_cell, jitter_fraction * jittered_cell);
  ok &= check_case("jittered Kuhn grid", jittered, cube_shape<D>(jittered_extent + 1), candidates,
                   stream);
  for (T& coordinate : jittered.positions) {
    coordinate += static_cast<T>(clipped_shift);
  }
  ok &= check_case("jittered Kuhn grid, clipped", jittered,
                   cube_shape<D>(jittered_extent - clipped_margin), candidates, stream);
  const auto coarse_side = static_cast<int64_t>(check_coarse_cell) * check_coarse_cells;
  ok &= check_case("coarse jittered Kuhn grid",
                   bench::kuhn_grid<T, D>(check_coarse_cells, check_coarse_cell,
                                          jitter_fraction * check_coarse_cell),
                   cube_shape<D>(coarse_side + 1), candidates, stream);
  return ok;
}

bool run_check(cudaStream_t stream) {
  bool ok = check_dimension<float, 1>(stream);
  ok &= check_dimension<float, 2>(stream);
  ok &= check_dimension<float, 3>(stream);
  ok &= check_dimension<double, 1>(stream);
  ok &= check_dimension<double, 2>(stream);
  ok &= check_dimension<double, 3>(stream);
  std::printf(ok ? "every candidate equals the CPU rasterize bit for bit\n"
                 : "some candidates differ from the CPU rasterize\n");
  return ok;
}

// ---- Time mode ----

struct Stats {
  double min;
  double median;
  double p95;
};

Stats summarize(std::vector<double> samples) {
  std::sort(samples.begin(), samples.end());
  const std::size_t n = samples.size();
  const auto p95_rank = static_cast<std::size_t>(std::ceil(0.95 * static_cast<double>(n)));
  return {samples.front(), 0.5 * (samples[(n - 1) / 2] + samples[n / 2]), samples[p95_rank - 1]};
}

// Milliseconds on the device between two events recorded on the stream around the work a call
// queues. Waiting inside the call (launcher (a)'s read-back) is inside the interval.
class EventTimer {
 public:
  explicit EventTimer(cudaStream_t stream) : stream_(stream) {
    k3::check(cudaEventCreate(&start_));
    k3::check(cudaEventCreate(&stop_));
  }
  ~EventTimer() {
    cudaEventDestroy(start_);
    cudaEventDestroy(stop_);
  }
  EventTimer(const EventTimer&) = delete;
  EventTimer& operator=(const EventTimer&) = delete;

  template <class Call>
  double operator()(const Call& call) const {
    k3::check(cudaEventRecord(start_, stream_));
    call();
    k3::check(cudaEventRecord(stop_, stream_));
    k3::check(cudaEventSynchronize(stop_));
    float ms = 0;
    k3::check(cudaEventElapsedTime(&ms, start_, stop_));
    return ms;
  }

 private:
  cudaStream_t stream_;
  cudaEvent_t start_{};
  cudaEvent_t stop_{};
};

template <class Call>
double host_ms(const Call& call) {
  const auto start = std::chrono::steady_clock::now();
  call();
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
      .count();
}

// Runs run(v, timed) once per round for every variant v in [0, variants), in a new random order
// each round, so that no variant always follows the same one and drift of the clocks and of the
// temperature spreads over all of them. The warm-up rounds, at least `warm_up_rounds` and
// min_warm_up_ms long, pass timed = false.
template <class Run>
void for_each_round(std::size_t variants, int warm_up_rounds, int rounds, const Run& run) {
  std::mt19937_64 rng(order_seed);
  std::vector<std::size_t> order(variants);
  std::iota(order.begin(), order.end(), std::size_t{0});
  const auto start = std::chrono::steady_clock::now();
  const auto warm = [&] {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
               .count() >= min_warm_up_ms;
  };
  int warm_up_done = 0;
  for (int round = 0; round < rounds;) {
    const bool timed = warm_up_done >= warm_up_rounds && warm();
    for (std::size_t i = variants; i > 1; --i) {
      std::swap(order[i - 1], order[rng() % i]);
    }
    for (const std::size_t v : order) {
      run(v, timed);
    }
    if (timed) {
      ++round;
    } else {
      ++warm_up_done;
    }
  }
}

void print_stats(const Stats& stats) {
  std::printf(" %7.3f %7.3f %7.3f |", stats.min, stats.median, stats.p95);
}

// Times locate and rasterize of every candidate on one mesh and grid, after checking each against
// the CPU rasterize, and of the clears alone. "returns" is the median host time until rasterize
// returns.
template <Real T, std::size_t D>
void time_case(const std::string& name, const Mesh<T, D>& mesh, const GridShape<D>& shape,
               std::vector<Candidate<T, D>> candidates, cudaStream_t stream) {
  HostSetup<T, D> host = cpu_setup(mesh);
  const Raster<T> reference = cpu_reference(host, shape);
  const DeviceSetup<T, D> setup(host);
  const auto owned = std::count_if(reference.simplex_id.begin(), reference.simplex_id.end(),
                                   [](int32_t id) { return id >= 0; });
  std::printf("\n%s: %lld simplices, grid %s, %lld owned voxels, %s\n", name.c_str(),
              static_cast<long long>(mesh.num_simplices()), to_string(shape).c_str(),
              static_cast<long long>(owned), dtype_name<T>());
  for (const Candidate<T, D>& candidate : candidates) {
    if (!matches_reference(candidate, setup, shape, reference, stream)) {
      throw std::runtime_error(candidate.name + " differs from the CPU rasterize on " + name);
    }
  }
  candidates.insert(candidates.begin(), candidate<ClearOnly, false, T, D>("clear only"));

  const DeviceArray<int32_t> simplex_id(num_voxels(shape));
  const DeviceArray<T> bary(num_voxels(shape) * static_cast<int64_t>(D));
  const EventTimer timer(stream);
  const std::size_t n = candidates.size();
  std::vector<std::vector<double>> locate_ms(n), rasterize_ms(n), returned_ms(n);
  for_each_round(n, warm_up_repetitions, repetitions, [&](std::size_t c, bool timed) {
    const double locate =
        timer([&] { candidates[c].locate(setup.view(), shape, simplex_id.get(), stream); });
    double returned = 0;  // host time until rasterize returns; its queued work may still run
    const double rasterize = timer([&] {
      returned = host_ms([&] {
        candidates[c].rasterize(setup.view(), shape, simplex_id.get(), bary.get(), stream);
      });
    });
    if (timed) {
      locate_ms[c].push_back(locate);
      rasterize_ms[c].push_back(rasterize);
      returned_ms[c].push_back(returned);
    }
  });
  std::printf("| %-48s | locate min, median, p95 | rasterize min, median, p95 | returns |\n", "ms");
  for (std::size_t c = 0; c < n; ++c) {
    std::printf("| %-48s |", candidates[c].name.c_str());
    print_stats(summarize(locate_ms[c]));
    print_stats(summarize(rasterize_ms[c]));
    std::printf(" %7.3f |\n", summarize(returned_ms[c]).median);
  }
  std::fflush(stdout);
}

// Times the CPU locate and rasterize with row_span and with the reject-first row solver (ADR 0010
// D2), by the method of docs/knowledge/rasteriser-cpu.md: shared output buffers, changing order.
// The public ops, which run the same code as "row_span" from another translation unit, show the
// noise.
template <Real T, std::size_t D>
void time_cpu_row_solvers(const std::string& name, const Mesh<T, D>& mesh,
                          const GridShape<D>& shape) {
  HostSetup<T, D> host = cpu_setup(mesh);
  const SimplexSetupView<T, D> s = host.view();
  Raster<T> out = cpu_reference(host, shape);
  int32_t* const simplex_id = out.simplex_id.data();
  T* const bary = out.bary.data();
  const char* const names[] = {"tetvox::cpu (row_span)", "row_span", "reject first"};
  constexpr std::size_t n = 3;
  std::vector<std::vector<double>> locate_ms(n), rasterize_ms(n);
  for_each_round(n, cpu_warm_up_rounds, cpu_rounds, [&](std::size_t v, bool timed) {
    const double locate = host_ms([&] {
      if (v == 0) {
        tetvox::cpu::locate(s, shape, simplex_id);
      } else {
        bench::cpu_locate(v == 2, s, shape, simplex_id);
      }
    });
    const double rasterize = host_ms([&] {
      if (v == 0) {
        tetvox::cpu::rasterize(s, shape, simplex_id, bary);
      } else {
        bench::cpu_rasterize(v == 2, s, shape, simplex_id, bary);
      }
    });
    if (timed) {
      locate_ms[v].push_back(locate);
      rasterize_ms[v].push_back(rasterize);
    }
  });
  std::printf("\nCPU, %s, grid %s\n", name.c_str(), to_string(shape).c_str());
  std::printf("| %-48s | locate min, median, p95 | rasterize min, median, p95 |\n", "ms");
  for (std::size_t v = 0; v < n; ++v) {
    std::printf("| %-48s |", names[v]);
    print_stats(summarize(locate_ms[v]));
    print_stats(summarize(rasterize_ms[v]));
    std::printf("\n");
  }
  std::fflush(stdout);
}

// The deformation loop of examples/python/deformation_loop.py on the device: at step i of
// loop_steps the positions are (1 − s)·start + s·final, s = i / loop_steps, and the step runs
// setup_simplices and the candidate's rasterize into the same buffers. Reports the device time of a
// step and the host time of a whole loop per step; the loop waits only where the ops do.
template <Real T, std::size_t D>
void time_loop(const std::string& name, const Mesh<T, D>& start,
               const std::vector<T>& final_positions, const GridShape<D>& shape,
               const std::vector<Candidate<T, D>>& candidates, cudaStream_t stream) {
  std::vector<std::unique_ptr<DeviceArray<T>>> positions;
  Mesh<T, D> last = start;
  for (int step = 1; step <= loop_steps; ++step) {
    const double s = static_cast<double>(step) / loop_steps;
    const T from = static_cast<T>(1.0 - s);
    const T to = static_cast<T>(s);
    for (std::size_t i = 0; i < final_positions.size(); ++i) {
      last.positions[i] = from * start.positions[i] + to * final_positions[i];
    }
    positions.push_back(std::make_unique<DeviceArray<T>>(last.positions));
  }
  const DeviceArray<int32_t> simplices(start.simplices);
  HostSetup<T, D> host = cpu_setup(last);
  const Raster<T> reference = cpu_reference(host, shape);
  const DeviceSetup<T, D> setup(host);
  const DeviceArray<int32_t> simplex_id(num_voxels(shape));
  const DeviceArray<T> bary(num_voxels(shape) * static_cast<int64_t>(D));
  const EventTimer timer(stream);

  const auto step = [&](const Candidate<T, D>& candidate, int i) {
    const tetvox::MeshView<T, D> mesh{positions[static_cast<std::size_t>(i)]->get(),
                                      simplices.get(), start.num_vertices(), start.num_simplices()};
    tetvox::cuda::setup_simplices(mesh, tetvox::default_snap_bits, setup.view(), stream);
    candidate.rasterize(setup.view(), shape, simplex_id.get(), bary.get(), stream);
  };

  const std::size_t n = candidates.size();
  std::vector<std::vector<double>> step_ms(n), loop_ms(n);
  for_each_round(n, loop_warm_up_rounds, loop_rounds, [&](std::size_t c, bool timed) {
    std::vector<double> steps;
    for (int i = 0; i < loop_steps; ++i) {
      steps.push_back(timer([&] { step(candidates[c], i); }));
    }
    const double loop = host_ms([&] {
      for (int i = 0; i < loop_steps; ++i) {
        step(candidates[c], i);
      }
      k3::check(cudaStreamSynchronize(stream));
    });
    if (!same_bits(simplex_id.download(), reference.simplex_id) ||
        !same_bits(bary.download(), reference.bary)) {
      throw std::runtime_error(candidates[c].name + " differs from the CPU at the last step");
    }
    if (timed) {
      step_ms[c].insert(step_ms[c].end(), steps.begin(), steps.end());
      loop_ms[c].push_back(loop / loop_steps);
    }
  });
  std::printf("\n%s: %d steps of setup_simplices + rasterize, %lld simplices, grid %s\n",
              name.c_str(), loop_steps, static_cast<long long>(start.num_simplices()),
              to_string(shape).c_str());
  std::printf("| %-48s | step min, median, p95   | loop per step min, median, p95 |\n", "ms");
  for (std::size_t c = 0; c < n; ++c) {
    std::printf("| %-48s |", candidates[c].name.c_str());
    print_stats(summarize(step_ms[c]));
    print_stats(summarize(loop_ms[c]));
    std::printf("\n");
  }
  std::fflush(stdout);
}

// The tetrahedral mesh of a samseg .npz file of the repository, or nothing, with a message, when
// the file is not there (atlases/ and data/ are local only, ADR 0003).
std::optional<Mesh<float, 3>> load_samseg_mesh(const std::string& relative) {
  const std::filesystem::path file = std::filesystem::path(TETVOX_REPOSITORY) / relative;
  if (!std::filesystem::exists(file)) {
    std::printf("\nskipped: %s not found\n", file.c_str());
    return std::nullopt;
  }
  return Mesh<float, 3>{bench::read_npz_array<float>(file, "positions").data,
                        bench::read_npz_array<int32_t>(file, "tetrahedra").data};
}

// The smallest grid holding every vertex: floor(max) + 1 voxels per axis (the template grid of a
// samseg atlas; examples/python/_common.py).
template <std::size_t D>
GridShape<D> template_shape(const std::vector<float>& positions) {
  GridShape<D> shape{};
  for (std::size_t i = 0; i < positions.size(); ++i) {
    const auto extent = static_cast<int64_t>(std::floor(positions[i])) + 1;
    shape[i % D] = std::max(shape[i % D], extent);
  }
  return shape;
}

// The mesh stretched along each axis so that its template grid becomes `shape`.
Mesh<float, 3> scaled_to(Mesh<float, 3> mesh, const GridShape<3>& shape) {
  const GridShape<3> from = template_shape<3>(mesh.positions);
  for (std::size_t i = 0; i < mesh.positions.size(); ++i) {
    const double factor = static_cast<double>(shape[i % 3]) / static_cast<double>(from[i % 3]);
    mesh.positions[i] = static_cast<float>(mesh.positions[i] * factor);
  }
  return mesh;
}

// The same mesh with float64 positions.
Mesh<double, 3> to_double(const Mesh<float, 3>& mesh) {
  return {std::vector<double>(mesh.positions.begin(), mesh.positions.end()), mesh.simplices};
}

Mesh<float, 2> jittered_plane(int64_t leg) {
  return bench::kuhn_grid<float, 2>(plane_extent / leg, static_cast<double>(leg),
                                    jitter_fraction * static_cast<double>(leg));
}

// A jittered Kuhn grid of cells^D cubes covering extent^D voxels.
template <std::size_t D>
Mesh<float, D> coarse_mesh(int64_t cells, int64_t extent) {
  const double cell = static_cast<double>(extent) / static_cast<double>(cells);
  return bench::kuhn_grid<float, D>(cells, cell, jitter_fraction * cell);
}

const char* const adult_atlas = "atlases/adult_template/atlas_adult.npz";
const char* const mcrib_start = "data/samseg_runs/mcrib_sub-001_ses-1mo/mesh_start.npz";
const char* const mcrib_final = "data/samseg_runs/mcrib_sub-001_ses-1mo/mesh_final.npz";

void time_launchers(cudaStream_t stream) {
  const std::vector<Candidate<float, 3>> volume = compared_candidates<float, 3>();
  if (const auto atlas = load_samseg_mesh(adult_atlas)) {
    const GridShape<3> shape = template_shape<3>(atlas->positions);
    time_case("adult atlas, template grid", *atlas, shape, volume, stream);
    time_case("adult atlas, template grid", to_double(*atlas), shape,
              compared_candidates<double, 3>(), stream);
    const GridShape<3> scaled = cube_shape<3>(scaled_extent);
    time_case("adult atlas, scaled", scaled_to(*atlas, scaled), scaled, volume, stream);
  }
  for (const int64_t cells : coarse_cells) {
    time_case("3D coarse Kuhn grid", coarse_mesh<3>(cells, coarse_extent),
              cube_shape<3>(coarse_extent), volume, stream);
  }
  const std::vector<Candidate<float, 2>> plane = compared_candidates<float, 2>();
  const GridShape<2> shape = cube_shape<2>(plane_extent);
  time_case("2D jittered Kuhn grid, small triangles", jittered_plane(small_triangle_leg), shape,
            plane, stream);
  time_case("2D jittered Kuhn grid, large triangles", jittered_plane(large_triangle_leg), shape,
            plane, stream);
  for (const int64_t cells : coarse_cells) {
    time_case("2D coarse Kuhn grid", coarse_mesh<2>(cells, plane_extent), shape, plane, stream);
  }
}

void time_tuning(cudaStream_t stream) {
  if (const auto atlas = load_samseg_mesh(adult_atlas)) {
    time_case("tuning grid, adult atlas, template grid", *atlas,
              template_shape<3>(atlas->positions), tuning_candidates<float, 3>(), stream);
  }
  const GridShape<2> shape = cube_shape<2>(plane_extent);
  time_case("tuning grid, 2D jittered Kuhn grid, small triangles",
            jittered_plane(small_triangle_leg), shape, tuning_candidates<float, 2>(), stream);
  const Mesh<float, 2> large = jittered_plane(large_triangle_leg);
  time_case("tuning grid, 2D jittered Kuhn grid, large triangles", large, shape,
            tuning_candidates<float, 2>(), stream);
  time_case("small meshes, 2D jittered Kuhn grid, large triangles", large, shape,
            small_mesh_candidates<float, 2>(), stream);
  for (const int64_t cells : coarse_cells) {
    time_case("small meshes, 3D coarse Kuhn grid", coarse_mesh<3>(cells, coarse_extent),
              cube_shape<3>(coarse_extent), small_mesh_candidates<float, 3>(), stream);
  }
}

void time_cpu() {
  if (const auto atlas = load_samseg_mesh(adult_atlas)) {
    time_cpu_row_solvers("adult atlas", *atlas, template_shape<3>(atlas->positions));
  }
  const GridShape<2> shape = cube_shape<2>(plane_extent);
  time_cpu_row_solvers("2D jittered Kuhn grid, small triangles", jittered_plane(small_triangle_leg),
                       shape);
  time_cpu_row_solvers("2D jittered Kuhn grid, large triangles", jittered_plane(large_triangle_leg),
                       shape);
}

void time_deformation_loop(cudaStream_t stream) {
  const auto start = load_samseg_mesh(mcrib_start);
  const auto end = load_samseg_mesh(mcrib_final);
  if (start && end) {
    std::vector<float> both = start->positions;
    both.insert(both.end(), end->positions.begin(), end->positions.end());
    time_loop("mcrib deformation loop", *start, end->positions, template_shape<3>(both),
              compared_candidates<float, 3>(), stream);
  }
}

void run_time(const std::vector<std::string>& sections, cudaStream_t stream) {
  const auto wanted = [&](const char* section) {
    return sections.empty() ||
           std::find(sections.begin(), sections.end(), section) != sections.end();
  };
  int device = 0;
  k3::check(cudaGetDevice(&device));
  cudaDeviceProp properties{};
  k3::check(cudaGetDeviceProperties(&properties, device));
  std::printf("%s, %d multiprocessors; %d timed repetitions after at least %d untimed\n",
              properties.name, properties.multiProcessorCount, repetitions, warm_up_repetitions);
  if (wanted("launchers")) {
    time_launchers(stream);
  }
  if (wanted("tune")) {
    time_tuning(stream);
  }
  if (wanted("cpu")) {
    time_cpu();
  }
  if (wanted("loop")) {
    time_deformation_loop(stream);
  }
}

}  // namespace

int main(int argc, char** argv) {
  const std::vector<std::string> arguments(argv + 1, argv + argc);
  try {
    cudaStream_t stream = nullptr;
    k3::check(cudaStreamCreate(&stream));
    if (arguments.size() == 1 && arguments[0] == "check") {
      return run_check(stream) ? 0 : 1;
    }
    if (!arguments.empty() && arguments[0] == "time") {
      run_time({arguments.begin() + 1, arguments.end()}, stream);
      return 0;
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "k3_launchers: %s\n", error.what());
    return 1;
  }
  std::fprintf(stderr, "usage: k3_launchers check | time [launchers] [tune] [cpu] [loop]\n");
  return 2;
}
