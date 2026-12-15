// K3 benchmark (ADR 0010 D4, ADR 0013). Method and results in docs/knowledge/rasteriser-cuda.md.
//   k3_launchers check              shipped and wide batches against the CPU, bit for bit
//   k3_launchers time [launchers] [loop]   shipped configuration, both sections by default
// Cases needing a missing atlas or samseg run are skipped with a message.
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
#include <iterator>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cuda_common.cuh"
#include "k3_launchers.cuh"
#include "meshes.hpp"
#include "npz.hpp"
#include "repository.hpp"
#include "tetvox/cpu.hpp"
#include "tetvox/cuda.hpp"
#include "tetvox/types.hpp"

namespace {

namespace k3 = tetvox::cuda::detail;
using bench::Mesh;
using tetvox::GridShape;
using tetvox::Real;
using tetvox::SimplexSetupView;

// Second size from the phase 2 check. More simplices than threads and an incomplete final
// round in the loop that fills the shared row counts (ADR 0010 D4).
constexpr int wide_batch_simplices = 200;
static_assert(wide_batch_simplices > k3::batch_threads);
using WideLauncher = k3::SimplexBatchLauncher<k3::batch_threads, wide_batch_simplices>;

// ---- Constants of the measurement ----

// Timed repetitions per case and untimed ones before them (the first launch of a kernel in a
// process loads its module, docs/knowledge/rasteriser-cuda.md).
constexpr int repetitions = 60;
constexpr int warm_up_repetitions = 5;
// The untimed repetitions go on for at least this long, so that an idle GPU or CPU reaches its
// working clock before the first timed one (the laptop GPU idles at 180 MHz).
constexpr double min_warm_up_ms = 1000.0;
// Seed of the order in which we time the clears and the full ops. Any value does.
constexpr uint64_t order_seed = 13;
// The deformation loop of examples/python/deformation_loop.py: steps per loop, timed loops per
// run and untimed ones.
constexpr int loop_steps = 100;
constexpr int loop_rounds = 5;
constexpr int loop_warm_up_rounds = 1;

// Byte written over the outputs before a checked call, so that a voxel the op leaves unwritten
// shows.
constexpr int poison_byte = 0x5A;

// Cell size in voxels and jitter of the jittered grids, as in tests/test_raster.py.
constexpr double jittered_cell = 4.0;
constexpr double jitter_fraction = 0.15;
// Shift of the clipped case, in voxels: the grid then cuts the mesh on every side.
constexpr double clipped_shift = -2.5;
constexpr int64_t clipped_margin = 7;
// Side of each coarse cell in the check, in voxels. Long rows exercise repeated work per block.
constexpr double check_coarse_cell = 16.0;

// The 2D timing cases: grid extent and triangle leg lengths in voxels.
constexpr int64_t plane_extent = 4096;
constexpr int64_t small_triangle_leg = 4;
constexpr int64_t large_triangle_leg = 64;
// Extent of the scaled adult atlas case.
constexpr int64_t scaled_extent = 256;
// Coarse cases in both modes: Kuhn grids of 1 and 2^D cubes covering the whole grid, that is 6 and
// 48 tetrahedra on coarse_extent^3 voxels and 2 and 8 triangles on plane_extent^2. Few simplices
// with many rows each, where taking whole simplices balances worst; the triangles also have the
// longest rows (R3, open question 3).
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

// ---- Check mode ----

// Whether the launcher's locate and rasterize equal the CPU reference bit for bit.
template <class Launch, Real T, std::size_t D>
bool matches_reference(const DeviceSetup<T, D>& setup, const GridShape<D>& shape,
                       const Raster<T>& reference, cudaStream_t stream) {
  const DeviceArray<int32_t> simplex_id(num_voxels(shape));
  const DeviceArray<T> bary(num_voxels(shape) * static_cast<int64_t>(D));
  simplex_id.poison();
  k3::raster<Launch, false, T, D>(setup.view(), shape, simplex_id.get(), nullptr, stream);
  k3::check(cudaStreamSynchronize(stream));
  const bool located = same_bits(simplex_id.download(), reference.simplex_id);
  simplex_id.poison();
  bary.poison();
  k3::raster<Launch, true>(setup.view(), shape, simplex_id.get(), bary.get(), stream);
  k3::check(cudaStreamSynchronize(stream));
  return located && same_bits(simplex_id.download(), reference.simplex_id) &&
         same_bits(bary.download(), reference.bary);
}

// Occupancy depends on the device, dtype, dimension and whether the op writes barycentrics.
template <class Launch, Real T, std::size_t D>
int capacity() {
  return std::max(Launch::template resident<false, T, D>(),
                  Launch::template resident<true, T, D>());
}

// Smallest Kuhn grid with at least the requested number of simplices (D! per cell).
template <std::size_t D>
int64_t cells_for(int64_t simplices) {
  int64_t per_cell = 1;
  for (std::size_t d = 2; d <= D; ++d) {
    per_cell *= d;
  }
  if constexpr (D == 1) {
    return simplices;
  }
  int64_t cells = 1;
  while (per_cell * bench::power<D>(cells) < simplices) {
    ++cells;
  }
  return cells;
}

// Compares both batch sizes with the CPU rasterize on one mesh and grid; prints the failures.
template <Real T, std::size_t D>
bool check_case(const std::string& name, const Mesh<T, D>& mesh, const GridShape<D>& shape,
                cudaStream_t stream) {
  HostSetup<T, D> host = cpu_setup(mesh);
  const Raster<T> reference = cpu_reference(host, shape);
  const auto owned = std::count_if(reference.simplex_id.begin(), reference.simplex_id.end(),
                                   [](int32_t id) { return id >= 0; });
  bool ok = owned > 0;  // a reference that owns nothing would check nothing
  const DeviceSetup<T, D> setup(host);
  if (!matches_reference<k3::Launcher>(setup, shape, reference, stream)) {
    std::printf("  MISMATCH %s: shipped launcher\n", name.c_str());
    ok = false;
  }
  if (!matches_reference<WideLauncher>(setup, shape, reference, stream)) {
    std::printf("  MISMATCH %s: wide batch\n", name.c_str());
    ok = false;
  }
  std::printf("%s %dD %s %s: %lld simplices, grid %s, %lld owned voxels\n", ok ? "ok  " : "FAIL",
              static_cast<int>(D), dtype_name<T>(), name.c_str(),
              static_cast<long long>(mesh.num_simplices()), to_string(shape).c_str(),
              static_cast<long long>(owned));
  return ok;
}

template <Real T, std::size_t D>
bool check_dimension(cudaStream_t stream) {
  // Both kernels of both configurations must reach their full batches on the centred grid.
  const int64_t shipped = capacity<k3::Launcher, T, D>();
  const int64_t wide = capacity<WideLauncher, T, D>();
  const int64_t centred_cells =
      cells_for<D>(k3::min_batches_per_block *
                   std::max(shipped * k3::Launcher::max_batch, wide * WideLauncher::max_batch));
  // Exercise an intermediate batch on the jittered meshes and a single simplex on the coarse one.
  constexpr int reduced_batch = 3;  // odd batch from the phase 2 check
  const int64_t jittered_cells = cells_for<D>(shipped * k3::min_batches_per_block * reduced_batch);
  const auto jittered_extent = static_cast<int64_t>(jittered_cell) * jittered_cells;
  bool ok = check_case("Kuhn grid on voxel centres", bench::kuhn_grid<T, D>(centred_cells, 1.0, 0),
                       cube_shape<D>(centred_cells + 1), stream);
  Mesh<T, D> jittered =
      bench::kuhn_grid<T, D>(jittered_cells, jittered_cell, jitter_fraction * jittered_cell);
  ok &= check_case("jittered Kuhn grid", jittered, cube_shape<D>(jittered_extent + 1), stream);
  for (T& coordinate : jittered.positions) {
    coordinate += static_cast<T>(clipped_shift);
  }
  ok &= check_case("jittered Kuhn grid, clipped", jittered,
                   cube_shape<D>(jittered_extent - clipped_margin), stream);
  // One cube has at most 3! simplices, so even a single resident block must take batches of
  // one. Two cubes per axis add an interior vertex that can move under jitter.
  static_assert(k3::min_batches_per_block >= 6);
  for (const int64_t cells : coarse_cells) {
    const auto side = static_cast<int64_t>(check_coarse_cell) * cells;
    ok &= check_case(
        "coarse Kuhn grid",
        bench::kuhn_grid<T, D>(cells, check_coarse_cell, jitter_fraction * check_coarse_cell),
        cube_shape<D>(side + 1), stream);
  }
  return ok;
}

bool run_check(cudaStream_t stream) {
  bool ok = check_dimension<float, 1>(stream);
  ok &= check_dimension<float, 2>(stream);
  ok &= check_dimension<float, 3>(stream);
  ok &= check_dimension<double, 1>(stream);
  ok &= check_dimension<double, 2>(stream);
  ok &= check_dimension<double, 3>(stream);
  std::printf(ok ? "both batch sizes match the CPU rasterize bit for bit\n"
                 : "some batches differ from the CPU rasterize\n");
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
// queues. A call's waits are included.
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

// Time the public ops and the clears alone (an empty mesh) in random order each round.
template <Real T, std::size_t D>
void time_case(const std::string& name, const Mesh<T, D>& mesh, const GridShape<D>& shape,
               cudaStream_t stream) {
  HostSetup<T, D> host = cpu_setup(mesh);
  const Raster<T> reference = cpu_reference(host, shape);
  const DeviceSetup<T, D> setup(host);
  const auto owned = std::count_if(reference.simplex_id.begin(), reference.simplex_id.end(),
                                   [](int32_t id) { return id >= 0; });
  std::printf("\n%s: %lld simplices, grid %s, %lld owned voxels, %s\n", name.c_str(),
              static_cast<long long>(mesh.num_simplices()), to_string(shape).c_str(),
              static_cast<long long>(owned), dtype_name<T>());
  if (!matches_reference<k3::Launcher>(setup, shape, reference, stream)) {
    throw std::runtime_error("K3 differs from the CPU rasterize on " + name);
  }

  const DeviceArray<int32_t> simplex_id(num_voxels(shape));
  const DeviceArray<T> bary(num_voxels(shape) * static_cast<int64_t>(D));
  const EventTimer timer(stream);
  constexpr const char* names[] = {"clear only", "simplex batches"};
  constexpr std::size_t n = std::size(names);
  std::vector<std::vector<double>> locate_ms(n), rasterize_ms(n), returned_ms(n);
  for_each_round(n, warm_up_repetitions, repetitions, [&](std::size_t c, bool timed) {
    auto s = setup.view();
    if (c == 0) {
      s.num_simplices = 0;
    }
    const double locate = timer([&] { tetvox::cuda::locate(s, shape, simplex_id.get(), stream); });
    double returned = 0;  // host time until rasterize returns; its queued work may still run
    const double rasterize = timer([&] {
      returned =
          host_ms([&] { tetvox::cuda::rasterize(s, shape, simplex_id.get(), bary.get(), stream); });
    });
    if (timed) {
      locate_ms[c].push_back(locate);
      rasterize_ms[c].push_back(rasterize);
      returned_ms[c].push_back(returned);
    }
  });
  std::printf("| %-48s | locate min, median, p95 | rasterize min, median, p95 | returns |\n", "ms");
  for (std::size_t c = 0; c < n; ++c) {
    std::printf("| %-48s |", names[c]);
    print_stats(summarize(locate_ms[c]));
    print_stats(summarize(rasterize_ms[c]));
    std::printf(" %7.3f |\n", summarize(returned_ms[c]).median);
  }
  std::fflush(stdout);
}

// The deformation loop of examples/python/deformation_loop.py on the device: at step i of
// loop_steps the positions are (1 − s)·start + s·final, s = i / loop_steps, and the step runs
// setup_simplices and rasterize into the same buffers. Reports the device time of a
// step and the host time of a whole loop per step; the loop waits only where the ops do.
template <Real T, std::size_t D>
void time_loop(const std::string& name, const Mesh<T, D>& start,
               const std::vector<T>& final_positions, const GridShape<D>& shape,
               cudaStream_t stream) {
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

  const auto step = [&](int i) {
    const tetvox::MeshView<T, D> mesh{positions[static_cast<std::size_t>(i)]->get(),
                                      simplices.get(), start.num_vertices(), start.num_simplices()};
    tetvox::cuda::setup_simplices(mesh, tetvox::default_snap_bits, setup.view(), stream);
    tetvox::cuda::rasterize(setup.view(), shape, simplex_id.get(), bary.get(), stream);
  };

  std::vector<double> step_ms, loop_ms;
  for_each_round(1, loop_warm_up_rounds, loop_rounds, [&](std::size_t, bool timed) {
    std::vector<double> steps;
    for (int i = 0; i < loop_steps; ++i) {
      steps.push_back(timer([&] { step(i); }));
    }
    const double loop = host_ms([&] {
      for (int i = 0; i < loop_steps; ++i) {
        step(i);
      }
      k3::check(cudaStreamSynchronize(stream));
    });
    if (!same_bits(simplex_id.download(), reference.simplex_id) ||
        !same_bits(bary.download(), reference.bary)) {
      throw std::runtime_error("K3 differs from the CPU at the last step");
    }
    if (timed) {
      step_ms.insert(step_ms.end(), steps.begin(), steps.end());
      loop_ms.push_back(loop / loop_steps);
    }
  });
  std::printf("\n%s: %d steps of setup_simplices + rasterize, %lld simplices, grid %s\n",
              name.c_str(), loop_steps, static_cast<long long>(start.num_simplices()),
              to_string(shape).c_str());
  std::printf("| step min, median, p95   | loop per step min, median, p95 |\n|");
  print_stats(summarize(step_ms));
  print_stats(summarize(loop_ms));
  std::printf("\n");
}

// The tetrahedral mesh of a samseg .npz file of the repository, or nothing, with a message, when
// the file is not there (atlases/ and data/ are local only, ADR 0003).
std::optional<Mesh<float, 3>> load_samseg_mesh(const std::string& relative) {
  const std::filesystem::path file = std::filesystem::path(bench::repository) / relative;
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
  if (const auto atlas = load_samseg_mesh(adult_atlas)) {
    const GridShape<3> shape = template_shape<3>(atlas->positions);
    time_case("adult atlas, template grid", *atlas, shape, stream);
    time_case("adult atlas, template grid", to_double(*atlas), shape, stream);
    const GridShape<3> scaled = cube_shape<3>(scaled_extent);
    time_case("adult atlas, scaled", scaled_to(*atlas, scaled), scaled, stream);
  }
  for (const int64_t cells : coarse_cells) {
    time_case("3D coarse Kuhn grid", coarse_mesh<3>(cells, coarse_extent),
              cube_shape<3>(coarse_extent), stream);
  }
  const GridShape<2> shape = cube_shape<2>(plane_extent);
  time_case("2D jittered Kuhn grid, small triangles", jittered_plane(small_triangle_leg), shape,
            stream);
  time_case("2D jittered Kuhn grid, large triangles", jittered_plane(large_triangle_leg), shape,
            stream);
  for (const int64_t cells : coarse_cells) {
    time_case("2D coarse Kuhn grid", coarse_mesh<2>(cells, plane_extent), shape, stream);
  }
}

void time_deformation_loop(cudaStream_t stream) {
  const auto start = load_samseg_mesh(mcrib_start);
  const auto end = load_samseg_mesh(mcrib_final);
  if (start && end) {
    if (start->positions.size() != end->positions.size() || start->simplices != end->simplices) {
      throw std::runtime_error("mcrib start and final meshes have different topology");
    }
    std::vector<float> both = start->positions;
    both.insert(both.end(), end->positions.begin(), end->positions.end());
    time_loop("mcrib deformation loop", *start, end->positions, template_shape<3>(both), stream);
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
  if (wanted("loop")) {
    time_deformation_loop(stream);
  }
}

}  // namespace

int main(int argc, char** argv) {
  const std::vector<std::string> arguments(argv + 1, argv + argc);
  const bool check = arguments.size() == 1 && arguments[0] == "check";
  const bool time = !arguments.empty() && arguments[0] == "time" &&
                    std::all_of(arguments.begin() + 1, arguments.end(), [](const auto& section) {
                      return section == "launchers" || section == "loop";
                    });
  if (!check && !time) {
    std::fprintf(stderr, "usage: k3_launchers check | time [launchers] [loop]\n");
    return 2;
  }
  try {
    cudaStream_t stream = nullptr;
    k3::check(cudaStreamCreate(&stream));
    int result = 0;
    if (check) {
      result = run_check(stream) ? 0 : 1;
    } else {
      run_time({arguments.begin() + 1, arguments.end()}, stream);
    }
    k3::check(cudaStreamDestroy(stream));
    return result;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "k3_launchers: %s\n", error.what());
    return 1;
  }
}
