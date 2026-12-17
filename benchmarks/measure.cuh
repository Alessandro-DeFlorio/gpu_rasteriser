// Shared CUDA benchmark data, reference raster and timing protocol. Not installed.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "cuda_common.cuh"
#include "meshes.hpp"
#include "npz.hpp"
#include "repository.hpp"
#include "tetvox/cpu.hpp"

namespace bench {

using tetvox::GridShape;
using tetvox::Real;
using tetvox::SimplexSetupView;
using tetvox::cuda::detail::check;

// Timed repetitions per case and untimed ones before them (the first launch of a kernel in a
// process loads its module, docs/knowledge/rasteriser-cuda.md).
constexpr int repetitions = 60;
constexpr int warm_up_repetitions = 5;
// The untimed repetitions go on for at least this long, so that an idle GPU or CPU reaches its
// working clock before the first timed one (the laptop GPU idles at 180 MHz).
constexpr double min_warm_up_ms = 1000.0;
// Seed of the order in which we time the variants. Any value does.
constexpr uint64_t order_seed = 13;

// Byte written over the outputs before a checked call, so that a voxel the op leaves unwritten
// shows.
constexpr int poison_byte = 0x5A;

// ---- Device and host storage ----

template <class V>
class DeviceArray {
 public:
  explicit DeviceArray(int64_t count) : count_(count) { check(cudaMalloc(&data_, bytes())); }
  explicit DeviceArray(const std::vector<V>& host)
      : DeviceArray(static_cast<int64_t>(host.size())) {
    check(cudaMemcpy(data_, host.data(), bytes(), cudaMemcpyHostToDevice));
  }
  ~DeviceArray() { cudaFree(data_); }
  DeviceArray(const DeviceArray&) = delete;
  DeviceArray& operator=(const DeviceArray&) = delete;

  V* get() const { return static_cast<V*>(data_); }
  int64_t count() const { return count_; }
  void poison() const { check(cudaMemset(data_, poison_byte, bytes())); }
  std::vector<V> download() const {
    std::vector<V> host(static_cast<std::size_t>(count_));
    check(cudaMemcpy(host.data(), data_, bytes(), cudaMemcpyDeviceToHost));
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

// rasterize of the CPU backend: the reference of every comparison.
template <Real T, std::size_t D>
Raster<T> cpu_reference(HostSetup<T, D>& setup, const GridShape<D>& shape) {
  const auto voxels = static_cast<std::size_t>(num_voxels(shape));
  Raster<T> out{std::vector<int32_t>(voxels), std::vector<T>(voxels * D)};
  tetvox::cpu::rasterize(setup.view(), shape, out.simplex_id.data(), out.bary.data());
  return out;
}

struct Stats {
  double min;
  double median;
  double p95;
};

inline Stats summarize(std::vector<double> samples) {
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
    check(cudaEventCreate(&start_));
    check(cudaEventCreate(&stop_));
  }
  ~EventTimer() {
    cudaEventDestroy(start_);
    cudaEventDestroy(stop_);
  }
  EventTimer(const EventTimer&) = delete;
  EventTimer& operator=(const EventTimer&) = delete;

  template <class Call>
  double operator()(const Call& call) const {
    check(cudaEventRecord(start_, stream_));
    call();
    check(cudaEventRecord(stop_, stream_));
    check(cudaEventSynchronize(stop_));
    float ms = 0;
    check(cudaEventElapsedTime(&ms, start_, stop_));
    return ms;
  }

 private:
  cudaStream_t stream_;
  cudaEvent_t start_{};
  cudaEvent_t stop_{};
};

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

// The tetrahedral mesh of a samseg .npz file of the repository, or nothing, with a message, when
// the file is not there (atlases/ and data/ are local only, ADR 0003).
inline std::optional<Mesh<float, 3>> load_samseg_mesh(const std::string& relative) {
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

// The same mesh with float64 positions.
inline Mesh<double, 3> to_double(const Mesh<float, 3>& mesh) {
  return {std::vector<double>(mesh.positions.begin(), mesh.positions.end()), mesh.simplices};
}

inline constexpr const char* adult_atlas = "atlases/adult_template/atlas_adult.npz";

}  // namespace bench
