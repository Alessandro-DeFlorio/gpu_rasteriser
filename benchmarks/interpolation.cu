// Phase 3A. Time the public forward op and a float32 control differing only in Accum.
// Setup, rasterisation, allocation, transfers and comparisons are outside the event timings.
#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <vector>

#include "interpolation_common.hpp"
#include "measure.cuh"
#include "tetvox/cuda.hpp"

namespace {

using bench::DeviceArray;
using tetvox::ChannelLayout;
using tetvox::Real;

// The synthetic workload fits small GPUs. Use the same cell size and jitter as the K3 tests.
constexpr int64_t cells = 16;
constexpr int64_t cell_size = 4;
constexpr double jitter = 0.15 * cell_size;
constexpr int64_t atlas_channels = 44;
constexpr uint64_t value_seed = 20261216;  // R6 seed for repeatability.

template <Real T>
void measure(const bench::Mesh<T, 3>& mesh, const tetvox::GridShape<3>& shape,
             const std::vector<T>& values, int64_t channels, cudaStream_t stream) {
  auto setup = bench::cpu_setup(mesh);
  const auto raster = bench::cpu_reference(setup, shape);
  const DeviceArray<int32_t> ids(raster.simplex_id), simplices(mesh.simplices);
  const DeviceArray<T> bary(raster.bary), vertices(values);
  const int64_t samples = ids.count();
  const tetvox::ConnectivityView<3> host{mesh.simplices.data(), mesh.num_vertices(),
                                         mesh.num_simplices()};
  const tetvox::ConnectivityView<3> device{simplices.get(), host.num_vertices, host.num_simplices};
  DeviceArray<T> out(samples * channels);

  // Interleave both layouts and arithmetic choices to spread clock drift across variants.
  struct Variant {
    ChannelLayout layout;
    bool widen;
    std::vector<double> times;
  };
  std::vector<Variant> cases;
  for (auto layout : {ChannelLayout::last, ChannelLayout::first}) {
    cases.push_back({layout, false, {}});
    if constexpr (std::same_as<T, float>) {
      cases.push_back({layout, true, {}});
    }
  }
  const auto launch = [&](const Variant& v) {
    if (v.widen) {
      const auto body = tetvox::detail::make_interpolator<double>(
          ids.get(), bary.get(), device, vertices.get(), samples, channels, v.layout, out.get());
      tetvox::cuda::detail::for_each(samples, body, stream);
    } else {
      tetvox::cuda::interpolate(ids.get(), bary.get(), device, vertices.get(), samples, channels,
                                v.layout, out.get(), stream);
    }
  };
  const bench::EventTimer timer(stream);
  bench::for_each_round(cases.size(), bench::warm_up_repetitions, bench::repetitions,
                        [&](std::size_t i, bool timed) {
                          const double ms = timer([&] { launch(cases[i]); });
                          if (timed) {
                            cases[i].times.push_back(ms);
                          }
                        });

  std::vector<T> reference(samples * channels);
  for (const auto& v : cases) {
    tetvox::cpu::interpolate(raster.simplex_id.data(), raster.bary.data(), host, values.data(),
                             samples, channels, v.layout, reference.data());
    out.poison();
    launch(v);
    bench::check(cudaStreamSynchronize(stream));
    const auto result = out.download();
    double worst = 0, squared = 0, norm = 0;
    for (std::size_t i = 0; i < result.size(); ++i) {
      const double expected = reference[i];
      const double delta = result[i] - expected;
      worst = std::max(worst, std::abs(delta));
      squared += delta * delta;
      norm += expected * expected;
    }
    if (!std::isfinite(squared) || norm == 0) {
      throw std::runtime_error("invalid field comparison");
    }
    const auto stats = bench::summarize(v.times);
    std::printf("%-7s %8lld %2lld %-5s %-7s %8.3f %8.3f %10.3e %10.3e\n", bench::dtype_name<T>(),
                static_cast<long long>(samples), static_cast<long long>(channels),
                v.layout == ChannelLayout::last ? "last" : "first", v.widen ? "widened" : "native",
                stats.median, stats.p95, worst, std::sqrt(squared / norm));
  }
  std::fflush(stdout);
}

void both_dtypes(const bench::Mesh<float, 3>& mesh, const tetvox::GridShape<3>& shape,
                 const std::vector<float>& values, int64_t channels, cudaStream_t stream) {
  measure(mesh, shape, values, channels, stream);
  measure(bench::to_double(mesh), shape, std::vector<double>(values.begin(), values.end()),
          channels, stream);
}

void run(cudaStream_t stream) {
  int device;
  bench::check(cudaGetDevice(&device));
  cudaDeviceProp properties{};
  bench::check(cudaGetDeviceProperties(&properties, device));
  std::printf("%s, CUDA event ms, %d timed rounds, errors vs CPU\n", properties.name,
              bench::repetitions);
  std::printf("dtype    samples  C axis  math      median      p95    max_abs     rel_l2\n");

  const auto mesh = bench::kuhn_grid<float, 3>(cells, cell_size, jitter);
  tetvox::GridShape<3> shape;
  shape.fill(cells * cell_size);
  std::mt19937_64 rng(value_seed);
  // Scalar field, merged class count and the full adult atlas width.
  constexpr int64_t channel_counts[] = {1, 7, atlas_channels};
  for (const int64_t channels : channel_counts) {
    std::vector<float> values(mesh.num_vertices() * channels);
    for (auto& value : values) {
      value = static_cast<float>(2 * bench::uniform01(rng) - 1);
    }
    both_dtypes(mesh, shape, values, channels, stream);
  }

  if (const auto atlas = bench::load_samseg_mesh(bench::adult_atlas)) {
    const auto file = std::filesystem::path(bench::repository) / bench::adult_atlas;
    const auto priors = bench::read_npz_array<float>(file, "alphas");
    if (priors.shape != std::vector<int64_t>{atlas->num_vertices(), atlas_channels}) {
      throw std::runtime_error("unexpected adult atlas alpha shape");
    }
    both_dtypes(*atlas, bench::template_shape<3>(atlas->positions), priors.data, atlas_channels,
                stream);
  }
}

}  // namespace

int main() {
  try {
    cudaStream_t stream;
    bench::check(cudaStreamCreate(&stream));
    run(stream);
    bench::check(cudaStreamDestroy(stream));
  } catch (const std::exception& error) {
    std::fprintf(stderr, "interpolation: %s\n", error.what());
    return 1;
  }
}
