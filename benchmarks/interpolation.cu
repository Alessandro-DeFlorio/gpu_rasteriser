// Time the public forward op, a float32 control with double accumulation, and the public
// gradient ops 8-11. The control is the CPU loop body at one thread per sample. It differed
// from the public op only in Accum until the public kernels got their own thread mappings
// (docs/knowledge/rasteriser-cuda.md, "Kernel tuning of ops 7–9"). Setup, rasterisation, the
// caller's allocations, transfers and comparisons are outside the event timings. The double
// temporaries allocated by float32 ops 8, 10 and 11 are inside them.
#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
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
// Seed of the upstream gradients, apart from value_seed so that the vertex values keep
// their Phase 3A draws. Any value does.
constexpr uint64_t upstream_seed = 20261217;

// The host raster and the device inputs that the forward and gradient measurements share.
template <Real T>
struct Workload {
  Workload(const bench::Mesh<T, 3>& mesh, const tetvox::GridShape<3>& shape,
           const std::vector<T>& vertex_values, int64_t num_channels)
      : setup(bench::cpu_setup(mesh)),
        record(setup.view()),
        raster(bench::cpu_reference(setup, shape)),
        values(vertex_values),
        channels(num_channels),
        samples(static_cast<int64_t>(raster.simplex_id.size())),
        host{mesh.simplices.data(), mesh.num_vertices(), mesh.num_simplices()},
        ids(raster.simplex_id),
        simplices(mesh.simplices),
        bary(raster.bary),
        vertices(vertex_values),
        device{simplices.get(), host.num_vertices, host.num_simplices} {}

  bench::HostSetup<T, 3> setup;
  tetvox::SimplexSetupView<T, 3> record;
  bench::Raster<T> raster;
  const std::vector<T>& values;  // (num_vertices, channels)
  int64_t channels;
  int64_t samples;
  tetvox::ConnectivityView<3> host;
  DeviceArray<int32_t> ids, simplices;
  DeviceArray<T> bary, vertices;
  tetvox::ConnectivityView<3> device;
};

// Interleave the variants in shuffled order to spread clock drift across them.
template <class Variant, class Launch>
void time_variants(std::vector<Variant>& cases, const Launch& launch, cudaStream_t stream) {
  const bench::EventTimer timer(stream);
  bench::for_each_round(cases.size(), bench::warm_up_repetitions, bench::repetitions,
                        [&](std::size_t i, bool timed) {
                          const double ms = timer([&] { launch(cases[i]); });
                          if (timed) {
                            cases[i].times.push_back(ms);
                          }
                        });
}

struct Error {
  double worst;
  double rel_l2;
};

template <Real T>
Error compare(const std::vector<T>& result, const std::vector<T>& reference) {
  double worst = 0, squared = 0, norm = 0;
  for (std::size_t i = 0; i < result.size(); ++i) {
    const double expected = reference[i];
    const double delta = result[i] - expected;
    worst = std::max(worst, std::abs(delta));
    squared += delta * delta;
    norm += expected * expected;
  }
  if (!std::isfinite(squared) || norm == 0) {
    throw std::runtime_error("invalid comparison with the CPU");
  }
  return {worst, std::sqrt(squared / norm)};
}

// One table row. Ops 8, 10 and 11 issue atomic updates.
template <Real T>
void print_row(const Workload<T>& work, ChannelLayout layout, const char* op,
               const std::vector<double>& times, Error error,
               std::optional<int64_t> updates = std::nullopt) {
  const auto stats = bench::summarize(times);
  std::printf("%-7s %8lld %2lld %-5s %-15s %8.3f %8.3f %10.3e %10.3e %11s\n",
              bench::dtype_name<T>(), static_cast<long long>(work.samples),
              static_cast<long long>(work.channels),
              layout == ChannelLayout::last ? "last" : "first", op, stats.median, stats.p95,
              error.worst, error.rel_l2, updates ? std::to_string(*updates).c_str() : "-");
}

template <Real T>
void measure_forward(const Workload<T>& work, cudaStream_t stream) {
  const DeviceArray<T> out(work.samples * work.channels);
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
          work.ids.get(), work.bary.get(), work.device, work.vertices.get(), work.samples,
          work.channels, v.layout, out.get());
      tetvox::cuda::detail::for_each(work.samples, body, stream);
    } else {
      tetvox::cuda::interpolate(work.ids.get(), work.bary.get(), work.device, work.vertices.get(),
                                work.samples, work.channels, v.layout, out.get(), stream);
    }
  };
  time_variants(cases, launch, stream);

  std::vector<T> reference(work.samples * work.channels);
  for (const auto& v : cases) {
    tetvox::cpu::interpolate(work.raster.simplex_id.data(), work.raster.bary.data(), work.host,
                             work.values.data(), work.samples, work.channels, v.layout,
                             reference.data());
    out.poison();
    launch(v);
    bench::check(cudaStreamSynchronize(stream));
    print_row(work, v.layout, v.widen ? "widened" : "forward", v.times,
              compare(out.download(), reference));
  }
}

// The update count reported for op 8: C (D + 1) atomic additions for every owned sample with a
// nonzero upstream vector. The kernel issues fewer when single components of such a vector are
// zero and the weights finite. The dense upstream field used here has no such components.
template <Real T>
int64_t issued_updates(const Workload<T>& work, const std::vector<T>& upstream,
                       ChannelLayout layout) {
  const auto strides =
      tetvox::detail::check_interpolation(work.host, work.samples, work.channels, layout);
  int64_t active = 0;
  for (int64_t i = 0; i < work.samples; ++i) {
    active += work.raster.simplex_id[i] >= 0 &&
              !tetvox::detail::zero_upstream(upstream.data(), strides, i, work.channels);
  }
  return active * work.channels * (3 + 1);  // D + 1 corners of a tetrahedron.
}

// Feed the checked op 9 result to op 10. Keep a fixed copy of its moments for op 11
// so every timing, CPU comparison and update count refers to exactly the same inputs.
template <Real T>
void measure_geometry(const Workload<T>& work, ChannelLayout layout,
                      const DeviceArray<T>& grad_bary, cudaStream_t stream) {
  constexpr int64_t dim = 3;  // Both benchmark meshes are tetrahedral.
  constexpr int64_t width = (dim + 1) * dim;
  const auto& host = work.setup;
  const DeviceArray<int64_t> normals(host.normals), offsets(host.offsets), lo(host.box_lo),
      hi(host.box_hi);
  const DeviceArray<T> fractions(host.fractions), scale(host.bary_scale);
  const DeviceArray<tetvox::SimplexStatus> status(host.status);
  const tetvox::SimplexSetupView<T, 3> setup{status.count(),  normals.get(), offsets.get(),
                                             fractions.get(), scale.get(),   lo.get(),
                                             hi.get(),        status.get()};
  const DeviceArray<T> moments(work.host.num_simplices * width);
  const DeviceArray<T> positions(work.host.num_vertices * dim);
  const auto reduce = [&] {
    tetvox::cuda::simplex_moments(setup, work.ids.get(), work.bary.get(), grad_bary.get(),
                                  work.samples, moments.get(), stream);
  };
  moments.poison();
  reduce();
  bench::check(cudaStreamSynchronize(stream));
  const auto m = moments.download();
  const DeviceArray<T> fixed(m);
  const auto scatter = [&] {
    tetvox::cuda::vertex_grad(setup, work.device, fixed.get(), positions.get(), stream);
  };
  positions.poison();
  scatter();
  bench::check(cudaStreamSynchronize(stream));

  const auto grad = grad_bary.download();
  std::vector<T> reference(m.size());
  tetvox::cpu::simplex_moments(work.record, work.raster.simplex_id.data(), work.raster.bary.data(),
                               grad.data(), work.samples, reference.data());
  const auto moments_error = compare(m, reference);
  reference.resize(positions.count());
  tetvox::cpu::vertex_grad(work.record, work.host, m.data(), reference.data());
  const auto positions_error = compare(positions.download(), reference);

  int64_t samples = 0, corners = 0;
  for (int64_t i = 0; i < work.samples; ++i) {
    samples += work.raster.simplex_id[i] >= 0 &&
               !tetvox::detail::zero_upstream(grad.data(), {dim, 1}, i, dim);
  }
  for (int64_t s = 0; s < work.host.num_simplices; ++s) {
    if (host.status[s] == tetvox::SimplexStatus::ok) {
      for (int64_t j = 0; j <= dim; ++j) {
        corners += !tetvox::detail::zero_upstream(m.data() + s * width, {dim, 1}, j, dim);
      }
    }
  }

  struct Variant {
    bool positions;
    std::vector<double> times;
  };
  std::vector<Variant> cases{{false, {}}, {true, {}}};
  time_variants(cases, [&](const Variant& v) { v.positions ? scatter() : reduce(); }, stream);
  print_row(work, layout, "simplex_moments", cases[0].times, moments_error, samples * width);
  print_row(work, layout, "vertex_grad", cases[1].times, positions_error, corners * dim);
}

// upstream holds samples * channels elements, read as (samples, channels) or
// (channels, samples). The two layouts are therefore different dense fields.
template <Real T>
void measure_gradients(const Workload<T>& work, const std::vector<T>& upstream,
                       cudaStream_t stream) {
  const DeviceArray<T> grad_field(upstream);
  const DeviceArray<T> grad_values(work.host.num_vertices * work.channels);
  const DeviceArray<T> grad_bary(work.samples * 3);
  struct Variant {
    ChannelLayout layout;
    bool scatter;  // Op 8, otherwise op 9.
    std::vector<double> times;
  };
  std::vector<Variant> cases;
  for (auto layout : {ChannelLayout::last, ChannelLayout::first}) {
    cases.push_back({layout, true, {}});
    cases.push_back({layout, false, {}});
  }
  const auto launch = [&](const Variant& v) {
    if (v.scatter) {
      tetvox::cuda::interpolate_vjp_values(work.ids.get(), work.bary.get(), work.device,
                                           grad_field.get(), work.samples, work.channels, v.layout,
                                           grad_values.get(), stream);
    } else {
      tetvox::cuda::interpolate_vjp_bary(work.ids.get(), work.device, work.vertices.get(),
                                         grad_field.get(), work.samples, work.channels, v.layout,
                                         grad_bary.get(), stream);
    }
  };
  time_variants(cases, launch, stream);

  std::vector<T> reference;
  for (const auto& v : cases) {
    const auto& out = v.scatter ? grad_values : grad_bary;
    reference.resize(out.count());
    if (v.scatter) {
      tetvox::cpu::interpolate_vjp_values(work.raster.simplex_id.data(), work.raster.bary.data(),
                                          work.host, upstream.data(), work.samples, work.channels,
                                          v.layout, reference.data());
    } else {
      tetvox::cpu::interpolate_vjp_bary(work.raster.simplex_id.data(), work.host,
                                        work.values.data(), upstream.data(), work.samples,
                                        work.channels, v.layout, reference.data());
    }
    out.poison();
    launch(v);
    bench::check(cudaStreamSynchronize(stream));
    const auto error = compare(out.download(), reference);
    if (v.scatter) {
      print_row(work, v.layout, "vjp_values", v.times, error,
                issued_updates(work, upstream, v.layout));
    } else {
      print_row(work, v.layout, "vjp_bary", v.times, error);
      measure_geometry(work, v.layout, grad_bary, stream);
    }
  }
}

template <Real T>
void measure(const bench::Mesh<T, 3>& mesh, const tetvox::GridShape<3>& shape,
             const std::vector<T>& values, const std::vector<T>& upstream, int64_t channels,
             cudaStream_t stream) {
  const Workload<T> work(mesh, shape, values, channels);
  measure_forward(work, stream);
  measure_gradients(work, upstream, stream);
  std::fflush(stdout);
}

void both_dtypes(const bench::Mesh<float, 3>& mesh, const tetvox::GridShape<3>& shape,
                 const std::vector<float>& values, int64_t channels, cudaStream_t stream) {
  std::mt19937_64 rng(upstream_seed);
  std::vector<float> upstream(bench::num_voxels(shape) * channels);
  for (auto& u : upstream) {
    u = static_cast<float>(2 * bench::uniform01(rng) - 1);
  }
  measure(mesh, shape, values, upstream, channels, stream);
  measure(bench::to_double(mesh), shape, std::vector<double>(values.begin(), values.end()),
          std::vector<double>(upstream.begin(), upstream.end()), channels, stream);
}

void run(cudaStream_t stream) {
  int device;
  bench::check(cudaGetDevice(&device));
  cudaDeviceProp properties{};
  bench::check(cudaGetDeviceProperties(&properties, device));
  std::printf("%s, CUDA event ms, %d timed rounds, errors vs CPU\n", properties.name,
              bench::repetitions);
  std::printf(
      "dtype    samples  C axis  op                median      p95    max_abs     rel_l2     "
      "updates\n");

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

int main(int argc, char** argv) {
  try {
    if (argc > 2 || (argc == 2 && std::string(argv[1]) != "--retain-pool")) {
      throw std::invalid_argument("usage: interpolation [--retain-pool]");
    }
    // Benchmark process only. Keep the same event synchronizations in both runs.
    int device;
    bench::check(cudaGetDevice(&device));
    cudaMemPool_t pool;
    bench::check(cudaDeviceGetDefaultMemPool(&pool, device));
    uint64_t threshold = UINT64_MAX;
    if (argc == 2) {
      bench::check(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold));
    }
    bench::check(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold));
    std::printf("pool release threshold: %llu bytes\n", static_cast<unsigned long long>(threshold));
    cudaStream_t stream;
    bench::check(cudaStreamCreate(&stream));
    run(stream);
    bench::check(cudaStreamDestroy(stream));
    uint64_t peak, reserved;
    bench::check(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &peak));
    bench::check(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved));
    std::printf("pool peak used: %llu bytes, retained: %llu bytes\n",
                static_cast<unsigned long long>(peak), static_cast<unsigned long long>(reserved));
  } catch (const std::exception& error) {
    std::fprintf(stderr, "interpolation: %s\n", error.what());
    return 1;
  }
}
