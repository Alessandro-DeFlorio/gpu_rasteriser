// Phase 3D controls only. All variants use identical inputs, storage and waits.
// No candidate is part of the installed library or its dispatch.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "interpolation_kernels.cuh"
#include "measure.cuh"

namespace {

using bench::DeviceArray;
using tetvox::Real;
namespace gpu = tetvox::cuda;
constexpr int dim = 3;
constexpr int width = (dim + 1) * dim;
constexpr int min_group = 8;         // R6 D7.
constexpr int sparse_stride = 64;    // Keep one simplex per 64 to model sparse op 11.
constexpr uint64_t seed = 20261216;  // Same seed as the public benchmark.

enum class Mode { time, check };

template <Real T, std::size_t N, class Launch>
void compare(Mode mode, const char* label, const std::array<const char*, N>& names,
             const DeviceArray<T>& out, const std::vector<T>& cpu, const Launch& launch) {
  if (mode == Mode::check) {
    for (std::size_t i = 0; i < N; ++i) {
      out.poison();
      launch(i);
      if (out.download() != cpu) {
        std::fprintf(stderr, "%s %s %s\n", bench::dtype_name<T>(), label, names[i]);
        throw std::runtime_error("expected exact agreement on dyadic inputs");
      }
    }
    return;
  }
  const bench::EventTimer timer(nullptr);
  std::array<std::vector<double>, N> times;
  bench::for_each_round(N, bench::warm_up_repetitions, bench::repetitions,
                        [&](std::size_t i, bool timed) {
                          const double ms = timer([&] { launch(i); });
                          if (timed) times[i].push_back(ms);
                        });
  for (std::size_t i = 0; i < N; ++i) {
    out.poison();
    launch(i);
    const auto got = out.download();
    double error = 0, norm = 0, worst = 0;
    for (std::size_t j = 0; j < got.size(); ++j) {
      const double x = cpu[j], diff = x - got[j];
      worst = std::max(worst, std::abs(diff));
      error += diff * diff;
      norm += x * x;
    }
    if (!std::isfinite(error) || norm == 0) throw std::runtime_error("invalid control output");
    const auto stats = bench::summarize(times[i]);
    std::printf("%-8s %-16s %-12s %9.4f %9.4f %10.3e %10.3e\n", bench::dtype_name<T>(), label,
                names[i], stats.median, stats.p95, worst, std::sqrt(error / norm));
  }
  std::fflush(stdout);
}

template <Real T>
std::vector<T> random_values(Mode mode, int64_t size, std::mt19937_64& rng) {
  std::vector<T> data(size);
  for (auto& x : data) {
    x = static_cast<T>(2 * bench::uniform01(rng) - 1);
    // In check mode use {-1, 0, 1}. The 8192-term dot products and sparse
    // scatters on the small integer grid then fit even the float32 significand.
    if (mode == Mode::check) x = std::round(x);
  }
  return data;
}

template <Real T>
void wide_channels(Mode mode) {
  // R6 D6 case: 1024 samples with channels last. Keep the CPU input small
  // by sampling only part of one Kuhn cube.
  constexpr int channels = 8192;
  constexpr tetvox::GridShape<3> shape{8, 8, 16};
  const auto mesh = bench::kuhn_grid<T, 3>(1, shape[2], 0);
  auto setup = bench::cpu_setup(mesh);
  const auto raster = bench::cpu_reference(setup, shape);
  const int64_t n = bench::num_voxels(shape);
  std::mt19937_64 rng(seed);
  const auto values = random_values<T>(mode, mesh.num_vertices() * channels, rng);
  const auto grad = random_values<T>(mode, n * channels, rng);
  const DeviceArray<int32_t> ids(raster.simplex_id), cells(mesh.simplices);
  const DeviceArray<T> v(values), u(grad), out(n * dim);
  tetvox::ConnectivityView<3> c{mesh.simplices.data(), mesh.num_vertices(), mesh.num_simplices()};
  std::vector<T> cpu(out.count());
  constexpr auto last = tetvox::ChannelLayout::last;
  tetvox::cpu::interpolate_vjp_bary(raster.simplex_id.data(), c, values.data(), grad.data(), n,
                                    channels, last, cpu.data());
  c.simplices = cells.get();
  const auto lanes = [&]<int K>() {
    gpu::detail::for_each_thread(n * K,
                                 gpu::VjpBaryLanes<T, 3, false, K>{ids.get(), cells.get(), v.get(),
                                                                   u.get(), n, channels, out.get()},
                                 nullptr);
  };
  compare(mode, "9-wide", std::array{"public", "16 lanes", "32 lanes"}, out, cpu,
          [&](std::size_t i) {
            if (i == 0) {
              gpu::interpolate_vjp_bary(ids.get(), c, v.get(), u.get(), n, channels, last,
                                        out.get(), nullptr);
            } else if (i == 1) {
              lanes.template operator()<16>();
            } else {
              lanes.template operator()<32>();
            }
          });
}

// Keep three widened gradients live across corners. Optionally combine products
// from non-adjacent lanes owning the same simplex (R6 D7).
template <Real T, bool Group>
struct LocalMoments {
  const int32_t* ids;
  const T* bary;
  const T* grad;
  double* sums;

  __device__ void operator()(int64_t i) const {
    const int64_t s = ids[i];
    const bool active = s >= 0 && !tetvox::detail::zero_upstream(grad, {dim, 1}, i, dim);
    unsigned peers = 0;
#if __CUDA_ARCH__ >= 700
    if constexpr (Group) {
      const unsigned mask = __ballot_sync(__activemask(), active);
      if (active) peers = __match_any_sync(mask, s);
    }
#endif
    if (!active) return;
    const auto pi = tetvox::reconstruct_barycentrics<T, dim>(bary + i * dim);
    const double u[dim]{grad[i * dim], grad[i * dim + 1], grad[i * dim + 2]};
    double products[width];
    for (int j = 0; j <= dim; ++j) {
      for (int m = 0; m < dim; ++m) products[j * dim + m] = pi.pi[j] * u[m];
    }
    if constexpr (Group) {
      if (__popc(peers) >= min_group) {
        const int lane = threadIdx.x % gpu::detail::warp_size;
        // Reduce in rank order within the peer mask. Every named lane shuffles
        // from a participating lane even when its partner is past the end.
        for (int step = gpu::detail::warp_size / 2; step; step /= 2) {
          const unsigned src = __fns(peers, lane, step + 1);
          const bool valid = src < gpu::detail::warp_size;
          for (double& product : products) {
            const double x = __shfl_sync(peers, product, valid ? src : lane);
            if (valid) product += x;
          }
        }
        if (lane != __ffs(peers) - 1) return;
      }
    }
    for (int k = 0; k < width; ++k) atomicAdd(sums + s * width + k, products[k]);
  }
};

template <Real T>
struct SparsePositions {
  gpu::ScatterPositions<T, 3> body;

  __device__ void operator()(int64_t s) const {
    if (body.status[s] == tetvox::SimplexStatus::ok &&
        !tetvox::detail::zero_upstream(body.moments, {width, 1}, s, width))
      body(s);
  }
};

template <Real T>
void geometry(Mode mode, const bench::Mesh<T, 3>& mesh, const tetvox::GridShape<3>& shape,
              bool coarse) {
  auto host = bench::cpu_setup(mesh);
  auto raster = bench::cpu_reference(host, shape);
  const int64_t n = bench::num_voxels(shape);
  const DeviceArray<int64_t> normals(host.normals), offsets(host.offsets), lo(host.box_lo),
      hi(host.box_hi);
  const DeviceArray<T> fractions(host.fractions), scale(host.bary_scale);
  const DeviceArray<tetvox::SimplexStatus> status(host.status);
  const tetvox::SimplexSetupView<T, 3> setup{status.count(),  normals.get(), offsets.get(),
                                             fractions.get(), scale.get(),   lo.get(),
                                             hi.get(),        status.get()};
  const DeviceArray<T> moments(mesh.num_simplices() * width);
  std::vector<T> cpu(moments.count());
  std::mt19937_64 rng(seed);
  auto grad = random_values<T>(mode, n * dim, rng);
  for (bool shuffled : {false, true}) {
    if (shuffled) {
      // Fisher-Yates with the same permutation for owners, weights and gradients.
      for (int64_t a = n - 1; a > 0; --a) {
        const int64_t b = rng() % (a + 1);
        std::swap(raster.simplex_id[a], raster.simplex_id[b]);
        for (int d = 0; d < dim; ++d) {
          std::swap(raster.bary[a * dim + d], raster.bary[b * dim + d]);
          std::swap(grad[a * dim + d], grad[b * dim + d]);
        }
      }
    }
    const DeviceArray<int32_t> ids(raster.simplex_id);
    const DeviceArray<T> bary(raster.bary), u(grad);
    tetvox::cpu::simplex_moments(host.view(), raster.simplex_id.data(), raster.bary.data(),
                                 grad.data(), n, cpu.data());
    const char* name = coarse ? (shuffled ? "10-coarse-mix" : "10-coarse")
                              : (shuffled ? "10-adult-mix" : "10-adult");
    compare(
        mode, name, std::array{"public", "local", "local+group"}, moments, cpu, [&](std::size_t i) {
          if (i == 0) {
            gpu::simplex_moments(setup, ids.get(), bary.get(), u.get(), n, moments.get(), nullptr);
          } else {
            const auto candidate = [&]<bool Group>() {
              gpu::scatter_geometry(n, moments.get(), moments.count(), nullptr, [&](double* sums) {
                return LocalMoments<T, Group>{ids.get(), bary.get(), u.get(), sums};
              });
            };
            if (i == 1) {
              candidate.template operator()<false>();
            } else {
              candidate.template operator()<true>();
            }
          }
        });
  }
  if (coarse) return;
  const DeviceArray<int32_t> cells(mesh.simplices);
  const tetvox::ConnectivityView<3> c{cells.get(), mesh.num_vertices(), mesh.num_simplices()};
  const DeviceArray<T> out(mesh.num_vertices() * dim);
  std::vector<T> reference(out.count());
  for (bool sparse : {false, true}) {
    if (sparse) {
      for (int64_t s = 0; s < mesh.num_simplices(); ++s) {
        if (s % sparse_stride) std::fill_n(cpu.data() + s * width, width, T{0});
      }
    }
    const DeviceArray<T> input(cpu);
    tetvox::cpu::vertex_grad(host.view(), {mesh.simplices.data(), c.num_vertices, c.num_simplices},
                             cpu.data(), reference.data());
    compare(mode, sparse ? "11-sparse" : "11-dense", std::array{"public", "whole"}, out, reference,
            [&](std::size_t i) {
              if (i == 0) {
                gpu::vertex_grad(setup, c, input.get(), out.get(), nullptr);
              } else {
                gpu::scatter_geometry(
                    c.num_simplices, out.get(), out.count(), nullptr, [&](double* sums) {
                      return SparsePositions<T>{{status.get(), normals.get(), scale.get(),
                                                 cells.get(), input.get(), sums}};
                    });
              }
            });
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc > 2 || (argc == 2 && std::string_view(argv[1]) != "check")) {
      throw std::invalid_argument("usage: interpolation_controls [check]");
    }
    const auto mode = argc == 2 ? Mode::check : Mode::time;
    cudaDeviceProp prop{};
    bench::check(cudaGetDeviceProperties(&prop, 0));
    if (prop.major < 7) throw std::runtime_error("match_any requires sm_70 or newer");
    if (mode == Mode::check) {
      wide_channels<float>(mode);
      wide_channels<double>(mode);
      // Partial warp, missing owners and unequal peer groups in both orders.
      const auto mesh = bench::kuhn_grid<float, 3>(2, 16, 0);
      constexpr tetvox::GridShape<3> shape{33, 31, 29};
      geometry(mode, mesh, shape, false);
      geometry(mode, bench::to_double(mesh), shape, false);
      std::puts("interpolation controls match CPU on dyadic inputs");
      return 0;
    }
    std::printf("%s, event ms, %d timed rounds, errors vs CPU\n", prop.name, bench::repetitions);
    std::puts("dtype    case             variant         median       p95    max_abs     rel_l2");
    wide_channels<float>(mode);
    wide_channels<double>(mode);
    constexpr int side = 256;  // R6 six-tet stress case.
    const auto cube = bench::kuhn_grid<float, 3>(1, side, 0);
    geometry(mode, cube, {side, side, side}, true);
    geometry(mode, bench::to_double(cube), {side, side, side}, true);
    if (const auto mesh = bench::load_samseg_mesh(bench::adult_atlas)) {
      const auto shape = bench::template_shape<3>(mesh->positions);
      geometry(mode, *mesh, shape, false);
      geometry(mode, bench::to_double(*mesh), shape, false);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "interpolation_controls: %s\n", e.what());
    return 1;
  }
}
