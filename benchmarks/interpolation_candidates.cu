// Candidate thread mappings for CUDA ops 7-9, timed against the public ops in shuffled,
// interleaved rounds (the protocol of measure.cuh). Each variant is also compared with the CPU
// op and, element by element, with the public op, and launched twice to see whether it repeats.
//
//   interpolation_candidates <fwd|bary|values> <adult|grid|small> <f32|f64> <C,C,...>
//                            [rounds] [mask|all]
//
// adult: the adult atlas raster with the first C columns of its alphas (repeated beyond 44).
// grid: the jittered 64^3 Kuhn grid of the interpolation benchmark. small: the first 1024
// samples of that grid. mask zeroes the upstream gradient of the first half of the samples.
// all adds the variants that were ruled out early. SHOW=n in the environment prints the first
// n elements in which a variant differs from the public op.
#include <concepts>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "interpolation_candidates.cuh"
#include "measure.cuh"

namespace {

using bench::DeviceArray;
using tetvox::ChannelLayout;
using tetvox::Real;

template <class V>
struct Uploaded : DeviceArray<V> {
  Uploaded(const V* host, int64_t count) : DeviceArray<V>(count) {
    bench::check(cudaMemcpy(this->get(), host, static_cast<std::size_t>(count) * sizeof(V),
                            cudaMemcpyHostToDevice));
  }
};

struct Variant {
  std::string name;
  std::function<void()> launch;
  std::vector<double> times;
};

struct Source {
  bench::Mesh<float, 3> mesh;
  tetvox::GridShape<3> shape;
  std::vector<float> table;  // (num_vertices, width)
  int64_t width;
  int64_t limit;  // Samples kept, from the start of the raster.
};

template <Real T>
struct Problem {
  std::vector<int32_t> ids;
  std::vector<T> bary;
  std::vector<int32_t> simplices;
  std::vector<T> values;  // (N, C)
  int64_t samples, channels, vertices;
  tetvox::ConnectivityView<3> host;
};

template <Real T>
bench::Mesh<T, 3> convert(const bench::Mesh<float, 3>& mesh) {
  return {std::vector<T>(mesh.positions.begin(), mesh.positions.end()), mesh.simplices};
}

template <Real T>
bench::Raster<T> rasterize(const Source& source) {
  const auto mesh = convert<T>(source.mesh);
  auto setup = bench::cpu_setup(mesh);
  auto raster = bench::cpu_reference(setup, source.shape);
  if (source.limit < static_cast<int64_t>(raster.simplex_id.size())) {
    raster.simplex_id.resize(source.limit);
    raster.bary.resize(source.limit * 3);
  }
  return raster;
}

template <Real T>
Problem<T> make_problem(const Source& source, const bench::Raster<T>& raster, int64_t channels) {
  Problem<T> p;
  p.ids = raster.simplex_id;
  p.bary = raster.bary;
  p.simplices = source.mesh.simplices;
  p.samples = static_cast<int64_t>(p.ids.size());
  p.channels = channels;
  p.vertices = source.mesh.num_vertices();
  p.values.resize(p.vertices * channels);
  for (int64_t v = 0; v < p.vertices; ++v) {
    for (int64_t c = 0; c < channels; ++c) {
      p.values[v * channels + c] = source.table[v * source.width + c % source.width];
    }
  }
  p.host = {p.simplices.data(), p.vertices, source.mesh.num_simplices()};
  return p;
}

template <Real T>
std::vector<T> make_upstream(int64_t samples, int64_t channels, ChannelLayout layout, bool mask) {
  std::vector<T> upstream(samples * channels);
  std::mt19937_64 rng(20261217);
  for (auto& u : upstream) {
    u = static_cast<T>(static_cast<float>(2 * bench::uniform01(rng) - 1));
  }
  if (mask) {
    for (int64_t i = 0; i < samples / 2; ++i) {
      for (int64_t c = 0; c < channels; ++c) {
        upstream[layout == ChannelLayout::last ? i * channels + c : c * samples + i] = 0;
      }
    }
  }
  return upstream;
}

int rounds = 30;
int64_t shown = 0;       // Differing elements printed per variant.
bool ruled_out = false;  // Also time the variants ruled out early.

void time_all(std::vector<Variant>& variants, cudaStream_t stream) {
  const bench::EventTimer timer(stream);
  bench::for_each_round(variants.size(), bench::warm_up_repetitions, rounds,
                        [&](std::size_t v, bool timed) {
                          const double ms = timer([&] { variants[v].launch(); });
                          if (timed) {
                            variants[v].times.push_back(ms);
                          }
                        });
}

// Rows: time, error against the CPU, elements differing from the first variant, and whether a
// second launch repeated the first bit for bit.
template <Real T>
void report(const char* op, const Problem<T>& p, ChannelLayout layout,
            std::vector<Variant>& variants, const DeviceArray<T>& out,
            const std::vector<T>& reference, cudaStream_t stream) {
  std::vector<T> first;
  for (auto& v : variants) {
    out.poison();
    v.launch();
    bench::check(cudaStreamSynchronize(stream));
    const auto result = out.download();
    out.poison();
    v.launch();
    bench::check(cudaStreamSynchronize(stream));
    const auto again = out.download();
    const bool repeats = std::memcmp(result.data(), again.data(), result.size() * sizeof(T)) == 0;
    if (first.empty()) {
      first = result;
    }
    double worst = 0;
    int64_t differing = 0, nonfinite = 0;
    for (std::size_t k = 0; k < result.size(); ++k) {
      const double delta = std::abs(static_cast<double>(result[k]) - reference[k]);
      nonfinite += !std::isfinite(delta);
      worst = std::max(worst, delta);
      if (std::memcmp(&result[k], &first[k], sizeof(T)) != 0 && differing++ < shown) {
        std::printf("  [%zu] %a vs first %a, reference %a\n", k, static_cast<double>(result[k]),
                    static_cast<double>(first[k]), static_cast<double>(reference[k]));
      }
    }
    const auto stats = bench::summarize(v.times);
    std::printf("%-6s %-7s %8lld %5lld %-5s %-12s %8.3f %8.3f %8.3f %10.3e %10lld %s%s\n", op,
                bench::dtype_name<T>(), static_cast<long long>(p.samples),
                static_cast<long long>(p.channels),
                layout == ChannelLayout::last ? "last" : "first", v.name.c_str(), stats.min,
                stats.median, stats.p95, worst, static_cast<long long>(differing),
                repeats ? "same" : "VARIES", nonfinite ? " NONFINITE" : "");
  }
  std::fflush(stdout);
}

template <Real T, int K>
void add_forward_lanes(std::vector<Variant>& variants, const Problem<T>& p,
                       const DeviceArray<int32_t>& ids, const DeviceArray<T>& bary,
                       const DeviceArray<int32_t>& simplices, const DeviceArray<T>& values,
                       const DeviceArray<T>& out, cudaStream_t stream) {
  variants.push_back({"lanes" + std::to_string(K),
                      [&, stream] {
                        candidates::detail::for_each(p.samples * K,
                                                     candidates::ForwardLanes<T, 3, K>{
                                                         ids.get(), bary.get(), simplices.get(),
                                                         values.get(), p.channels, out.get()},
                                                     stream);
                      },
                      {}});
}

template <Real T, bool First, int U>
void add_forward_unroll(std::vector<Variant>& variants, const Problem<T>& p,
                        const DeviceArray<int32_t>& ids, const DeviceArray<T>& bary,
                        const DeviceArray<int32_t>& simplices, const DeviceArray<T>& values,
                        const DeviceArray<T>& out, cudaStream_t stream) {
  variants.push_back({"unroll" + std::to_string(U),
                      [&, stream] {
                        candidates::detail::for_each(
                            p.samples,
                            candidates::ForwardUnroll<T, 3, First, U>{
                                ids.get(), bary.get(), simplices.get(), values.get(), p.samples,
                                p.channels, out.get()},
                            stream);
                      },
                      {}});
}

template <Real T>
void run_forward(const Problem<T>& p, cudaStream_t stream) {
  const Uploaded ids(p.ids.data(), p.samples);
  const Uploaded bary(p.bary.data(), p.samples * 3);
  const Uploaded simplices(p.simplices.data(), p.host.num_simplices * 4);
  const Uploaded values(p.values.data(), p.vertices * p.channels);
  const DeviceArray<T> out(p.samples * p.channels);
  const tetvox::ConnectivityView<3> device{simplices.get(), p.vertices, p.host.num_simplices};
  std::vector<T> reference(p.samples * p.channels);
  for (auto layout : {ChannelLayout::last, ChannelLayout::first}) {
    std::vector<Variant> variants;
    variants.push_back({"public",
                        [&, layout] {
                          tetvox::cuda::interpolate(ids.get(), bary.get(), device, values.get(),
                                                    p.samples, p.channels, layout, out.get(),
                                                    stream);
                        },
                        {}});
    if (layout == ChannelLayout::last) {
      variants.push_back({"one",
                          [&] {
                            candidates::detail::for_each(
                                p.samples,
                                candidates::ForwardOne<T, 3, false>{
                                    ids.get(), bary.get(), simplices.get(), values.get(), p.samples,
                                    p.channels, out.get()},
                                stream);
                          },
                          {}});
      if (ruled_out) {
        add_forward_unroll<T, false, 4>(variants, p, ids, bary, simplices, values, out, stream);
        add_forward_unroll<T, false, 8>(variants, p, ids, bary, simplices, values, out, stream);
      }
      add_forward_lanes<T, 2>(variants, p, ids, bary, simplices, values, out, stream);
      add_forward_lanes<T, 4>(variants, p, ids, bary, simplices, values, out, stream);
      add_forward_lanes<T, 8>(variants, p, ids, bary, simplices, values, out, stream);
      if (ruled_out) {
        add_forward_lanes<T, 16>(variants, p, ids, bary, simplices, values, out, stream);
        add_forward_lanes<T, 32>(variants, p, ids, bary, simplices, values, out, stream);
      }
    } else {
      variants.push_back(
          {"one",
           [&] {
             candidates::detail::for_each(
                 p.samples,
                 candidates::ForwardOne<T, 3, true>{ids.get(), bary.get(), simplices.get(),
                                                    values.get(), p.samples, p.channels, out.get()},
                 stream);
           },
           {}});
    }
    const auto strides = tetvox::detail::check_interpolation(p.host, p.samples, p.channels, layout);
    variants.push_back({"strided1",
                        [&, strides] {
                          candidates::detail::for_each(
                              p.samples,
                              candidates::ForwardStrided<T, 3, 1>{ids.get(), bary.get(),
                                                                  simplices.get(), values.get(),
                                                                  p.channels, strides, out.get()},
                              stream);
                        },
                        {}});
    if (layout == ChannelLayout::last) {
      constexpr int K = sizeof(T) == 4 ? 4 : 2;
      variants.push_back({"stridedK",
                          [&, strides] {
                            candidates::detail::for_each(
                                p.samples * K,
                                candidates::ForwardStrided<T, 3, K>{ids.get(), bary.get(),
                                                                    simplices.get(), values.get(),
                                                                    p.channels, strides, out.get()},
                                stream);
                          },
                          {}});
    }
    time_all(variants, stream);
    tetvox::cpu::interpolate(p.ids.data(), p.bary.data(), p.host, p.values.data(), p.samples,
                             p.channels, layout, reference.data());
    report("fwd", p, layout, variants, out, reference, stream);
  }
}

template <Real T, int K>
void add_bary_lanes(std::vector<Variant>& variants, const Problem<T>& p,
                    const DeviceArray<int32_t>& ids, const DeviceArray<int32_t>& simplices,
                    const DeviceArray<T>& values, const DeviceArray<T>& grad,
                    const DeviceArray<T>& out, cudaStream_t stream) {
  variants.push_back({"lanes" + std::to_string(K),
                      [&, stream] {
                        candidates::for_every_thread(
                            p.samples * K,
                            candidates::BaryLanes<T, 3, K>{ids.get(), simplices.get(), values.get(),
                                                           grad.get(), p.samples, p.channels,
                                                           out.get()},
                            stream);
                      },
                      {}});
}

template <Real T, bool Guard, bool Flat, bool Plain>
void add_bary_probe(std::vector<Variant>& variants, const char* name, const Problem<T>& p,
                    const DeviceArray<int32_t>& ids, const DeviceArray<int32_t>& simplices,
                    const DeviceArray<T>& values, const DeviceArray<T>& grad,
                    const DeviceArray<T>& out, cudaStream_t stream) {
  variants.push_back({name,
                      [&, stream] {
                        candidates::detail::for_each(
                            p.samples,
                            candidates::BaryProbe<T, 3, Guard, Flat, Plain>{
                                ids.get(), simplices.get(), values.get(), grad.get(), p.samples,
                                p.channels, out.get()},
                            stream);
                      },
                      {}});
}

template <Real T>
void run_bary(const Problem<T>& p, bool mask, cudaStream_t stream) {
  const Uploaded ids(p.ids.data(), p.samples);
  const Uploaded simplices(p.simplices.data(), p.host.num_simplices * 4);
  const Uploaded values(p.values.data(), p.vertices * p.channels);
  const DeviceArray<T> out(p.samples * 3);
  const tetvox::ConnectivityView<3> device{simplices.get(), p.vertices, p.host.num_simplices};
  std::vector<T> reference(p.samples * 3);
  for (auto layout : {ChannelLayout::last, ChannelLayout::first}) {
    const auto upstream = make_upstream<T>(p.samples, p.channels, layout, mask);
    const Uploaded grad(upstream.data(), p.samples * p.channels);
    std::vector<Variant> variants;
    variants.push_back({"public",
                        [&, layout] {
                          tetvox::cuda::interpolate_vjp_bary(ids.get(), device, values.get(),
                                                             grad.get(), p.samples, p.channels,
                                                             layout, out.get(), stream);
                        },
                        {}});
    if (layout == ChannelLayout::last) {
      variants.push_back({"one",
                          [&] {
                            candidates::detail::for_each(
                                p.samples,
                                candidates::BaryOne<T, 3, false>{ids.get(), simplices.get(),
                                                                 values.get(), grad.get(),
                                                                 p.samples, p.channels, out.get()},
                                stream);
                          },
                          {}});
      add_bary_lanes<T, 2>(variants, p, ids, simplices, values, grad, out, stream);
      add_bary_lanes<T, 4>(variants, p, ids, simplices, values, grad, out, stream);
      add_bary_lanes<T, 8>(variants, p, ids, simplices, values, grad, out, stream);
      add_bary_lanes<T, 16>(variants, p, ids, simplices, values, grad, out, stream);
      if (ruled_out) {
        add_bary_lanes<T, 32>(variants, p, ids, simplices, values, grad, out, stream);
      }
    } else {
      variants.push_back({"one",
                          [&] {
                            candidates::detail::for_each(
                                p.samples,
                                candidates::BaryOne<T, 3, true>{ids.get(), simplices.get(),
                                                                values.get(), grad.get(), p.samples,
                                                                p.channels, out.get()},
                                stream);
                          },
                          {}});
    }
    if (layout == ChannelLayout::first) {
      add_bary_probe<T, false, false, false>(variants, "probe", p, ids, simplices, values, grad,
                                             out, stream);
      add_bary_probe<T, true, false, false>(variants, "probe+guard", p, ids, simplices, values,
                                            grad, out, stream);
      if (ruled_out) {
        add_bary_probe<T, false, true, false>(variants, "probe+flat", p, ids, simplices, values,
                                              grad, out, stream);
        add_bary_probe<T, false, false, true>(variants, "probe+plain", p, ids, simplices, values,
                                              grad, out, stream);
      }
    }
    const auto strides = tetvox::detail::check_interpolation(p.host, p.samples, p.channels, layout);
    variants.push_back({"strided1",
                        [&, strides] {
                          candidates::for_every_thread(
                              p.samples,
                              candidates::BaryStrided<T, 3, 1>{ids.get(), simplices.get(),
                                                               values.get(), grad.get(), p.samples,
                                                               p.channels, strides, out.get()},
                              stream);
                        },
                        {}});
    if (layout == ChannelLayout::last) {
      variants.push_back({"strided4",
                          [&, strides] {
                            candidates::for_every_thread(
                                p.samples * 4,
                                candidates::BaryStrided<T, 3, 4>{
                                    ids.get(), simplices.get(), values.get(), grad.get(), p.samples,
                                    p.channels, strides, out.get()},
                                stream);
                          },
                          {}});
    }
    time_all(variants, stream);
    tetvox::cpu::interpolate_vjp_bary(p.ids.data(), p.host, p.values.data(), upstream.data(),
                                      p.samples, p.channels, layout, reference.data());
    report("bary", p, layout, variants, out, reference, stream);
  }
}

// The flow of the public op 8 around a candidate scatter launch.
template <Real T, class Launch>
void scatter_flow(int64_t size, T* grad_values, const Launch& launch, cudaStream_t stream) {
  const auto scatter = [&](double* sums) {
    candidates::detail::fill_bytes(sums, size, candidates::detail::zero_byte, stream);
    launch(sums);
  };
  if constexpr (std::same_as<T, float>) {
    const candidates::detail::Temporary<double> sums(size, stream);
    scatter(sums.get());
    candidates::detail::for_each(size, candidates::Narrow{sums.get(), grad_values}, stream);
  } else {
    scatter(grad_values);
  }
}

template <Real T>
void run_values(const Problem<T>& p, bool mask, cudaStream_t stream) {
  const Uploaded ids(p.ids.data(), p.samples);
  const Uploaded bary(p.bary.data(), p.samples * 3);
  const Uploaded simplices(p.simplices.data(), p.host.num_simplices * 4);
  const int64_t size = p.vertices * p.channels;
  const DeviceArray<T> out(size);
  const tetvox::ConnectivityView<3> device{simplices.get(), p.vertices, p.host.num_simplices};
  std::vector<T> reference(size);
  for (auto layout : {ChannelLayout::last, ChannelLayout::first}) {
    const auto upstream = make_upstream<T>(p.samples, p.channels, layout, mask);
    const Uploaded grad(upstream.data(), p.samples * p.channels);
    const bool first = layout == ChannelLayout::first;
    const auto strides = tetvox::detail::check_interpolation(p.host, p.samples, p.channels, layout);
    const auto body = [&](double* sums) {
      return candidates::Scatter<T, 3>{
          ids.get(), bary.get(), simplices.get(), grad.get(), p.channels, strides, sums};
    };
    std::vector<Variant> variants;
    variants.push_back({"public",
                        [&, layout] {
                          tetvox::cuda::interpolate_vjp_values(ids.get(), bary.get(), device,
                                                               grad.get(), p.samples, p.channels,
                                                               layout, out.get(), stream);
                        },
                        {}});
    variants.push_back({"memory",
                        [&, first] {
                          scatter_flow(
                              size, out.get(),
                              [&](double* sums) {
                                candidates::detail::for_each(
                                    p.samples * p.channels,
                                    candidates::MemoryOrder<T, 3>{
                                        body(sums), first ? p.samples : p.channels, first},
                                    stream);
                              },
                              stream);
                        },
                        {}});
    if (first) {
      variants.push_back({"samplemajor",
                          [&] {
                            scatter_flow(
                                size, out.get(),
                                [&](double* sums) {
                                  candidates::detail::for_each(
                                      p.samples * p.channels,
                                      candidates::SampleMajor<T, 3>{body(sums)}, stream);
                                },
                                stream);
                          },
                          {}});
      for (const auto [width, height] : {std::pair{64, 2}, std::pair{32, 4}, std::pair{16, 8},
                                         std::pair{8, 16}, std::pair{4, 32}}) {
        if (!ruled_out && (width == 64 || width == 4)) {
          continue;
        }
        variants.push_back({"tile" + std::to_string(width) + "x" + std::to_string(height),
                            [&, width, height] {
                              scatter_flow(
                                  size, out.get(),
                                  [&](double* sums) {
                                    candidates::for_each_tile(p.samples, p.channels, width, height,
                                                              body(sums), stream);
                                  },
                                  stream);
                            },
                            {}});
      }
    }
    time_all(variants, stream);
    tetvox::cpu::interpolate_vjp_values(p.ids.data(), p.bary.data(), p.host, upstream.data(),
                                        p.samples, p.channels, layout, reference.data());
    report("values", p, layout, variants, out, reference, stream);
  }
}

Source load(const std::string& name) {
  if (name == "adult") {
    auto atlas = bench::load_samseg_mesh(bench::adult_atlas);
    if (!atlas) {
      throw std::runtime_error("no adult atlas");
    }
    const auto file = std::filesystem::path(bench::repository) / bench::adult_atlas;
    auto priors = bench::read_npz_array<float>(file, "alphas");
    const auto shape = bench::template_shape<3>(atlas->positions);
    return {std::move(*atlas), shape, std::move(priors.data), 44, INT64_MAX};
  }
  auto mesh = bench::kuhn_grid<float, 3>(16, 4, 0.6);
  tetvox::GridShape<3> shape;
  shape.fill(64);
  constexpr int64_t width = 64;
  std::vector<float> table(mesh.num_vertices() * width);
  std::mt19937_64 rng(20261216);
  for (auto& value : table) {
    value = static_cast<float>(2 * bench::uniform01(rng) - 1);
  }
  return {std::move(mesh), shape, std::move(table), width, name == "small" ? 1024 : INT64_MAX};
}

template <Real T>
void run(const std::string& op, const Source& source, const std::vector<int64_t>& channels,
         bool mask, cudaStream_t stream) {
  const auto raster = rasterize<T>(source);
  for (const int64_t c : channels) {
    const auto problem = make_problem(source, raster, c);
    if (op == "fwd") {
      run_forward(problem, stream);
    } else if (op == "bary") {
      run_bary(problem, mask, stream);
    } else {
      run_values(problem, mask, stream);
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 5) {
    std::fprintf(stderr,
                 "usage: interpolation_candidates <fwd|bary|values> <adult|grid|small> "
                 "<f32|f64> <C,..> [rounds] [mask|all]\n");
    return 2;
  }
  try {
    const std::string op = argv[1], dtype = argv[3];
    std::vector<int64_t> channels;
    std::stringstream list(argv[4]);
    for (std::string item; std::getline(list, item, ',');) {
      channels.push_back(std::stoll(item));
    }
    if (argc > 5) {
      rounds = std::atoi(argv[5]);
    }
    const bool mask = argc > 6 && std::string(argv[6]) == "mask";
    ruled_out = argc > 6 && std::string(argv[6]) == "all";
    if (const char* show = std::getenv("SHOW")) {
      shown = std::atoll(show);
    }
    const auto source = load(argv[2]);
    cudaStream_t stream;
    bench::check(cudaStreamCreate(&stream));
    std::printf(
        "op     dtype    samples     C axis  variant           min   median      p95"
        "    max_abs  differing repeat\n");
    if (dtype == "f32") {
      run<float>(op, source, channels, mask, stream);
    } else {
      run<double>(op, source, channels, mask, stream);
    }
    bench::check(cudaStreamDestroy(stream));
  } catch (const std::exception& error) {
    std::fprintf(stderr, "interpolation_candidates: %s\n", error.what());
    return 1;
  }
}
