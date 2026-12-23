// Minimal consumer of the installed tetvox C++ package (ADR 0004): reports the build, then
// rasterises a Kuhn cube in 1D, 2D and 3D. Check ownership, interpolation, gradients and the fused
// SAMSEG cost on the CPU. In a CUDA build compare the raster, interpolate the coordinate field on
// device, compare all four gradients with the CPU and repeat the SAMSEG cost on the device.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

#include "tetvox/accumulate.hpp"
#include "tetvox/config.hpp"
#include "tetvox/cpu.hpp"
#include "tetvox/device.hpp"

#if TETVOX_CUDA_ENABLED
#include "tetvox/cuda.hpp"
#endif

namespace {

#if TETVOX_CUDA_ENABLED
void check(cudaError_t result) {
  if (result != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(result));
  }
}

// Device storage on the caller's current device. Upload inputs before the ops and compare
// outputs after synchronising their stream.
template <class T>
class DeviceBuffer {
 public:
  explicit DeviceBuffer(std::size_t count) : bytes_(count * sizeof(T)) {
    check(cudaMalloc(&data_, bytes_));
  }
  explicit DeviceBuffer(const std::vector<T>& input) : DeviceBuffer(input.size()) {
    check(cudaMemcpy(data_, input.data(), bytes_, cudaMemcpyHostToDevice));
  }
  ~DeviceBuffer() { cudaFree(data_); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  T* get() const { return static_cast<T*>(data_); }

  std::vector<T> download() const {
    std::vector<T> host(bytes_ / sizeof(T));
    check(cudaMemcpy(host.data(), data_, bytes_, cudaMemcpyDeviceToHost));
    return host;
  }

  bool matches(const std::vector<T>& expected) const {
    const auto host = download();
    return host.size() == expected.size() && std::memcmp(host.data(), expected.data(), bytes_) == 0;
  }

 private:
  void* data_ = nullptr;
  std::size_t bytes_;
};
#endif

// Side of the cube [0, side]^D, in voxels.
constexpr int64_t side = 3;
// Absolute tolerance for the float fields and reductions over this small cube.
constexpr float kTol = 1e-5f;

#if TETVOX_CUDA_ENABLED
bool close(const std::vector<float>& actual, const std::vector<float>& expected) {
  return std::equal(actual.begin(), actual.end(), expected.begin(), expected.end(),
                    [](float a, float b) { return std::abs(a - b) <= kTol; });
}
#endif

// The D! simplices of the Kuhn triangulation of a cube: for each order of the axes, the path from
// vertex 0 to vertex 2^D − 1 adding one axis bit at a time. Vertex i sits at side · (bits of i).
// Simplices with a negative determinant get their first two vertices swapped.
template <std::size_t D>
std::vector<int32_t> kuhn_simplices() {
  std::array<int, D> order{};
  for (std::size_t d = 0; d < D; ++d) {
    order[d] = static_cast<int>(d);
  }
  std::vector<int32_t> simplices;
  do {
    std::array<int32_t, D + 1> s{};
    for (std::size_t v = 1; v <= D; ++v) {
      s[v] = s[v - 1] | (1 << order[v - 1]);
    }
    // The edges are side · (e_order[0], e_order[0] + e_order[1], …), so the determinant has the
    // sign of the permutation `order`.
    int inversions = 0;
    for (std::size_t a = 0; a < D; ++a) {
      for (std::size_t b = a + 1; b < D; ++b) {
        inversions += order[a] > order[b] ? 1 : 0;
      }
    }
    if (inversions % 2 == 1) {
      std::swap(s[0], s[1]);
    }
    simplices.insert(simplices.end(), s.begin(), s.end());
  } while (std::next_permutation(order.begin(), order.end()));
  return simplices;
}

#if TETVOX_CUDA_ENABLED
// Reuse the device raster, setup and connectivity checked against the CPU below.
template <std::size_t D>
struct DeviceRaster {
  tetvox::SimplexSetupView<float, D> setup;
  tetvox::ConnectivityView<D> connectivity;
  const int32_t* ids;
  const float* bary;
};

template <std::size_t D>
bool check_cuda_gradients(const DeviceRaster<D>& raster, int64_t voxels,
                          const std::vector<float>& values, const std::vector<float>& grad_field,
                          int64_t channels, tetvox::ChannelLayout layout,
                          const std::vector<float>& grad_values,
                          const std::vector<float>& grad_bary, const std::vector<float>& moments,
                          const std::vector<float>& grad_positions) {
  const DeviceBuffer<float> vertex_values(values), upstream(grad_field);
  const DeviceBuffer<float> device_values(grad_values.size()), device_bary(grad_bary.size());
  const DeviceBuffer<float> device_moments(moments.size()), device_positions(grad_positions.size());

  cudaStream_t stream;
  check(cudaStreamCreate(&stream));
  tetvox::cuda::interpolate_vjp_values(raster.ids, raster.bary, raster.connectivity, upstream.get(),
                                       voxels, channels, layout, device_values.get(), stream);
  tetvox::cuda::interpolate_vjp_bary(raster.ids, raster.connectivity, vertex_values.get(),
                                     upstream.get(), voxels, channels, layout, device_bary.get(),
                                     stream);
  tetvox::cuda::simplex_moments(raster.setup, raster.ids, raster.bary, device_bary.get(), voxels,
                                device_moments.get(), stream);
  tetvox::cuda::vertex_grad(raster.setup, raster.connectivity, device_moments.get(),
                            device_positions.get(), stream);
  check(cudaStreamSynchronize(stream));
  check(cudaStreamDestroy(stream));

  const bool values_ok = close(device_values.download(), grad_values);
  const bool bary_ok = close(device_bary.download(), grad_bary);
  const bool moments_ok = close(device_moments.download(), moments);
  const bool positions_ok = close(device_positions.download(), grad_positions);
  std::printf(
      "tetvox: %zuD CUDA gradients against the CPU: values %s, bary %s, moments %s, positions %s\n",
      D, values_ok ? "ok" : "FAIL", bary_ok ? "ok" : "FAIL", moments_ok ? "ok" : "FAIL",
      positions_ok ? "ok" : "FAIL");
  return values_ok && bary_ok && moments_ok && positions_ok;
}
#endif

// An affine field with dyadic coefficients is exact at the integer corners and voxel centres.
// Only the interpolated weights and reductions incur float rounding over side^D owned voxels.
template <std::size_t D>
bool check_interpolation(
#if TETVOX_CUDA_ENABLED
    const DeviceRaster<D>& raster,
#endif
    const tetvox::SimplexSetupView<float, D>& setup,
    const tetvox::ConnectivityView<D>& connectivity, tetvox::GridShape<D> shape,
    const std::vector<float>& positions, const std::vector<int32_t>& simplex_id,
    const std::vector<float>& bary) {
  constexpr int64_t channels = 2;
  constexpr auto layout = tetvox::ChannelLayout::last;
  constexpr float slope[channels][3] = {{0.25f, -0.5f, 0.125f}, {-0.125f, 0.25f, 0.5f}};
  constexpr float bias[channels] = {1.0f, -0.25f};
  constexpr float upstream[channels] = {1.0f, -0.5f};
  constexpr float sentinel = 100.0f;  // Unowned samples must contribute nothing.
  const auto affine = [&](const float* p, int64_t c) {
    float value = bias[c];
    for (std::size_t d = 0; d < D; ++d) {
      value += slope[c][d] * p[d];
    }
    return value;
  };
  const auto voxels = static_cast<int64_t>(simplex_id.size());
  const auto num_vertices = connectivity.num_vertices;
  std::vector<float> values(num_vertices * channels), field(voxels * channels, sentinel);
  for (int64_t v = 0; v < num_vertices; ++v) {
    for (int64_t c = 0; c < channels; ++c) {
      values[v * channels + c] = affine(positions.data() + v * D, c);
    }
  }
  tetvox::cpu::interpolate(simplex_id.data(), bary.data(), connectivity, values.data(), voxels,
                           channels, layout, field.data());

  std::vector<float> grad_field(field.size(), sentinel), grad_values(values.size());
  std::vector<float> grad_bary(bary.size(), sentinel), moments(setup.num_simplices * (D + 1) * D),
      grad_positions(positions.size());
  for (int64_t i = 0; i < voxels; ++i) {
    if (simplex_id[i] >= 0) {
      std::copy_n(upstream, channels, grad_field.data() + i * channels);
    }
  }
  tetvox::cpu::interpolate_vjp_values(simplex_id.data(), bary.data(), connectivity,
                                      grad_field.data(), voxels, channels, layout,
                                      grad_values.data());
  tetvox::cpu::interpolate_vjp_bary(simplex_id.data(), connectivity, values.data(),
                                    grad_field.data(), voxels, channels, layout, grad_bary.data());
  tetvox::cpu::simplex_moments(setup, simplex_id.data(), bary.data(), grad_bary.data(), voxels,
                               moments.data());
  tetvox::cpu::vertex_grad(setup, connectivity, moments.data(), grad_positions.data());
#if TETVOX_CUDA_ENABLED
  if (!check_cuda_gradients(raster, voxels, values, grad_field, channels, layout, grad_values,
                            grad_bary, moments, grad_positions)) {
    return false;
  }
#endif

  bool forward_ok = true, bary_ok = true;
  std::array<double, channels> field_sum{}, vertex_sum{};
  double field_dot = 0, vertex_dot = 0;
  for (int64_t i = 0; i < voxels; ++i) {
    const auto owner = simplex_id[i];
    if (owner < 0) {
      for (int64_t c = 0; c < channels; ++c) {
        forward_ok &= field[i * channels + c] == 0.0f;
      }
      for (std::size_t m = 0; m < D; ++m) {
        bary_ok &= grad_bary[i * D + m] == 0.0f;
      }
      continue;
    }
    std::array<float, D> x{};
    int64_t rest = i;
    for (std::size_t d = D; d > 0; --d) {
      x[d - 1] = static_cast<float>(rest % (side + 1));
      rest /= side + 1;
    }
    const auto* vertices = connectivity.simplices + owner * (D + 1);
    std::array<float, D> expected_bary{};
    for (int64_t c = 0; c < channels; ++c) {
      const auto j = i * channels + c;
      forward_ok &= std::abs(field[j] - affine(x.data(), c)) <= kTol;
      field_sum[c] += grad_field[j];
      field_dot += static_cast<double>(grad_field[j]) * field[j];
      for (std::size_t m = 0; m < D; ++m) {
        const float delta =
            values[vertices[m + 1] * channels + c] - values[vertices[0] * channels + c];
        expected_bary[m] += delta * grad_field[j];
      }
    }
    for (std::size_t m = 0; m < D; ++m) {
      bary_ok &= std::abs(grad_bary[i * D + m] - expected_bary[m]) <= kTol;
    }
  }

  // Partition of unity per channel and the adjoint identity for the whole field.
  for (int64_t v = 0; v < num_vertices; ++v) {
    for (int64_t c = 0; c < channels; ++c) {
      const auto j = v * channels + c;
      vertex_sum[c] += grad_values[j];
      vertex_dot += static_cast<double>(grad_values[j]) * values[j];
    }
  }
  bool values_ok = std::abs(vertex_dot - field_dot) <= kTol;
  for (int64_t c = 0; c < channels; ++c) {
    values_ok &= std::abs(vertex_sum[c] - field_sum[c]) <= kTol;
  }

  // The same linear objective as field_dot, supplied by the consumer without a voxel buffer.
  const auto linear = [&](int64_t, int64_t, const int32_t* vertices,
                          const tetvox::Barycentrics<float, D>& w) noexcept {
    tetvox::VoxelCost<D> sample{};
    for (int64_t c = 0; c < channels; ++c) {
      const auto value = [&](std::size_t j) { return values[vertices[j] * channels + c]; };
      for (std::size_t j = 0; j <= D; ++j) {
        sample.value += static_cast<double>(w.pi[j]) * value(j) * upstream[c];
      }
      for (std::size_t m = 0; m < D; ++m) {
        sample.grad_bary[m] += (value(m + 1) - value(0)) * upstream[c];
      }
    }
    return sample;
  };
  std::vector<float> fused(moments.size());
  const double cost =
      tetvox::cpu::accumulate(setup, shape, connectivity, linear, nullptr, fused.data());
  bool fused_ok = std::abs(cost - field_dot) <= kTol;
  for (std::size_t i = 0; i < moments.size(); ++i) {
    fused_ok &= std::abs(fused[i] - moments[i]) <= kTol;
  }
  std::printf("tetvox: %zuD custom CPU cost and moments %s\n", D, fused_ok ? "ok" : "FAIL");

  // Translating every vertex by t changes each owned value by -slope[c] . t.
  const auto finite = [](float x) { return std::isfinite(x); };
  bool geometry_ok = std::all_of(moments.begin(), moments.end(), finite) &&
                     std::all_of(grad_positions.begin(), grad_positions.end(), finite);
  for (std::size_t d = 0; d < D; ++d) {
    double actual = 0, expected = 0;
    for (int64_t v = 0; v < num_vertices; ++v) {
      actual += grad_positions[v * D + d];
    }
    for (int64_t c = 0; c < channels; ++c) {
      expected -= field_sum[c] * slope[c][d];
    }
    geometry_ok &= std::abs(actual - expected) <= kTol;
  }
  std::printf("tetvox: %zuD CPU interpolation %s, gradients: values %s, bary %s, positions %s\n", D,
              forward_ok ? "ok" : "FAIL", values_ok ? "ok" : "FAIL", bary_ok ? "ok" : "FAIL",
              geometry_ok ? "ok" : "FAIL");
  return forward_ok && values_ok && bary_ok && geometry_ok && fused_ok;
}

// The fused SAMSEG cost of two classes with probabilities p = x_0 / side and 1 - p, which the mesh
// interpolates exactly. The likelihoods are the same at every voxel, so the mixture depends on x_0
// alone. Compare the cost and its slope for a translation of the mesh, the sum of the vertex
// gradients, with that formula.
template <std::size_t D>
bool check_samseg(
#if TETVOX_CUDA_ENABLED
    const DeviceRaster<D>& raster,
#endif
    const tetvox::SimplexSetupView<float, D>& setup,
    const tetvox::ConnectivityView<D>& connectivity, tetvox::GridShape<D> shape,
    const std::vector<float>& positions, const std::vector<int32_t>& simplex_id) {
  constexpr int64_t channels = 2;
  constexpr auto layout = tetvox::ChannelLayout::last;
  constexpr float likelihood[channels] = {3.0f, 1.0f};
  constexpr double evidence_floor = 1.0;
  const auto voxels = static_cast<int64_t>(simplex_id.size());
  std::vector<float> alphas, likelihoods;
  for (int64_t v = 0; v < connectivity.num_vertices; ++v) {
    const float p = positions[v * D] / side;
    alphas.insert(alphas.end(), {p, 1 - p});
  }
  double expected_cost = 0, expected_slope = 0;
  for (int64_t i = 0; i < voxels; ++i) {
    likelihoods.insert(likelihoods.end(), {likelihood[0], likelihood[1]});
    if (simplex_id[i] >= 0) {
      const double p = static_cast<double>(i / (voxels / shape[0])) / side;
      const double mixture = evidence_floor + likelihood[0] * p + likelihood[1] * (1 - p);
      expected_cost -= std::log(mixture);
      expected_slope += (likelihood[0] - likelihood[1]) / side / mixture;
    }
  }
  const auto correct = [&](double cost, const std::vector<float>& grad_positions) {
    bool ok = std::abs(cost - expected_cost) <= kTol;
    for (std::size_t d = 0; d < D; ++d) {
      double slope = 0;
      for (int64_t v = 0; v < connectivity.num_vertices; ++v) {
        slope += grad_positions[v * D + d];
      }
      ok &= std::abs(slope - (d == 0 ? expected_slope : 0)) <= kTol;
    }
    return ok;
  };

  std::vector<float> moments(setup.num_simplices * (D + 1) * D), grad_positions(positions.size());
  const double cost =
      tetvox::cpu::accumulate_samseg(setup, shape, connectivity, alphas.data(), likelihoods.data(),
                                     channels, layout, nullptr, evidence_floor, moments.data());
  tetvox::cpu::vertex_grad(setup, connectivity, moments.data(), grad_positions.data());
  bool ok = correct(cost, grad_positions);
  std::printf("tetvox: %zuD CPU SAMSEG cost and position gradient %s\n", D, ok ? "ok" : "FAIL");

#if TETVOX_CUDA_ENABLED
  const DeviceBuffer<float> device_alphas(alphas), device_likelihoods(likelihoods);
  const DeviceBuffer<float> device_moments(moments.size()), device_positions(positions.size());
  cudaStream_t stream;
  check(cudaStreamCreate(&stream));
  // Waits for the cost. The moments and the gradient follow in stream order.
  const double device_cost = tetvox::cuda::accumulate_samseg(
      raster.setup, shape, raster.connectivity, device_alphas.get(), device_likelihoods.get(),
      channels, layout, nullptr, evidence_floor, device_moments.get(), stream);
  tetvox::cuda::vertex_grad(raster.setup, raster.connectivity, device_moments.get(),
                            device_positions.get(), stream);
  check(cudaStreamSynchronize(stream));
  check(cudaStreamDestroy(stream));
  const auto device_grad = device_positions.download();
  const bool device_ok = correct(device_cost, device_grad) && close(device_grad, grad_positions) &&
                         close(device_moments.download(), moments);
  std::printf("tetvox: %zuD CUDA SAMSEG cost and position gradient %s\n", D,
              device_ok ? "ok" : "FAIL");
  ok &= device_ok;
#endif
  return ok;
}

template <std::size_t D>
bool rasterize_kuhn_cube() {
  const int64_t num_vertices = int64_t{1} << D;
  std::vector<float> positions;
  for (int64_t i = 0; i < num_vertices; ++i) {
    for (std::size_t d = 0; d < D; ++d) {
      positions.push_back(static_cast<float>(side * ((i >> d) & 1)));
    }
  }
  const std::vector<int32_t> simplices = kuhn_simplices<D>();
  const auto num = static_cast<int64_t>(simplices.size() / (D + 1));

  std::vector<int64_t> normals(num * (D + 1) * D), offsets(num * (D + 1)), box_lo(num * D),
      box_hi(num * D);
  std::vector<float> fractions(num * (D + 1)), bary_scale(num);
  std::vector<tetvox::SimplexStatus> status(num);
  const tetvox::SimplexSetupView<float, D> setup{
      num,           normals.data(), offsets.data(), fractions.data(), bary_scale.data(),
      box_lo.data(), box_hi.data(),  status.data()};
  const tetvox::MeshView<float, D> mesh{positions.data(), simplices.data(), num_vertices, num};
  tetvox::cpu::setup_simplices(mesh, tetvox::default_snap_bits, setup);
  const tetvox::SkippedSimplices skipped = tetvox::cpu::count_skipped(status.data(), num);

  tetvox::GridShape<D> shape{};
  int64_t voxels = 1;
  for (std::size_t d = 0; d < D; ++d) {
    shape[d] = side + 1;
    voxels *= side + 1;
  }
  std::vector<int32_t> simplex_id(voxels), claims(voxels);
  std::vector<float> bary(voxels * D);
  tetvox::cpu::rasterize(setup, shape, simplex_id.data(), bary.data());
  tetvox::cpu::count_claims(setup, shape, claims.data());

#if TETVOX_CUDA_ENABLED
  // The CUDA views have the same layout, with device pointers throughout.
  DeviceBuffer<float> vertices(positions);
  DeviceBuffer<int32_t> indices(simplices);
  const tetvox::MeshView<float, D> device_mesh{vertices.get(), indices.get(), num_vertices, num};
  DeviceBuffer<int64_t> n(normals.size()), c(offsets.size()), lo(box_lo.size()), hi(box_hi.size());
  DeviceBuffer<float> f(fractions.size()), scale(bary_scale.size());
  DeviceBuffer<tetvox::SimplexStatus> device_status(status.size());
  const tetvox::SimplexSetupView<float, D> device_setup{
      num, n.get(), c.get(), f.get(), scale.get(), lo.get(), hi.get(), device_status.get()};
  DeviceBuffer<int32_t> ids(voxels), located(voxels), counts(voxels);
  DeviceBuffer<float> weights(bary.size()), chained(bary.size());
  DeviceBuffer<float> coordinates(voxels * D);
  const tetvox::ConnectivityView<D> device_connectivity{indices.get(), num_vertices, num};

  cudaStream_t stream;
  check(cudaStreamCreate(&stream));
  tetvox::cuda::setup_simplices(device_mesh, tetvox::default_snap_bits, device_setup, stream);
  const auto device_skipped = tetvox::cuda::count_skipped(device_status.get(), num, stream);
  tetvox::cuda::locate(device_setup, shape, located.get(), stream);
  tetvox::cuda::barycentrics(device_setup, shape, located.get(), chained.get(), stream);
  tetvox::cuda::rasterize(device_setup, shape, ids.get(), weights.get(), stream);
  tetvox::cuda::count_claims(device_setup, shape, counts.get(), stream);
  // Taking the vertex positions as values must reproduce each owned voxel's coordinates.
  tetvox::cuda::interpolate(ids.get(), weights.get(), device_connectivity, vertices.get(), voxels,
                            D, tetvox::ChannelLayout::first, coordinates.get(), stream);
  check(cudaStreamSynchronize(stream));
  check(cudaStreamDestroy(stream));

  // Both the separate ops and the fused op must reproduce the CPU raster byte for byte.
  const bool match = device_skipped.inverted == skipped.inverted &&
                     device_skipped.outside_window == skipped.outside_window &&
                     device_status.matches(status) && n.matches(normals) && c.matches(offsets) &&
                     f.matches(fractions) && scale.matches(bary_scale) && lo.matches(box_lo) &&
                     hi.matches(box_hi) && located.matches(simplex_id) && chained.matches(bary) &&
                     ids.matches(simplex_id) && weights.matches(bary) && counts.matches(claims);
  std::printf("tetvox: %zuD CUDA raster outputs %s the CPU bit for bit\n", D,
              match ? "match" : "differ from");
  if (!match) {
    return false;
  }
  const auto field = coordinates.download();
  for (int64_t i = 0; i < voxels; ++i) {
    int64_t rest = i;
    for (std::size_t d = D; d > 0; --d) {
      const float expected = simplex_id[i] < 0 ? 0.0f : static_cast<float>(rest % (side + 1));
      if (!(std::abs(field[(d - 1) * voxels + i] - expected) <= kTol)) {
        std::printf("tetvox: %zuD CUDA coordinate interpolation failed\n", D);
        return false;
      }
      rest /= side + 1;
    }
  }
#endif

  // The half-open box [0, side)^D is owned exactly once; the layers at index side are not owned.
  int64_t errors = 0;
  for (int64_t i = 0; i < voxels; ++i) {
    bool inside = true;
    for (int64_t rest = i; rest > 0; rest /= side + 1) {
      inside = inside && rest % (side + 1) < side;
    }
    errors += (claims[i] != (inside ? 1 : 0)) || ((simplex_id[i] >= 0) != inside);
  }
  std::printf("tetvox: %zuD Kuhn cube, %lld inverted, %lld outside window, %lld voxel errors\n", D,
              static_cast<long long>(skipped.inverted),
              static_cast<long long>(skipped.outside_window), static_cast<long long>(errors));
  const tetvox::ConnectivityView<D> connectivity{simplices.data(), num_vertices, num};
#if TETVOX_CUDA_ENABLED
  const DeviceRaster<D> raster{device_setup, device_connectivity, ids.get(), weights.get()};
#endif
  return skipped.inverted == 0 && skipped.outside_window == 0 && errors == 0 &&
         check_interpolation(
#if TETVOX_CUDA_ENABLED
             raster,
#endif
             setup, connectivity, shape, positions, simplex_id, bary) &&
         check_samseg(
#if TETVOX_CUDA_ENABLED
             raster,
#endif
             setup, connectivity, shape, positions, simplex_id);
}

}  // namespace

int main() {
  const int devices = tetvox::device_count();
  std::printf("tetvox (CUDA %s): %d CUDA device(s) visible\n",
              tetvox::cuda_enabled ? "enabled" : "disabled", devices);
  // A CUDA build is checked on a machine with a GPU; a CPU-only build must report none.
  const bool devices_ok = tetvox::cuda_enabled ? devices >= 1 : devices == 0;
  const bool cubes_ok =
      rasterize_kuhn_cube<1>() && rasterize_kuhn_cube<2>() && rasterize_kuhn_cube<3>();
  return devices_ok && cubes_ok ? 0 : 1;
}
