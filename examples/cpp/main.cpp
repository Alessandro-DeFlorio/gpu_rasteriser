// Minimal consumer of the installed tetvox C++ package (ADR 0004): reports the build, then
// rasterises a Kuhn cube in 1D, 2D and 3D. Check exactly-once ownership on the CPU and compare
// all six CUDA ops with the CPU in a CUDA build.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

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

  bool matches(const std::vector<T>& expected) const {
    std::vector<T> host(bytes_ / sizeof(T));
    check(cudaMemcpy(host.data(), data_, bytes_, cudaMemcpyDeviceToHost));
    return host.size() == expected.size() && std::memcmp(host.data(), expected.data(), bytes_) == 0;
  }

 private:
  void* data_ = nullptr;
  std::size_t bytes_;
};
#endif

// Side of the cube [0, side]^D, in voxels.
constexpr int64_t side = 3;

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

  cudaStream_t stream;
  check(cudaStreamCreate(&stream));
  tetvox::cuda::setup_simplices(device_mesh, tetvox::default_snap_bits, device_setup, stream);
  const auto device_skipped = tetvox::cuda::count_skipped(device_status.get(), num, stream);
  tetvox::cuda::locate(device_setup, shape, located.get(), stream);
  tetvox::cuda::barycentrics(device_setup, shape, located.get(), chained.get(), stream);
  tetvox::cuda::rasterize(device_setup, shape, ids.get(), weights.get(), stream);
  tetvox::cuda::count_claims(device_setup, shape, counts.get(), stream);
  check(cudaStreamSynchronize(stream));
  check(cudaStreamDestroy(stream));

  // Both the separate ops and the fused op must reproduce the CPU raster byte for byte.
  const bool match = device_skipped.inverted == skipped.inverted &&
                     device_skipped.outside_window == skipped.outside_window &&
                     device_status.matches(status) && n.matches(normals) && c.matches(offsets) &&
                     f.matches(fractions) && scale.matches(bary_scale) && lo.matches(box_lo) &&
                     hi.matches(box_hi) && located.matches(simplex_id) && chained.matches(bary) &&
                     ids.matches(simplex_id) && weights.matches(bary) && counts.matches(claims);
  std::printf("tetvox: %zuD CUDA outputs %s the CPU bit for bit\n", D,
              match ? "match" : "differ from");
  if (!match) {
    return false;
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
  return skipped.inverted == 0 && skipped.outside_window == 0 && errors == 0;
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
