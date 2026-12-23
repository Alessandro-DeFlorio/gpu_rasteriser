// tetvox._core: the nanobind module (ADR 0001, 0009, 0010, 0012). One overload per backend and
// dtype; nanobind overload resolution dispatches on device, dtype and number of array dimensions.
// Arrays are never converted or copied (noconvert): a wrong dtype, layout, device or ndim is a
// TypeError (ADR 0008). Each binding reads the simplex dimension D from the array shapes, calls the
// matching instantiation and checks that the shapes agree with D (ValueError otherwise); everything
// else is validated by the C++ ops.
//
// A SimplexSetup crosses the boundary as its seven arrays, in field order (ADR 0009). Every op ends
// with `stream`, a cudaStream_t handle: the CUDA overloads queue their work on it, the CPU ones
// ignore it, so the Python wrappers call both in the same way (ADR 0012).
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/tuple.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <tuple>
#include <utility>

#include "tetvox/config.hpp"
#include "tetvox/cpu.hpp"
#include "tetvox/device.hpp"
#if TETVOX_CUDA_ENABLED
#include "cuda_device_scope.hpp"
#include "tetvox/cuda.hpp"
#endif

namespace nb = nanobind;

namespace {

// Dev is nb::device::cpu or nb::device::cuda.
template <class V, std::size_t N, class Dev>
using Array = nb::ndarray<V, nb::ndim<N>, nb::c_contig, Dev>;
// A grid of any dimension; its ndim is checked against D.
template <class V, class Dev>
using Grid = nb::ndarray<V, nb::c_contig, Dev>;

// SimplexSetup fields; C is const for the consumers, which only read the record.
template <class C, class Dev>
using Normals = Array<C, 3, Dev>;  // (T, D + 1, D)
template <class C, class Dev>
using Offsets = Array<C, 2, Dev>;  // (T, D + 1)
template <class C, class Dev>
using Fractions = Array<C, 2, Dev>;  // (T, D + 1)
template <class C, class Dev>
using BaryScale = Array<C, 1, Dev>;  // (T,)
template <class C, class Dev>
using Box = Array<C, 2, Dev>;  // (T, D)
template <class C, class Dev>
using Status = Array<C, 1, Dev>;  // (T,)

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::invalid_argument(message);
  }
}

// The CPU ops behind the signature of their CUDA twins: the stream is ignored (ADR 0012).
struct Cpu {
  using Device = nb::device::cpu;

  // The CPU has no device to select.
  struct Scope {
    template <class... Arrays>
    explicit Scope(const Arrays&...) {}
    void restore() {}
  };

  template <class T, std::size_t D>
  static void setup_simplices(const tetvox::MeshView<T, D>& mesh, int snap_bits,
                              const tetvox::SimplexSetupView<T, D>& out, std::uintptr_t) {
    tetvox::cpu::setup_simplices(mesh, snap_bits, out);
  }
  static tetvox::SkippedSimplices count_skipped(const tetvox::SimplexStatus* status,
                                                int64_t num_simplices, std::uintptr_t) {
    return tetvox::cpu::count_skipped(status, num_simplices);
  }
  template <class T, std::size_t D>
  static void locate(const tetvox::SimplexSetupView<T, D>& s, tetvox::GridShape<D> shape,
                     int32_t* simplex_id, std::uintptr_t) {
    tetvox::cpu::locate(s, shape, simplex_id);
  }
  template <class T, std::size_t D>
  static void barycentrics(const tetvox::SimplexSetupView<T, D>& s, tetvox::GridShape<D> shape,
                           const int32_t* simplex_id, T* bary, std::uintptr_t) {
    tetvox::cpu::barycentrics(s, shape, simplex_id, bary);
  }
  template <class T, std::size_t D>
  static void rasterize(const tetvox::SimplexSetupView<T, D>& s, tetvox::GridShape<D> shape,
                        int32_t* simplex_id, T* bary, std::uintptr_t) {
    tetvox::cpu::rasterize(s, shape, simplex_id, bary);
  }
  template <class T, std::size_t D>
  static void count_claims(const tetvox::SimplexSetupView<T, D>& s, tetvox::GridShape<D> shape,
                           int32_t* claims, std::uintptr_t) {
    tetvox::cpu::count_claims(s, shape, claims);
  }
  template <class T, std::size_t D>
  static void interpolate(const int32_t* ids, const T* bary,
                          const tetvox::ConnectivityView<D>& connectivity, const T* values,
                          int64_t samples, int64_t channels, tetvox::ChannelLayout layout, T* field,
                          std::uintptr_t) {
    tetvox::cpu::interpolate(ids, bary, connectivity, values, samples, channels, layout, field);
  }
  template <class T, std::size_t D>
  static void interpolate_vjp_values(const int32_t* ids, const T* bary,
                                     const tetvox::ConnectivityView<D>& connectivity,
                                     const T* grad_field, int64_t samples, int64_t channels,
                                     tetvox::ChannelLayout layout, T* grad_values, std::uintptr_t) {
    tetvox::cpu::interpolate_vjp_values(ids, bary, connectivity, grad_field, samples, channels,
                                        layout, grad_values);
  }
  template <class T, std::size_t D>
  static void interpolate_vjp_bary(const int32_t* ids,
                                   const tetvox::ConnectivityView<D>& connectivity, const T* values,
                                   const T* grad_field, int64_t samples, int64_t channels,
                                   tetvox::ChannelLayout layout, T* grad_bary, std::uintptr_t) {
    tetvox::cpu::interpolate_vjp_bary(ids, connectivity, values, grad_field, samples, channels,
                                      layout, grad_bary);
  }
  template <class T, std::size_t D>
  static void simplex_moments(const tetvox::SimplexSetupView<T, D>& setup, const int32_t* ids,
                              const T* bary, const T* grad_bary, int64_t samples, T* moments,
                              std::uintptr_t) {
    tetvox::cpu::simplex_moments(setup, ids, bary, grad_bary, samples, moments);
  }
  template <class T, std::size_t D>
  static void vertex_grad(const tetvox::SimplexSetupView<T, D>& setup,
                          const tetvox::ConnectivityView<D>& connectivity, const T* moments,
                          T* grad_positions, std::uintptr_t) {
    tetvox::cpu::vertex_grad(setup, connectivity, moments, grad_positions);
  }
  template <class T, std::size_t D>
  static double accumulate_samseg(const tetvox::SimplexSetupView<T, D>& setup,
                                  tetvox::GridShape<D> shape,
                                  const tetvox::ConnectivityView<D>& connectivity, const T* alphas,
                                  const T* likelihoods, int64_t channels,
                                  tetvox::ChannelLayout layout, const bool* mask,
                                  double evidence_floor, T* moments, std::uintptr_t) {
    return tetvox::cpu::accumulate_samseg(setup, shape, connectivity, alphas, likelihoods, channels,
                                          layout, mask, evidence_floor, moments);
  }
};

#if TETVOX_CUDA_ENABLED
// The CUDA ops, taking the stream as the integer handle Python passes.
struct Cuda {
  using Device = nb::device::cuda;

  // Runs a call on the CUDA device of its arrays, which must all be on one device (ValueError
  // otherwise). An optional array that is absent has no device. A binding calls restore() after
  // its op (ADR 0012).
  class Scope : public tetvox::bindings::DeviceScope {
   public:
    template <class... Arrays>
    explicit Scope(const Arrays&... arrays) : DeviceScope(common_device(arrays...)) {}

   private:
    template <class First, class... Rest>
    static int common_device(const First& first, const Rest&... rest) {
      require(((!rest.is_valid() || rest.device_id() == first.device_id()) && ...),
              "the arrays are on different CUDA devices");
      return first.device_id();
    }
  };

  static cudaStream_t handle(std::uintptr_t stream) {
    return reinterpret_cast<cudaStream_t>(stream);
  }

  template <class T, std::size_t D>
  static void setup_simplices(const tetvox::MeshView<T, D>& mesh, int snap_bits,
                              const tetvox::SimplexSetupView<T, D>& out, std::uintptr_t stream) {
    tetvox::cuda::setup_simplices(mesh, snap_bits, out, handle(stream));
  }
  static tetvox::SkippedSimplices count_skipped(const tetvox::SimplexStatus* status,
                                                int64_t num_simplices, std::uintptr_t stream) {
    return tetvox::cuda::count_skipped(status, num_simplices, handle(stream));
  }
  template <class T, std::size_t D>
  static void locate(const tetvox::SimplexSetupView<T, D>& s, tetvox::GridShape<D> shape,
                     int32_t* simplex_id, std::uintptr_t stream) {
    tetvox::cuda::locate(s, shape, simplex_id, handle(stream));
  }
  template <class T, std::size_t D>
  static void barycentrics(const tetvox::SimplexSetupView<T, D>& s, tetvox::GridShape<D> shape,
                           const int32_t* simplex_id, T* bary, std::uintptr_t stream) {
    tetvox::cuda::barycentrics(s, shape, simplex_id, bary, handle(stream));
  }
  template <class T, std::size_t D>
  static void rasterize(const tetvox::SimplexSetupView<T, D>& s, tetvox::GridShape<D> shape,
                        int32_t* simplex_id, T* bary, std::uintptr_t stream) {
    tetvox::cuda::rasterize(s, shape, simplex_id, bary, handle(stream));
  }
  template <class T, std::size_t D>
  static void count_claims(const tetvox::SimplexSetupView<T, D>& s, tetvox::GridShape<D> shape,
                           int32_t* claims, std::uintptr_t stream) {
    tetvox::cuda::count_claims(s, shape, claims, handle(stream));
  }
  template <class T, std::size_t D>
  static void interpolate(const int32_t* ids, const T* bary,
                          const tetvox::ConnectivityView<D>& connectivity, const T* values,
                          int64_t samples, int64_t channels, tetvox::ChannelLayout layout, T* field,
                          std::uintptr_t stream) {
    tetvox::cuda::interpolate(ids, bary, connectivity, values, samples, channels, layout, field,
                              handle(stream));
  }
  template <class T, std::size_t D>
  static void interpolate_vjp_values(const int32_t* ids, const T* bary,
                                     const tetvox::ConnectivityView<D>& connectivity,
                                     const T* grad_field, int64_t samples, int64_t channels,
                                     tetvox::ChannelLayout layout, T* grad_values,
                                     std::uintptr_t stream) {
    tetvox::cuda::interpolate_vjp_values(ids, bary, connectivity, grad_field, samples, channels,
                                         layout, grad_values, handle(stream));
  }
  template <class T, std::size_t D>
  static void interpolate_vjp_bary(const int32_t* ids,
                                   const tetvox::ConnectivityView<D>& connectivity, const T* values,
                                   const T* grad_field, int64_t samples, int64_t channels,
                                   tetvox::ChannelLayout layout, T* grad_bary,
                                   std::uintptr_t stream) {
    tetvox::cuda::interpolate_vjp_bary(ids, connectivity, values, grad_field, samples, channels,
                                       layout, grad_bary, handle(stream));
  }
  template <class T, std::size_t D>
  static void simplex_moments(const tetvox::SimplexSetupView<T, D>& setup, const int32_t* ids,
                              const T* bary, const T* grad_bary, int64_t samples, T* moments,
                              std::uintptr_t stream) {
    tetvox::cuda::simplex_moments(setup, ids, bary, grad_bary, samples, moments, handle(stream));
  }
  template <class T, std::size_t D>
  static void vertex_grad(const tetvox::SimplexSetupView<T, D>& setup,
                          const tetvox::ConnectivityView<D>& connectivity, const T* moments,
                          T* grad_positions, std::uintptr_t stream) {
    tetvox::cuda::vertex_grad(setup, connectivity, moments, grad_positions, handle(stream));
  }
  template <class T, std::size_t D>
  static double accumulate_samseg(const tetvox::SimplexSetupView<T, D>& setup,
                                  tetvox::GridShape<D> shape,
                                  const tetvox::ConnectivityView<D>& connectivity, const T* alphas,
                                  const T* likelihoods, int64_t channels,
                                  tetvox::ChannelLayout layout, const bool* mask,
                                  double evidence_floor, T* moments, std::uintptr_t stream) {
    return tetvox::cuda::accumulate_samseg(setup, shape, connectivity, alphas, likelihoods,
                                           channels, layout, mask, evidence_floor, moments,
                                           handle(stream));
  }
};
#endif

// Calls f.template operator()<D>() with the compile-time D equal to dim.
template <std::size_t D = 1, class F>
void with_dim(std::size_t dim, F&& f) {
  if constexpr (D <= tetvox::max_dim) {
    if (dim == D) {
      f.template operator()<D>();
      return;
    }
    with_dim<D + 1>(dim, std::forward<F>(f));
  } else {
    throw std::invalid_argument("the simplex dimension D must be 1, 2 or 3");
  }
}

// The view on a SimplexSetup, after checking that its arrays agree on the number of simplices and
// on D.
template <class T, std::size_t D, class I64, class R, class U8, class Dev>
tetvox::SimplexSetupView<T, D> make_view(const Normals<I64, Dev>& normals,
                                         const Offsets<I64, Dev>& offsets,
                                         const Fractions<R, Dev>& fractions,
                                         const BaryScale<R, Dev>& bary_scale,
                                         const Box<I64, Dev>& box_lo, const Box<I64, Dev>& box_hi,
                                         const Status<U8, Dev>& status) {
  const size_t n = status.shape(0);
  require(normals.shape(0) == n && offsets.shape(0) == n && fractions.shape(0) == n &&
              bary_scale.shape(0) == n && box_lo.shape(0) == n && box_hi.shape(0) == n,
          "the SimplexSetup arrays disagree on the number of simplices");
  require(normals.shape(1) == D + 1 && normals.shape(2) == D && offsets.shape(1) == D + 1 &&
              fractions.shape(1) == D + 1 && box_lo.shape(1) == D && box_hi.shape(1) == D,
          "the SimplexSetup arrays disagree on the dimension D");
  return tetvox::SimplexSetupView<T, D>{
      static_cast<int64_t>(n),
      const_cast<int64_t*>(normals.data()),
      const_cast<int64_t*>(offsets.data()),
      const_cast<T*>(fractions.data()),
      const_cast<T*>(bary_scale.data()),
      const_cast<int64_t*>(box_lo.data()),
      const_cast<int64_t*>(box_hi.data()),
      reinterpret_cast<tetvox::SimplexStatus*>(const_cast<uint8_t*>(status.data())),
  };
}

// The grid shape of a D-dimensional grid array.
template <std::size_t D, class A>
tetvox::GridShape<D> grid_shape(const A& grid, const char* name) {
  require(grid.ndim() == D, name);
  tetvox::GridShape<D> shape{};
  for (std::size_t d = 0; d < D; ++d) {
    shape[d] = static_cast<int64_t>(grid.shape(d));
  }
  return shape;
}

// bary must have the shape (*grid, D).
template <std::size_t D, class B>
void require_bary_shape(const tetvox::GridShape<D>& grid, const B& bary) {
  bool same = bary.ndim() == D + 1 && bary.shape(D) == D;
  for (std::size_t d = 0; same && d < D; ++d) {
    same = static_cast<int64_t>(bary.shape(d)) == grid[d];
  }
  require(same, "bary must have the shape (*simplex_id.shape, D)");
}

auto setup_args() {
  return std::make_tuple(nb::arg("normals").noconvert(), nb::arg("offsets").noconvert(),
                         nb::arg("fractions").noconvert(), nb::arg("bary_scale").noconvert(),
                         nb::arg("box_lo").noconvert(), nb::arg("box_hi").noconvert(),
                         nb::arg("status").noconvert());
}

// m.def with `before`, the seven SimplexSetup arguments, `after`, then the stream; the GIL is
// released.
template <class F, class... Before, class... After>
void def_op(nb::module_& m, const char* name, F f, std::tuple<Before...> before,
            std::tuple<After...> after) {
  std::apply(
      [&](auto&&... args) {
        m.def(name, f, args..., nb::arg("stream"), nb::call_guard<nb::gil_scoped_release>());
      },
      std::tuple_cat(std::move(before), setup_args(), std::move(after)));
}

constexpr const char* grid_ndim_message = "the grid array must have D dimensions";

// The ops of one backend (Cpu or Cuda) for one real dtype.
template <class T, class Backend>
void bind_ops(nb::module_& m) {
  using Dev = typename Backend::Device;
  using Scope = typename Backend::Scope;
  using I64 = const int64_t;
  using R = const T;
  using U8 = const uint8_t;

  def_op(
      m, "setup_simplices",
      [](Array<const T, 2, Dev> positions, Array<const int32_t, 2, Dev> simplices, int snap_bits,
         Normals<int64_t, Dev> normals, Offsets<int64_t, Dev> offsets, Fractions<T, Dev> fractions,
         BaryScale<T, Dev> bary_scale, Box<int64_t, Dev> box_lo, Box<int64_t, Dev> box_hi,
         Status<uint8_t, Dev> status, std::uintptr_t stream) {
        with_dim(positions.shape(1), [&]<std::size_t D>() {
          require(simplices.shape(1) == D + 1, "simplices must have D + 1 columns");
          const auto out =
              make_view<T, D>(normals, offsets, fractions, bary_scale, box_lo, box_hi, status);
          require(out.num_simplices == static_cast<int64_t>(simplices.shape(0)),
                  "the SimplexSetup arrays and simplices disagree on the number of simplices");
          const tetvox::MeshView<T, D> mesh{positions.data(), simplices.data(),
                                            static_cast<int64_t>(positions.shape(0)),
                                            out.num_simplices};
          Scope scope(positions, simplices, normals, offsets, fractions, bary_scale, box_lo, box_hi,
                      status);
          Backend::setup_simplices(mesh, snap_bits, out, stream);
          scope.restore();
        });
      },
      std::make_tuple(nb::arg("positions").noconvert(), nb::arg("simplices").noconvert(),
                      nb::arg("snap_bits")),
      std::tuple<>{});

  def_op(
      m, "locate",
      [](Normals<I64, Dev> normals, Offsets<I64, Dev> offsets, Fractions<R, Dev> fractions,
         BaryScale<R, Dev> bary_scale, Box<I64, Dev> box_lo, Box<I64, Dev> box_hi,
         Status<U8, Dev> status, Grid<int32_t, Dev> simplex_id, std::uintptr_t stream) {
        with_dim(box_lo.shape(1), [&]<std::size_t D>() {
          const auto s =
              make_view<T, D>(normals, offsets, fractions, bary_scale, box_lo, box_hi, status);
          const auto shape = grid_shape<D>(simplex_id, grid_ndim_message);
          Scope scope(normals, offsets, fractions, bary_scale, box_lo, box_hi, status, simplex_id);
          Backend::locate(s, shape, simplex_id.data(), stream);
          scope.restore();
        });
      },
      std::tuple<>{}, std::make_tuple(nb::arg("simplex_id").noconvert()));

  def_op(
      m, "barycentrics",
      [](Normals<I64, Dev> normals, Offsets<I64, Dev> offsets, Fractions<R, Dev> fractions,
         BaryScale<R, Dev> bary_scale, Box<I64, Dev> box_lo, Box<I64, Dev> box_hi,
         Status<U8, Dev> status, Grid<const int32_t, Dev> simplex_id, Grid<T, Dev> bary,
         std::uintptr_t stream) {
        with_dim(box_lo.shape(1), [&]<std::size_t D>() {
          const auto s =
              make_view<T, D>(normals, offsets, fractions, bary_scale, box_lo, box_hi, status);
          const auto shape = grid_shape<D>(simplex_id, grid_ndim_message);
          require_bary_shape(shape, bary);
          Scope scope(normals, offsets, fractions, bary_scale, box_lo, box_hi, status, simplex_id,
                      bary);
          Backend::barycentrics(s, shape, simplex_id.data(), bary.data(), stream);
          scope.restore();
        });
      },
      std::tuple<>{},
      std::make_tuple(nb::arg("simplex_id").noconvert(), nb::arg("bary").noconvert()));

  def_op(
      m, "rasterize",
      [](Normals<I64, Dev> normals, Offsets<I64, Dev> offsets, Fractions<R, Dev> fractions,
         BaryScale<R, Dev> bary_scale, Box<I64, Dev> box_lo, Box<I64, Dev> box_hi,
         Status<U8, Dev> status, Grid<int32_t, Dev> simplex_id, Grid<T, Dev> bary,
         std::uintptr_t stream) {
        with_dim(box_lo.shape(1), [&]<std::size_t D>() {
          const auto s =
              make_view<T, D>(normals, offsets, fractions, bary_scale, box_lo, box_hi, status);
          const auto shape = grid_shape<D>(simplex_id, grid_ndim_message);
          require_bary_shape(shape, bary);
          Scope scope(normals, offsets, fractions, bary_scale, box_lo, box_hi, status, simplex_id,
                      bary);
          Backend::rasterize(s, shape, simplex_id.data(), bary.data(), stream);
          scope.restore();
        });
      },
      std::tuple<>{},
      std::make_tuple(nb::arg("simplex_id").noconvert(), nb::arg("bary").noconvert()));

  def_op(
      m, "count_claims",
      [](Normals<I64, Dev> normals, Offsets<I64, Dev> offsets, Fractions<R, Dev> fractions,
         BaryScale<R, Dev> bary_scale, Box<I64, Dev> box_lo, Box<I64, Dev> box_hi,
         Status<U8, Dev> status, Grid<int32_t, Dev> claims, std::uintptr_t stream) {
        with_dim(box_lo.shape(1), [&]<std::size_t D>() {
          const auto s =
              make_view<T, D>(normals, offsets, fractions, bary_scale, box_lo, box_hi, status);
          const auto shape = grid_shape<D>(claims, grid_ndim_message);
          Scope scope(normals, offsets, fractions, bary_scale, box_lo, box_hi, status, claims);
          Backend::count_claims(s, shape, claims.data(), stream);
          scope.restore();
        });
      },
      std::tuple<>{}, std::make_tuple(nb::arg("claims").noconvert()));
}

// A slice or gathered sample vector can have fewer axes than the original raster.
// Validate the full shape before passing a flat count to the C++ operation.
template <std::size_t D, class Ids>
int64_t sample_count(const Ids& ids) {
  require(ids.ndim() >= 1 && ids.ndim() <= D, "simplex_id must have rank 1 through D");
  // An empty grid can have leading extents whose product would overflow.
  for (std::size_t d = 0; d < ids.ndim(); ++d) {
    if (ids.shape(d) == 0) {
      return 0;
    }
  }
  int64_t count = 1;
  for (std::size_t d = 0; d < ids.ndim(); ++d) {
    const int64_t extent = static_cast<int64_t>(ids.shape(d));
    require(count <= INT64_MAX / extent, "sample count overflow");
    count *= extent;
  }
  return count;
}

template <class Ids, class A>
void require_sample_shape(const Ids& ids, const A& array, std::size_t components,
                          tetvox::ChannelLayout layout, const char* message) {
  const bool first = layout == tetvox::ChannelLayout::first;
  require(array.ndim() == ids.ndim() + 1 && array.shape(first ? 0 : ids.ndim()) == components,
          message);
  for (std::size_t d = 0; d < ids.ndim(); ++d) {
    require(array.shape(first ? d + 1 : d) == ids.shape(d), message);
  }
}

using Layout = tetvox::ChannelLayout;

template <class Ids, class Simplices, class F>
void with_samples(const Ids& ids, const Simplices& simplices, int64_t num_vertices,
                  int channel_axis, F&& f) {
  require(channel_axis == -1 || channel_axis == 0, "channel_axis must be -1 or 0");
  const auto layout = channel_axis == 0 ? Layout::first : Layout::last;
  const auto width = simplices.shape(1);
  with_dim(width == 0 ? 0 : width - 1, [&]<std::size_t D>() {
    const tetvox::ConnectivityView<D> connectivity{simplices.data(), num_vertices,
                                                   static_cast<int64_t>(simplices.shape(0))};
    f(connectivity, sample_count<D>(ids), layout);
  });
}

// Ops 7-9 of one backend for one real dtype. Each checks its layout, dimension and shapes
// before the Scope can select a device (ADR 0012, amendment 2).
template <class T, class Backend>
void bind_interpolate(nb::module_& m) {
  using Dev = typename Backend::Device;
  using Ids = Grid<const int32_t, Dev>;
  using Simplices = Array<const int32_t, 2, Dev>;
  using Input = Grid<const T, Dev>;
  using Values = Array<const T, 2, Dev>;
  m.def(
      "interpolate",
      [](Ids simplex_id, Input bary, Simplices simplices, Values values, int channel_axis,
         Grid<T, Dev> field, std::uintptr_t stream) {
        with_samples(
            simplex_id, simplices, static_cast<int64_t>(values.shape(0)), channel_axis,
            [&]<std::size_t D>(const tetvox::ConnectivityView<D>& connectivity, int64_t samples,
                               Layout layout) {
              require_sample_shape(simplex_id, bary, D, Layout::last,
                                   "bary must have shape (*simplex_id.shape, D)");
              require_sample_shape(simplex_id, field, values.shape(1), layout,
                                   "field shape disagrees with simplex_id, values or channel_axis");
              typename Backend::Scope scope(simplex_id, bary, simplices, values, field);
              Backend::interpolate(simplex_id.data(), bary.data(), connectivity, values.data(),
                                   samples, static_cast<int64_t>(values.shape(1)), layout,
                                   field.data(), stream);
              scope.restore();
            });
      },
      nb::arg("simplex_id").noconvert(), nb::arg("bary").noconvert(),
      nb::arg("simplices").noconvert(), nb::arg("values").noconvert(), nb::arg("channel_axis"),
      nb::arg("field").noconvert(), nb::arg("stream"), nb::call_guard<nb::gil_scoped_release>());

  m.def(
      "interpolate_vjp_values",
      [](Ids simplex_id, Input bary, Simplices simplices, Input grad_field, int64_t num_vertices,
         int channel_axis, Array<T, 2, Dev> grad_values, std::uintptr_t stream) {
        require(num_vertices == static_cast<int64_t>(grad_values.shape(0)),
                "grad_values must have num_vertices rows");
        with_samples(
            simplex_id, simplices, num_vertices, channel_axis,
            [&]<std::size_t D>(const tetvox::ConnectivityView<D>& connectivity, int64_t samples,
                               Layout layout) {
              require_sample_shape(simplex_id, bary, D, Layout::last,
                                   "bary must have shape (*simplex_id.shape, D)");
              require_sample_shape(
                  simplex_id, grad_field, grad_values.shape(1), layout,
                  "grad_field shape disagrees with simplex_id, grad_values or channel_axis");
              typename Backend::Scope scope(simplex_id, bary, simplices, grad_field, grad_values);
              Backend::interpolate_vjp_values(
                  simplex_id.data(), bary.data(), connectivity, grad_field.data(), samples,
                  static_cast<int64_t>(grad_values.shape(1)), layout, grad_values.data(), stream);
              scope.restore();
            });
      },
      nb::arg("simplex_id").noconvert(), nb::arg("bary").noconvert(),
      nb::arg("simplices").noconvert(), nb::arg("grad_field").noconvert(), nb::arg("num_vertices"),
      nb::arg("channel_axis"), nb::arg("grad_values").noconvert(), nb::arg("stream"),
      nb::call_guard<nb::gil_scoped_release>());

  m.def(
      "interpolate_vjp_bary",
      [](Ids simplex_id, Simplices simplices, Values values, Input grad_field, int channel_axis,
         Grid<T, Dev> grad_bary, std::uintptr_t stream) {
        with_samples(
            simplex_id, simplices, static_cast<int64_t>(values.shape(0)), channel_axis,
            [&]<std::size_t D>(const tetvox::ConnectivityView<D>& connectivity, int64_t samples,
                               Layout layout) {
              require_sample_shape(
                  simplex_id, grad_field, values.shape(1), layout,
                  "grad_field shape disagrees with simplex_id, values or channel_axis");
              require_sample_shape(simplex_id, grad_bary, D, Layout::last,
                                   "grad_bary must have shape (*simplex_id.shape, D)");
              typename Backend::Scope scope(simplex_id, simplices, values, grad_field, grad_bary);
              Backend::interpolate_vjp_bary(
                  simplex_id.data(), connectivity, values.data(), grad_field.data(), samples,
                  static_cast<int64_t>(values.shape(1)), layout, grad_bary.data(), stream);
              scope.restore();
            });
      },
      nb::arg("simplex_id").noconvert(), nb::arg("simplices").noconvert(),
      nb::arg("values").noconvert(), nb::arg("grad_field").noconvert(), nb::arg("channel_axis"),
      nb::arg("grad_bary").noconvert(), nb::arg("stream"),
      nb::call_guard<nb::gil_scoped_release>());
}

// Ops 10 and 11. Validate all shapes before selecting a device, as for ops 7-9.
template <class T, class Backend>
void bind_geometry(nb::module_& m) {
  using Dev = typename Backend::Device;
  using I64 = const int64_t;
  using R = const T;
  using U8 = const uint8_t;
  using Ids = Grid<const int32_t, Dev>;
  using Simplices = Array<const int32_t, 2, Dev>;
  using Input = Grid<const T, Dev>;

  def_op(
      m, "simplex_moments",
      [](Normals<I64, Dev> normals, Offsets<I64, Dev> offsets, Fractions<R, Dev> fractions,
         BaryScale<R, Dev> bary_scale, Box<I64, Dev> box_lo, Box<I64, Dev> box_hi,
         Status<U8, Dev> status, Ids simplex_id, Input bary, Input grad_bary,
         Array<T, 3, Dev> moments, std::uintptr_t stream) {
        with_dim(box_lo.shape(1), [&]<std::size_t D>() {
          const auto setup =
              make_view<T, D>(normals, offsets, fractions, bary_scale, box_lo, box_hi, status);
          const int64_t samples = sample_count<D>(simplex_id);
          require_sample_shape(simplex_id, bary, D, Layout::last,
                               "bary must have shape (*simplex_id.shape, D)");
          require_sample_shape(simplex_id, grad_bary, D, Layout::last,
                               "grad_bary must have shape (*simplex_id.shape, D)");
          require(moments.shape(0) == status.shape(0) && moments.shape(1) == D + 1 &&
                      moments.shape(2) == D,
                  "moments must have shape (num_simplices, D + 1, D)");
          typename Backend::Scope scope(normals, offsets, fractions, bary_scale, box_lo, box_hi,
                                        status, simplex_id, bary, grad_bary, moments);
          Backend::simplex_moments(setup, simplex_id.data(), bary.data(), grad_bary.data(), samples,
                                   moments.data(), stream);
          scope.restore();
        });
      },
      std::tuple<>{},
      std::make_tuple(nb::arg("simplex_id").noconvert(), nb::arg("bary").noconvert(),
                      nb::arg("grad_bary").noconvert(), nb::arg("moments").noconvert()));

  def_op(
      m, "vertex_grad",
      [](Normals<I64, Dev> normals, Offsets<I64, Dev> offsets, Fractions<R, Dev> fractions,
         BaryScale<R, Dev> bary_scale, Box<I64, Dev> box_lo, Box<I64, Dev> box_hi,
         Status<U8, Dev> status, Simplices simplices, Array<R, 3, Dev> moments,
         int64_t num_vertices, Array<T, 2, Dev> grad_positions, std::uintptr_t stream) {
        with_dim(box_lo.shape(1), [&]<std::size_t D>() {
          const auto setup =
              make_view<T, D>(normals, offsets, fractions, bary_scale, box_lo, box_hi, status);
          require(simplices.shape(1) == D + 1, "simplices must have D + 1 columns");
          require(moments.shape(0) == status.shape(0) && moments.shape(1) == D + 1 &&
                      moments.shape(2) == D,
                  "moments must have shape (num_simplices, D + 1, D)");
          require(static_cast<int64_t>(grad_positions.shape(0)) == num_vertices &&
                      grad_positions.shape(1) == D,
                  "grad_positions must have shape (num_vertices, D)");
          const tetvox::ConnectivityView<D> connectivity{simplices.data(), num_vertices,
                                                         static_cast<int64_t>(simplices.shape(0))};
          require(connectivity.num_simplices == setup.num_simplices,
                  "setup and simplices disagree on the number of simplices");
          typename Backend::Scope scope(normals, offsets, fractions, bary_scale, box_lo, box_hi,
                                        status, simplices, moments, grad_positions);
          Backend::vertex_grad(setup, connectivity, moments.data(), grad_positions.data(), stream);
          scope.restore();
        });
      },
      std::tuple<>{},
      std::make_tuple(nb::arg("simplices").noconvert(), nb::arg("moments").noconvert(),
                      nb::arg("num_vertices"), nb::arg("grad_positions").noconvert()));
}

// Op 12. Validates all shapes before selecting a device, as for ops 7-11.
template <class T, class Backend>
void bind_cost(nb::module_& m) {
  using Dev = typename Backend::Device;
  using I64 = const int64_t;
  using R = const T;
  using U8 = const uint8_t;
  using Simplices = Array<const int32_t, 2, Dev>;
  using Input = Grid<const T, Dev>;
  using Values = Array<const T, 2, Dev>;

  def_op(
      m, "accumulate_samseg",
      [](Normals<I64, Dev> normals, Offsets<I64, Dev> offsets, Fractions<R, Dev> fractions,
         BaryScale<R, Dev> bary_scale, Box<I64, Dev> box_lo, Box<I64, Dev> box_hi,
         Status<U8, Dev> status, Simplices simplices, Values alphas, Input likelihoods,
         Grid<const bool, Dev> mask, double evidence_floor, int channel_axis,
         Array<T, 3, Dev> moments, std::uintptr_t stream) {
        require(channel_axis == -1 || channel_axis == 0, "channel_axis must be -1 or 0");
        const bool first = channel_axis == 0;
        double value = 0;
        with_dim(box_lo.shape(1), [&]<std::size_t D>() {
          const auto setup =
              make_view<T, D>(normals, offsets, fractions, bary_scale, box_lo, box_hi, status);
          require(simplices.shape(1) == D + 1, "simplices must have D + 1 columns");
          require(moments.shape(0) == status.shape(0) && moments.shape(1) == D + 1 &&
                      moments.shape(2) == D,
                  "moments must have shape (num_simplices, D + 1, D)");
          require(
              likelihoods.ndim() == D + 1 && likelihoods.shape(first ? 0 : D) == alphas.shape(1),
              "likelihoods must have D grid axes and the same channel count as alphas");
          tetvox::GridShape<D> shape{};
          for (std::size_t d = 0; d < D; ++d) {
            shape[d] = static_cast<int64_t>(likelihoods.shape(first ? d + 1 : d));
          }
          if (mask.is_valid()) {
            require(grid_shape<D>(mask, grid_ndim_message) == shape,
                    "mask shape must match the likelihood grid");
          }
          const tetvox::ConnectivityView<D> connectivity{simplices.data(),
                                                         static_cast<int64_t>(alphas.shape(0)),
                                                         static_cast<int64_t>(simplices.shape(0))};
          typename Backend::Scope scope(normals, offsets, fractions, bary_scale, box_lo, box_hi,
                                        status, simplices, alphas, likelihoods, mask, moments);
          value = Backend::accumulate_samseg(
              setup, shape, connectivity, alphas.data(), likelihoods.data(),
              static_cast<int64_t>(alphas.shape(1)), first ? Layout::first : Layout::last,
              mask.is_valid() ? mask.data() : nullptr, evidence_floor, moments.data(), stream);
          scope.restore();
        });
        return value;
      },
      std::tuple<>{},
      std::make_tuple(nb::arg("simplices").noconvert(), nb::arg("alphas").noconvert(),
                      nb::arg("likelihoods").noconvert(), nb::arg("mask").noconvert().none(),
                      nb::arg("evidence_floor"), nb::arg("channel_axis"),
                      nb::arg("moments").noconvert()));
}

template <class Backend>
void bind_backend(nb::module_& m) {
  m.def(
      "count_skipped",
      [](Status<const uint8_t, typename Backend::Device> status, std::uintptr_t stream) {
        typename Backend::Scope scope(status);
        const tetvox::SkippedSimplices s =
            Backend::count_skipped(reinterpret_cast<const tetvox::SimplexStatus*>(status.data()),
                                   static_cast<int64_t>(status.shape(0)), stream);
        scope.restore();
        return std::make_tuple(s.inverted, s.outside_window);
      },
      nb::arg("status").noconvert(), nb::arg("stream"), nb::call_guard<nb::gil_scoped_release>());
  bind_ops<float, Backend>(m);
  bind_ops<double, Backend>(m);
  bind_interpolate<float, Backend>(m);
  bind_interpolate<double, Backend>(m);
  bind_geometry<float, Backend>(m);
  bind_geometry<double, Backend>(m);
  bind_cost<float, Backend>(m);
  bind_cost<double, Backend>(m);
}

}  // namespace

NB_MODULE(_core, m) {
  m.doc() = "tetvox C++/CUDA core";
  m.attr("cuda_enabled") = tetvox::cuda_enabled;
  m.attr("default_snap_bits") = tetvox::default_snap_bits;
  m.attr("max_snap_bits") = tetvox::max_snap_bits;
  m.def("device_count", &tetvox::device_count,
        "Number of visible CUDA devices (always 0 in a CPU-only build).");
  bind_backend<Cpu>(m);
#if TETVOX_CUDA_ENABLED
  bind_backend<Cuda>(m);
#endif
}
