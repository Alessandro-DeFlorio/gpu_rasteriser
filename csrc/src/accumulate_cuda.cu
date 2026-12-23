// The fused SAMSEG cost on CUDA (op 12, ADR 0018). The kernel is in accumulate_kernels.cuh.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "accumulate_kernels.cuh"
#include "interpolation_common.hpp"
#include "tetvox/cuda.hpp"

namespace tetvox::cuda {
namespace {

// The floor in the dtype of the mixture. One that turns infinite or vanishes there would change
// the objective silently, so it is rejected (ADR 0018, decisions 10 and 16).
template <Real T>
T checked_floor(double evidence_floor) {
  const T floor = static_cast<T>(evidence_floor);
  if (!std::isfinite(floor) || (floor == 0 && evidence_floor != 0)) {
    throw std::invalid_argument("evidence_floor is infinite or zero in the dtype of the arrays");
  }
  return floor;
}

// The zeroed cost slots of one call.
class CostSlots {
 public:
  explicit CostSlots(cudaStream_t stream) : slots_(detail::cost_slots, stream), stream_(stream) {
    detail::fill_bytes(slots_.get(), detail::cost_slots, detail::zero_byte, stream);
  }
  double* get() const { return slots_.get(); }

  // The sum of the slots once the queued work is done: waits for the stream.
  double read() const {
    double host[detail::cost_slots];
    detail::check(
        cudaMemcpyAsync(host, slots_.get(), sizeof(host), cudaMemcpyDeviceToHost, stream_));
    detail::check(cudaStreamSynchronize(stream_));
    double total = 0;
    for (const double slot : host) {
      total += slot;
    }
    return total;
  }

 private:
  detail::Temporary<double> slots_;
  cudaStream_t stream_;
};

// 16-bit row spans, or 64-bit ones on a grid whose rows are too long for them.
template <Real T, std::size_t D, ChannelLayout Layout>
void launch(const detail::SamsegJob<T, D, Layout>& job, cudaStream_t stream) {
  const auto kernel = job.shape[D - 1] <= UINT16_MAX ? detail::samseg_kernel<uint16_t, T, D, Layout>
                                                     : detail::samseg_kernel<int64_t, T, D, Layout>;
  detail::launch_batches<detail::batch_threads, detail::batch_simplices>(
      kernel, job, job.s.num_simplices, stream);
}

}  // namespace

template <Real T, std::size_t D>
double accumulate_samseg(const SimplexSetupView<T, D>& setup, GridShape<D> shape,
                         const ConnectivityView<D>& connectivity, const T* alphas,
                         const T* likelihoods, int64_t num_channels, ChannelLayout layout,
                         const bool* mask, double evidence_floor, T* moments, cudaStream_t stream) {
  const int64_t voxels = detail::check_samseg<T>(shape, connectivity.num_vertices, num_channels,
                                                 layout, evidence_floor);
  detail::check_accumulate(setup, shape, connectivity);
  const T floor = checked_floor<T>(evidence_floor);
  const int64_t count = setup.num_simplices;
  constexpr int64_t width = (D + 1) * D;
  static_assert(INT32_MAX * width <= detail::max_launch_items);  // rounding the double sums
  const detail::ByteRange out{moments, count, width};
  detail::check_disjoint(out, {{connectivity.simplices, count, D + 1},
                               {alphas, connectivity.num_vertices, num_channels},
                               {likelihoods, voxels, num_channels},
                               {mask, mask == nullptr ? 0 : voxels}});
  detail::check_disjoint(out, setup);
  if (count == 0) {
    return 0;
  }

  // The traversal also runs on an empty grid, where no simplex has rows: it finds skipped ones.
  double total = 0;
  detail::reduce_in_double(moments, count * width, stream, [&](double* sums) {
    const CostSlots slots(stream);
    const auto run = [&]<ChannelLayout Layout>() {
      launch(detail::SamsegJob<T, D, Layout>{setup, detail::to_extents(shape),
                                             connectivity.simplices, alphas, likelihoods, mask,
                                             num_channels, voxels, floor, sums, slots.get()},
             stream);
    };
    if (layout == ChannelLayout::last) {
      run.template operator()<ChannelLayout::last>();
    } else {
      run.template operator()<ChannelLayout::first>();
    }
    // Reading before the sums are freed keeps their memory in the pool for the next call. A wait
    // would return it to the system (docs/knowledge/rasteriser-cuda.md).
    total = slots.read();
  });
  if (std::isfinite(total)) {
    return total;
  }
  detail::fill_bytes(moments, count * width, detail::zero_byte, stream);
  return detail::rejected;
}

#define TETVOX_INSTANTIATE_ACCUMULATE(T, D)                                                        \
  template double accumulate_samseg<T, D>(const SimplexSetupView<T, D>&, GridShape<D>,             \
                                          const ConnectivityView<D>&, const T*, const T*, int64_t, \
                                          ChannelLayout, const bool*, double, T*, cudaStream_t);
TETVOX_INSTANTIATE_ACCUMULATE(float, 1)
TETVOX_INSTANTIATE_ACCUMULATE(float, 2)
TETVOX_INSTANTIATE_ACCUMULATE(float, 3)
TETVOX_INSTANTIATE_ACCUMULATE(double, 1)
TETVOX_INSTANTIATE_ACCUMULATE(double, 2)
TETVOX_INSTANTIATE_ACCUMULATE(double, 3)
#undef TETVOX_INSTANTIATE_ACCUMULATE

}  // namespace tetvox::cuda
