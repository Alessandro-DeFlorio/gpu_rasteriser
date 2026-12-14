#include "cpu_row_solvers.hpp"

#include "cpu_raster.hpp"

namespace bench {

template <tetvox::Real T, std::size_t D>
void cpu_locate(bool reject_first, const tetvox::SimplexSetupView<T, D>& s,
                const tetvox::GridShape<D>& shape, int32_t* simplex_id) {
  if (reject_first) {
    tetvox::cpu::detail::locate<true>(s, shape, simplex_id);
  } else {
    tetvox::cpu::detail::locate<false>(s, shape, simplex_id);
  }
}

template <tetvox::Real T, std::size_t D>
void cpu_rasterize(bool reject_first, const tetvox::SimplexSetupView<T, D>& s,
                   const tetvox::GridShape<D>& shape, int32_t* simplex_id, T* bary) {
  if (reject_first) {
    tetvox::cpu::detail::rasterize<true>(s, shape, simplex_id, bary);
  } else {
    tetvox::cpu::detail::rasterize<false>(s, shape, simplex_id, bary);
  }
}

#define BENCH_INSTANTIATE_CPU(T, D)                                              \
  template void cpu_locate<T, D>(bool, const tetvox::SimplexSetupView<T, D>&,    \
                                 const tetvox::GridShape<D>&, int32_t*);         \
  template void cpu_rasterize<T, D>(bool, const tetvox::SimplexSetupView<T, D>&, \
                                    const tetvox::GridShape<D>&, int32_t*, T*);
BENCH_INSTANTIATE_CPU(float, 1)
BENCH_INSTANTIATE_CPU(float, 2)
BENCH_INSTANTIATE_CPU(float, 3)
BENCH_INSTANTIATE_CPU(double, 1)
BENCH_INSTANTIATE_CPU(double, 2)
BENCH_INSTANTIATE_CPU(double, 3)
#undef BENCH_INSTANTIATE_CPU

}  // namespace bench
