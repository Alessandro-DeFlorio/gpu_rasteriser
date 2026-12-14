// Meshes of the launcher benchmark: Kuhn grids built in memory, with optional jitter.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

#include "tetvox/types.hpp"

namespace bench {

template <tetvox::Real T, std::size_t D>
struct Mesh {
  std::vector<T> positions;        // (num_vertices, D)
  std::vector<int32_t> simplices;  // (num_simplices, D + 1)

  int64_t num_vertices() const { return static_cast<int64_t>(positions.size() / D); }
  int64_t num_simplices() const { return static_cast<int64_t>(simplices.size() / (D + 1)); }
  tetvox::MeshView<T, D> view() const {
    return {positions.data(), simplices.data(), num_vertices(), num_simplices()};
  }
};

// Seed of the jitter. Any value does; fixed so that every run times the same mesh.
inline constexpr uint64_t jitter_seed = 20261214;

// A uniform double in [0, 1) from the top 53 bits of one draw. std::mt19937_64 is specified bit for
// bit, the standard distributions are not.
inline double uniform01(std::mt19937_64& rng) {
  return static_cast<double>(rng() >> 11) * 0x1.0p-53;
}

// The C-order index of lattice point i of a (points)^D lattice.
template <std::size_t D>
int64_t lattice_index(const std::array<int64_t, D>& i, int64_t points) {
  int64_t index = 0;
  for (std::size_t d = 0; d < D; ++d) {
    index = index * points + i[d];
  }
  return index;
}

// Lattice point `index` of a (points)^D lattice, C order.
template <std::size_t D>
std::array<int64_t, D> lattice_point(int64_t index, int64_t points) {
  std::array<int64_t, D> i{};
  for (std::size_t d = D; d-- > 0;) {
    i[d] = index % points;
    index /= points;
  }
  return i;
}

template <std::size_t D>
int64_t power(int64_t base) {
  int64_t result = 1;
  for (std::size_t d = 0; d < D; ++d) {
    result *= base;
  }
  return result;
}

// A block of cells^D cubes of `cell` voxels covering [0, cells·cell]^D, every cube cut into its D!
// Kuhn simplices the same way: for each order of the axes, the path from the cube's low corner to
// its high corner adding one axis at a time (as examples/cpp/main.cpp does for one cube). The mesh
// is conforming and positively oriented. Every vertex strictly inside the block is then moved by a
// uniform offset in [−jitter, jitter) voxels per axis; jitter = 0 leaves the vertices on the
// lattice.
template <tetvox::Real T, std::size_t D>
Mesh<T, D> kuhn_grid(int64_t cells, double cell, double jitter) {
  const int64_t points = cells + 1;
  Mesh<T, D> mesh;
  std::mt19937_64 rng(jitter_seed);
  const int64_t num_vertices = power<D>(points);
  mesh.positions.reserve(static_cast<std::size_t>(num_vertices) * D);
  for (int64_t v = 0; v < num_vertices; ++v) {
    const std::array<int64_t, D> i = lattice_point<D>(v, points);
    const bool interior =
        std::all_of(i.begin(), i.end(), [&](int64_t c) { return c > 0 && c < cells; });
    for (std::size_t d = 0; d < D; ++d) {
      const double offset = interior && jitter > 0 ? (2 * uniform01(rng) - 1) * jitter : 0.0;
      mesh.positions.push_back(static_cast<T>(static_cast<double>(i[d]) * cell + offset));
    }
  }

  const int64_t num_cubes = power<D>(cells);
  for (int64_t c = 0; c < num_cubes; ++c) {
    const std::array<int64_t, D> corner = lattice_point<D>(c, cells);
    std::array<int, D> order{};
    for (std::size_t d = 0; d < D; ++d) {
      order[d] = static_cast<int>(d);
    }
    do {
      std::array<int32_t, D + 1> s{};
      std::array<int64_t, D> i = corner;
      s[0] = static_cast<int32_t>(lattice_index<D>(i, points));
      for (std::size_t v = 1; v <= D; ++v) {
        ++i[order[v - 1]];
        s[v] = static_cast<int32_t>(lattice_index<D>(i, points));
      }
      // The edges from vertex 0 are e_order[0], e_order[0] + e_order[1], …, so the determinant has
      // the sign of the permutation `order`.
      int inversions = 0;
      for (std::size_t a = 0; a < D; ++a) {
        for (std::size_t b = a + 1; b < D; ++b) {
          inversions += order[a] > order[b] ? 1 : 0;
        }
      }
      if (inversions % 2 == 1) {
        std::swap(s[0], s[1]);
      }
      mesh.simplices.insert(mesh.simplices.end(), s.begin(), s.end());
    } while (std::next_permutation(order.begin(), order.end()));
  }
  return mesh;
}

}  // namespace bench
