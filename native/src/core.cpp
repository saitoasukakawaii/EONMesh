#include "eonmesh/core.hpp"
#include "eonmesh/parallel.hpp"
#include <numeric>
#include <type_traits>
namespace eonmesh {
Metrics measure(Vec a, Vec b, Vec c, Vec d) {
  Vec u = b - a, v = c - a, w = d - a;
  double det = dot(u, cross(v, w));
  double sum = norm2(u) + norm2(v) + norm2(w) + norm2(c - b) + norm2(d - c) +
               norm2(b - d);
  constexpr double eps = std::numeric_limits<double>::epsilon();
  require(std::isfinite(det) && std::isfinite(sum),
          "non-finite tetrahedron metrics");
  require(det >= 0, "inverted tetrahedron");
  require(det > 32 * eps * std::pow(sum / 6, 1.5) && det / 6 > 0,
          "degenerate tetrahedron");
  double root = std::cbrt(det / 2), ratio = 12 * root * root / sum;
  require(std::isfinite(ratio) && ratio > 0, "invalid mean ratio");
  return {det / 6, ratio >= 1 - 8 * eps ? 1 : ratio};
}

namespace {
template <typename Key>
Audit audit(const Mesh &m, bool topology, double floor) {
  const auto n = m.points.size(), k = m.cells.size();
  require(n && k && k == m.regions.size() && floor >= 0 && floor <= 1,
          "invalid mesh size or quality threshold");
  require(k <= static_cast<size_t>(std::numeric_limits<Id>::max() / 4), "mesh too large");
  {
    auto p = m.points;
    for (auto x : p)
      require(finite(x), "non-finite point");
    std::sort(p.begin(), p.end());
    require(std::adjacent_find(p.begin(), p.end()) == p.end(),
            "duplicate point coordinates");
  }
  Audit a;
  a.volumes.resize(k);
  a.ratios.resize(k);
  std::vector<Id> counts(n + 1);
  struct Side {
    Key key;
    Id id;
  };
  std::vector<Side> sides;
  sides.resize(k * 4);
  for (size_t i = 0; i < k; ++i) {
    auto t = m.cells[i];
    require(m.regions[i] > 0, "invalid region");
    for (auto v : t) {
      require(v >= 0 && size_t(v) < n, "vertex out of range");
      counts[v + 1]++;
    }
  }
  detail::indexed(k, [&](size_t i) {
    auto t = m.cells[i];
    auto q =
        measure(m.points[t[0]], m.points[t[1]], m.points[t[2]], m.points[t[3]]);
    require(q.ratio >= floor, "below min_mean_ratio");
    a.volumes[i] = q.volume;
    a.ratios[i] = q.ratio;
    for (int j = 0; j < 4; ++j) {
      auto f = sorted(outward(t, j));
      Id id = 4 * i + j;
      if constexpr (std::is_same_v<Key, Face>)
        sides[id] = {f, id};
      else
        sides[id] = {(Key(f[0]) << 42) | (Key(f[1]) << 21) | Key(f[2]), id};
    }
  });
  require(std::find(counts.begin() + 1, counts.end(), 0) == counts.end(),
          "orphan point");
  if (topology) {
    a.offsets.resize(n + 1);
    std::partial_sum(counts.begin(), counts.end(), a.offsets.begin());
    auto next = a.offsets;
    a.incident.resize(4 * k);
    for (size_t i = 0; i < k; ++i)
      for (auto v : m.cells[i])
        a.incident[next[v]++] = i;
    a.adjacent.assign(k, Tet{-1, -1, -1, -1});
  }
  std::sort(sides.begin(), sides.end(),
            [](auto &x, auto &y) { return x.key < y.key; });
  auto face = [&](Id id) { return outward(m.cells[id / 4], id % 4); };
  auto emit = [&](Id id, Id neighbor) {
    a.faces.push_back(face(id));
    a.owners.push_back(id / 4);
    a.neighbors.push_back(neighbor);
  };
  std::vector<std::pair<Id, Id>> interfaces;
  for (size_t i = 0; i < sides.size();) {
    auto s = sides[i++];
    Id x = s.id;
    if (i == sides.size() || sides[i].key != s.key) {
      emit(x, -1);
      continue;
    }
    Id y = sides[i++].id;
    require(i == sides.size() || sides[i].key != s.key, "non-manifold face");
    // Also rejects duplicate positive cells, even with permuted vertices.
    require(odd(face(x)) != odd(face(y)),
            "duplicate cell or inconsistent orientation");
    if (topology) {
      a.adjacent[x / 4][x % 4] = y / 4;
      a.adjacent[y / 4][y % 4] = x / 4;
    }
    if (m.regions[x / 4] == m.regions[y / 4])
      continue;
    if (m.regions[x / 4] > m.regions[y / 4])
      std::swap(x, y);
    interfaces.emplace_back(x, y / 4);
  }
  for (auto [x, y] : interfaces)
    emit(x, y);
  return a;
}
} // namespace
Audit analyze(const Mesh &m, bool topology, double floor) {
  // All three IDs fit without collisions. Preserve the lexicographic fallback.
  if (m.points.size() <= (1u << 21))
    return audit<std::uint64_t>(m, topology, floor);
  return audit<Face>(m, topology, floor);
}
} // namespace eonmesh
