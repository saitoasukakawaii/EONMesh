#pragma once
#include "eonmesh/core.hpp"
#include <numbers>
namespace eonmesh::detail {
inline void check_tensor(const Tensor &t) {
  for (auto v : t)
    require(std::isfinite(v), "nonfinite tensor");
  require(t[1] == t[3] && t[2] == t[6] && t[5] == t[7], "asymmetric metric");
}
inline void check_field(const std::vector<Vec> &p,
                        const std::vector<Tensor> &m) {
  require(p.size() == m.size() && !p.empty(), "expected a metric per point");
  for (auto x : p)
    require(finite(x), "nonfinite point");
  for (auto t : m) {
    check_tensor(t);
    double scale = std::max({t[0], t[4], t[8]});
    require(scale > 0, "invalid tensor scale");
    for (auto &a : t)
      a /= scale;
    require(t[0] > 0 && t[0] * t[4] > t[1] * t[1] &&
                dot({t[0], t[1], t[2]},
                    cross({t[3], t[4], t[5]}, {t[6], t[7], t[8]})) > 0,
            "non-SPD metric");
  }
}

// atan2(sin(theta), abs(cos(theta))) measures distance to either
// singular dihedral limit without subtracting nearly equal angles.
inline double margin(const std::vector<Vec> &p, Tet t) {
  std::array<Vec, 4> normals{};
  double best = 90;
  for (int i = 0; i < 4; ++i) {
    auto f = outward(t, i);
    auto n = cross(p[f[1]] - p[f[0]], p[f[2]] - p[f[0]]);
    auto length = std::hypot(n[0], n[1], n[2]);
    require(length > 0 && std::isfinite(length), "invalid face normal");
    for (auto &x : n)
      x /= length;
    normals[i] = n;
    for (int j = 0; j < i; ++j) {
      auto s = cross(n, normals[j]);
      double theta = std::atan2(std::hypot(s[0], s[1], s[2]),
                                std::abs(dot(n, normals[j])));
      require(theta > 0, "unresolved dihedral");
      best = std::min(best, theta * 180 / std::numbers::pi);
    }
  }
  return best;
}

} // namespace eonmesh::detail
