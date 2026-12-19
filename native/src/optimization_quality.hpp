#pragma once
#include "tet_quality.hpp"

namespace eonmesh::detail {
struct Score {
  double volume6, quality, metric;
};

// Compute the metric MR in physical coordinates. Degenerate candidates
// are discarded, while the input mesh has already passed analyze().
inline Tensor average(const std::vector<Tensor> &field, Tet t) {
  Tensor M{};
  for (auto v : t)
    for (size_t k = 0; k < 9; ++k)
      M[k] += 0.25 * field[v][k];
  return M;
}

inline Vec product(const Tensor &M, Vec x) {
  return {dot({M[0], M[1], M[2]}, x), dot({M[3], M[4], M[5]}, x),
          dot({M[6], M[7], M[8]}, x)};
}

inline Score evaluate(const std::vector<Vec> &p, Tet t, const Tensor &M) {
  Vec a = p[t[0]], b = p[t[1]], c = p[t[2]], d = p[t[3]];
  double vol = dot(b - a, cross(c - a, d - a));
  if (vol == 0 || !std::isfinite(vol))
    return {};
  double den = 0, weighted = 0;
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < i; ++j) {
      Vec e = p[t[i]] - p[t[j]];
      den += norm2(e);
      for (int row = 0; row < 3; ++row)
        weighted +=
            e[row] * dot(e, {M[3 * row], M[3 * row + 1], M[3 * row + 2]});
    }
  double determinant =
      dot({M[0], M[1], M[2]}, cross({M[3], M[4], M[5]}, {M[6], M[7], M[8]}));
  double root = std::cbrt(std::abs(vol) / 2);
  double num = 12 * root * root;
  require(determinant > 0 && den > 0 && weighted > 0 &&
              std::isfinite(determinant) && std::isfinite(den) &&
              std::isfinite(weighted) && std::isfinite(num),
          "unresolved tetrahedron metric quality");
  return {vol, num / den, num * std::cbrt(determinant) / weighted};
}

inline Score score(const Mesh &m, const std::vector<Tensor> &field, Tet t) {
  return evaluate(m.points, t, average(field, t));
}

struct Quality {
  double low = 2, sum = 0;
  int under2 = 0, under3 = 0, under4 = 0;
  void add(double q) {
    low = std::min(low, q);
    sum += q;
    under2 += q < .2;
    under3 += q < .3;
    under4 += q < .4;
  }
  bool preserves(const Quality &old) const {
    return low >= old.low - 1e-12 && sum >= old.sum - 1e-12 &&
           under2 <= old.under2 && under3 <= old.under3 && under4 <= old.under4;
  }
};

struct Summary {
  double volume6 = 0, angle = 90;
  int below10 = 0;
  Quality euclidean, metric;
  void add(const Score &s) {
    volume6 += std::abs(s.volume6);
    euclidean.add(s.quality);
    metric.add(s.metric);
  }
  void angles(const Mesh &m, Tet t) {
    double v = detail::margin(m.points, t);
    angle = std::min(angle, v);
    below10 += v < 10;
  }
};

} // namespace eonmesh::detail
