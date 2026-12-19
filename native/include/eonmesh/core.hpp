#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace eonmesh {
using Id = std::int64_t;
using Vec = std::array<double, 3>;
using Tensor = std::array<double, 9>;
using Face = std::array<Id, 3>;
using Tet = std::array<Id, 4>;
using Triangle = std::array<Vec, 3>;
inline void require(bool ok, const char *message) {
  if (!ok)
    throw std::invalid_argument(message);
}
inline bool finite(Vec x) {
  return std::all_of(x.begin(), x.end(),
                     [](double a) { return std::isfinite(a); });
}
inline Vec operator-(Vec a, Vec b) {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}
inline Vec operator+(Vec a, Vec b) {
  return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}
inline Vec operator*(Vec a, double s) { return {a[0] * s, a[1] * s, a[2] * s}; }
inline Vec cross(Vec a, Vec b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
          a[0] * b[1] - a[1] * b[0]};
}
inline double dot(Vec a, Vec b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
inline double norm2(Vec a) { return dot(a, a); }
template <class T> T sorted(T a) {
  std::sort(a.begin(), a.end());
  return a;
}
inline Face outward(Tet t, int i) {
  constexpr int side[4][3] = {{1, 2, 3}, {0, 3, 2}, {0, 1, 3}, {0, 2, 1}};
  return {t[side[i][0]], t[side[i][1]], t[side[i][2]]};
}
inline bool odd(Face f) {
  return (f[0] > f[1]) ^ (f[0] > f[2]) ^ (f[1] > f[2]);
}

struct Mesh {
  std::vector<Vec> points;
  std::vector<Tet> cells;
  std::vector<Id> regions;
};
struct Metrics {
  double volume, ratio;
};
struct Audit {
  std::vector<double> volumes, ratios;
  std::vector<Face> faces;
  std::vector<Id> owners, neighbors;
  // Optional point -> cell CSR and cell neighbors opposite each vertex.
  std::vector<Id> offsets, incident;
  std::vector<Tet> adjacent;
};
Metrics measure(Vec a, Vec b, Vec c, Vec d);
Audit analyze(const Mesh &, bool topology = false, double floor = 0);
} // namespace eonmesh
