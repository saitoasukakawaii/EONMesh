#include "eonmesh/geometry.hpp"
#include <gmpxx.h>
namespace eonmesh {
namespace {
using Q = mpq_class;
using Point = std::array<Q, 3>;
Point exact(Vec a) {
  require(finite(a), "non-finite predicate input");
  return {Q(a[0]), Q(a[1]), Q(a[2])};
}
Point sub(const Point &a, const Point &b) {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}
Q dotQ(const Point &a, const Point &b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
Point crossQ(const Point &a, const Point &b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
          a[0] * b[1] - a[1] * b[0]};
}
Q det(const Point &a, const Point &b, const Point &c) {
  return dotQ(a, crossQ(b, c));
}
} // namespace
int orient3d(Vec a, Vec b, Vec c, Vec d) {
  auto p = exact(a);
  return sgn(det(sub(exact(b), p), sub(exact(c), p), sub(exact(d), p)));
}
int insphere(Vec a, Vec b, Vec c, Vec d, Vec query) {
  int orientation = orient3d(a, b, c, d);
  require(orientation != 0, "undefined circumsphere");
  auto p = exact(query);
  auto w = sub(exact(a), p), x = sub(exact(b), p), y = sub(exact(c), p),
       z = sub(exact(d), p);
  Q value = dotQ(w, w) * det(x, y, z) - dotQ(x, x) * det(w, y, z) +
            dotQ(y, y) * det(w, x, z) - dotQ(z, z) * det(w, x, y);
  return orientation * sgn(value);
}
bool intersects(Triangle a, Triangle b) {
  std::array<Point, 3> p, q, u, v;
  for (int i = 0; i < 3; i++) {
    p[i] = exact(a[i]);
    q[i] = exact(b[i]);
  }
  for (int i = 0; i < 3; i++) {
    u[i] = sub(p[(i + 1) % 3], p[i]);
    v[i] = sub(q[(i + 1) % 3], q[i]);
  }
  auto n = crossQ(u[0], u[1]), m = crossQ(v[0], v[1]);
  require(dotQ(n, n) > 0 && dotQ(m, m) > 0, "degenerate triangle");
  auto separated = [&](const Point &axis) {
    std::array<Q, 3> x, y;
    for (int i = 0; i < 3; ++i) {
      x[i] = dotQ(axis, p[i]);
      y[i] = dotQ(axis, q[i]);
    }
    auto [l, h] = std::minmax_element(x.begin(), x.end());
    auto [s, t] = std::minmax_element(y.begin(), y.end());
    return *h < *s || *t < *l;
  };
  if (separated(n) || separated(m))
    return false;
  // Include in-plane edge normals to cover coplanar triangles.
  for (auto &e : u) {
    if (separated(crossQ(n, e)))
      return false;
    for (auto &f : v)
      if (separated(crossQ(e, f)))
        return false;
  }
  for (auto &f : v)
    if (separated(crossQ(m, f)))
      return false;
  return true;
}
} // namespace eonmesh
