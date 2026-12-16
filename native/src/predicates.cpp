#include "eonmesh/geometry.hpp"
#include "eonmesh/transfer.hpp"
#include <gmpxx.h>
#include <set>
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

// Exact convex polyhedron clipping. All signs, edge cuts and tetrahedral
// volumes stay rational until the final conversion to physical volume.
double intersection_volume(Simplex left, Simplex right) {
  using Polygon = std::vector<Point>;
  std::array<Point, 4> a, b;
  for (int i = 0; i < 4; i++) {
    a[i] = exact(left[i]);
    b[i] = exact(right[i]);
  }
  auto orient = [](const auto &p) {
    return det(sub(p[1], p[0]), sub(p[2], p[0]), sub(p[3], p[0]));
  };
  require(orient(a) != 0 && orient(b) != 0, "degenerate overlap cell");
  std::vector<Polygon> faces;
  for (int i = 0; i < 4; i++)
    faces.push_back({a[(i + 1) % 4], a[(i + 2) % 4], a[(i + 3) % 4]});
  for (int i = 0; i < 4; i++) {
    auto origin = b[(i + 1) % 4];
    auto normal =
        crossQ(sub(b[(i + 2) % 4], origin), sub(b[(i + 3) % 4], origin));
    if (dotQ(normal, sub(b[i], origin)) < 0)
      for (auto &v : normal)
        v = -v;
    auto distance = [&](const Point &x) {
      return dotQ(normal, sub(x, origin));
    };
    bool inside = false, outside = false;
    for (auto &f : faces)
      for (auto &x : f) {
        Q d = distance(x);
        inside |= d > 0;
        outside |= d < 0;
      }
    if (!inside)
      return 0;
    if (!outside)
      continue;
    std::set<Point> cut;
    std::vector<Polygon> next;
    for (auto &f : faces) {
      Polygon q;
      for (size_t k = 0; k < f.size(); k++) {
        auto &x = f[k];
        auto &y = f[(k + 1) % f.size()];
        Q u = distance(x), v = distance(y);
        if (u >= 0)
          q.push_back(x);
        if (u == 0)
          cut.insert(x);
        if (sgn(u) * sgn(v) < 0) {
          Point z;
          for (int j = 0; j < 3; j++)
            z[j] = (u * y[j] - v * x[j]) / (u - v);
          q.push_back(z);
          cut.insert(z);
        }
      }
      if (q.size() >= 3)
        next.push_back(std::move(q));
    }
    // Project the new cut face to a plane with a nonzero normal component.
    int k = normal[0] != 0 ? 0 : (normal[1] != 0 ? 1 : 2);
    int u = (k + 1) % 3, v = (k + 2) % 3;
    Polygon order(cut.begin(), cut.end());
    require(order.size() >= 3, "incomplete cut face");
    std::sort(order.begin(), order.end(), [&](const Point &x, const Point &y) {
      return x[u] != y[u] ? x[u] < y[u] : x[v] < y[v];
    });
    Polygon hull;
    for (int pass = 0; pass < 2; pass++) {
      size_t base = hull.size();
      for (auto &x : order) {
        while (hull.size() >= base + 2) {
          auto &l = hull[hull.size() - 2];
          auto &r = hull.back();
          if (crossQ(sub(r, l), sub(x, l))[k] > 0)
            break;
          hull.pop_back();
        }
        hull.push_back(x);
      }
      hull.pop_back();
      std::reverse(order.begin(), order.end());
    }
    require(hull.size() >= 3, "invalid cut hull");
    next.push_back(std::move(hull));
    faces = std::move(next);
  }
  const auto &anchor = faces.front().front();
  Q volume = 0;
  for (auto &f : faces)
    for (size_t i = 2; i < f.size(); i++) {
      Q d = det(sub(f[0], anchor), sub(f[i - 1], anchor), sub(f[i], anchor));
      volume += abs(d);
    }
  volume /= 6;
  double value = volume.get_d();
  require(std::isfinite(value) && (value > 0 || volume == 0),
          "overlap volume outside binary64 range");
  return value;
}
} // namespace eonmesh
