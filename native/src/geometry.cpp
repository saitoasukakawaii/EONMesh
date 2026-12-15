#include "eonmesh/geometry.hpp"
#include "eonmesh/parallel.hpp"
#include <numeric>
namespace eonmesh {
namespace {
void extend(Vec &lo, Vec &hi, Vec x) {
  for (int j = 0; j < 3; ++j) {
    lo[j] = std::min(lo[j], x[j]);
    hi[j] = std::max(hi[j], x[j]);
  }
}
Vec closest(const Triangle &t, Vec x) {
  Vec n = cross(t[1] - t[0], t[2] - t[0]);
  bool inside = true;
  Vec best{};
  double d = std::numeric_limits<double>::infinity();
  for (int i = 0; i < 3; ++i) {
    auto a = t[i], u = t[(i + 1) % 3] - a, w = x - a;
    inside = inside && dot(cross(u, w), n) >= 0;
    auto y = a + u * std::clamp(dot(w, u) / norm2(u), 0., 1.);
    auto score = norm2(y - x);
    if (score < d) {
      best = y;
      d = score;
    }
  }
  if (inside)
    return x - n * (dot(x - t[0], n) / norm2(n));
  require(std::isfinite(d), "projection outside floating-point range");
  return best;
}
} // namespace
double Surface::Box::distance2(Vec x) const {
  Vec d;
  for (int j = 0; j < 3; ++j)
    d[j] = std::max({lo[j] - x[j], x[j] - hi[j], 0.});
  return norm2(d);
}
bool Surface::Box::overlaps(Box b) const {
  for (int j = 0; j < 3; ++j)
    if (hi[j] < b.lo[j] || b.hi[j] < lo[j])
      return false;
  return true;
}
Surface::Surface(const std::vector<Vec> &p, std::vector<Face> f)
    : faces(std::move(f)) {
  require(!faces.empty() && faces.size() <= 1000000, "invalid reference size");
  for (auto x : p)
    require(finite(x), "non-finite reference");
  for (auto row : faces) {
    for (auto v : row)
      require(v >= 0 && size_t(v) < p.size(), "invalid face node");
    Triangle t{p[row[0]], p[row[1]], p[row[2]]};
    auto a = t[1] - t[0], b = t[2] - t[1], c = t[0] - t[2];
    double area = std::sqrt(norm2(cross(a, b)));
    require(std::isfinite(area) &&
                area > 64 * std::numeric_limits<double>::epsilon() *
                           std::max({norm2(a), norm2(b), norm2(c)}),
            "degenerate reference triangle");
    xyz.push_back(t);
  }
  order.resize(faces.size());
  std::iota(order.begin(), order.end(), Id(0));
  build(0, order.size());
}
Id Surface::build(Id begin, Id end) {
  Id id = nodes.size();
  auto x = xyz[order[begin]][0];
  Box box{x, x};
  for (Id i = begin; i < end; ++i)
    for (auto y : xyz[order[i]])
      extend(box.lo, box.hi, y);
  nodes.push_back({box, begin, end});
  if (end - begin > 8) {
    auto span = box.hi - box.lo;
    auto j = std::max_element(span.begin(), span.end()) - span.begin();
    auto center = [&](Id i) {
      auto &t = xyz[i];
      return t[0][j] + t[1][j] + t[2][j];
    };
    Id mid = (begin + end) / 2;
    std::nth_element(order.begin() + begin, order.begin() + mid,
                     order.begin() + end,
                     [&](Id a, Id b) { return center(a) < center(b); });
    auto left = build(begin, mid), right = build(mid, end);
    nodes[id].left = left;
    nodes[id].right = right;
  }
  return id;
}
void Surface::search(Id id, Vec x, double &best, Id &winner,
                     Vec &result) const {
  auto &node = nodes[id];
  if (node.box.distance2(x) > best)
    return;
  if (node.left >= 0) {
    Id a = node.left, b = node.right;
    if (nodes[a].box.distance2(x) > nodes[b].box.distance2(x))
      std::swap(a, b);
    search(a, x, best, winner, result);
    search(b, x, best, winner, result);
    return;
  }
  for (Id k = node.begin; k < node.end; ++k) {
    Id i = order[k];
    auto y = closest(xyz[i], x);
    double d = norm2(y - x);
    if (d < best || (d == best && i < winner)) {
      result = y;
      best = d;
      winner = i;
    }
  }
}
Vec Surface::nearest(Vec x) const {
  require(finite(x), "non-finite query");
  double best = std::numeric_limits<double>::infinity();
  Id winner = xyz.size();
  Vec y{};
  search(0, x, best, winner, y);
  require(std::isfinite(best), "unresolved nearest triangle");
  return y;
}
std::vector<Vec> Surface::project(const std::vector<Vec> &points) const {
  std::vector<Vec> out(points.size());
  detail::indexed(points.size(),
                  [&](size_t i) { out[i] = nearest(points[i]); });
  return out;
}
void Surface::collide(Id id, Id i, const Box &b,
                      std::vector<std::array<Id, 2>> &out, size_t limit) const {
  auto &n = nodes[id];
  if (!n.box.overlaps(b))
    return;
  if (n.left >= 0) {
    collide(n.left, i, b, out, limit);
    collide(n.right, i, b, out, limit);
    return;
  }
  for (Id k = n.begin; k < n.end; ++k) {
    Id j = order[k];
    if (j <= i)
      continue;
    bool shared = false;
    for (auto v : faces[i])
      for (auto w : faces[j])
        shared |= v == w;
    if (shared)
      continue;
    auto x = xyz[j][0];
    Box other{x, x};
    for (auto y : xyz[j])
      extend(other.lo, other.hi, y);
    if (other.overlaps(b) && intersects(xyz[i], xyz[j])) {
      require(out.size() < limit, "collision pair budget exceeded");
      out.push_back({i, j});
    }
  }
}
std::vector<std::array<Id, 2>> Surface::collisions(size_t limit) const {
  std::vector<std::array<Id, 2>> out;
  for (size_t i = 0; i < xyz.size(); ++i) {
    auto x = xyz[i][0];
    Box b{x, x};
    for (auto y : xyz[i])
      extend(b.lo, b.hi, y);
    collide(0, i, b, out, limit);
  }
  std::sort(out.begin(), out.end());
  return out;
}
} // namespace eonmesh
