#include "eonmesh/mixed.hpp"
#include <map>
#include <numeric>
#include <set>
namespace eonmesh {
namespace {
using Edge = std::array<Id, 2>;
constexpr Edge edges[] = {{0, 1}, {1, 2}, {2, 0}, {0, 3}, {1, 3}, {2, 3}};
using Row = std::vector<Id>;
template <class Cell> void valid(const Cell &cell, size_t n) {
  auto s = sorted(cell);
  require(s.front() >= 0 && size_t(s.back()) < n &&
              std::adjacent_find(s.begin(), s.end()) == s.end(),
          "invalid cell connectivity");
}
double det(Vec a, Vec b, Vec c) { return dot(a, cross(b, c)); }
Metrics prism(const Points &p, Wedge w) {
  valid(w, p.size());
  auto lo = p[w[0]], hi = lo;
  for (auto i : w)
    for (int j = 0; j < 3; j++) {
      lo[j] = std::min(lo[j], p[i][j]);
      hi[j] = std::max(hi[j], p[i][j]);
    }
  auto span = hi - lo;
  auto e = p[w[1]] - p[w[0]], f = p[w[2]] - p[w[0]];
  auto de = (p[w[4]] - p[w[3]]) - e, df = (p[w[5]] - p[w[3]]) - f;
  double volume = 0, low = std::numeric_limits<double>::infinity();
  // Affine over each triangle. Along a column include the interior quadratic
  // minimum.
  for (int i = 0; i < 3; ++i) {
    Vec v = p[w[i + 3]] - p[w[i]];
    auto a = det(de, df, v), b = det(de, f, v) + det(e, df, v),
         c = det(e, f, v);
    low = std::min({low, c, a + b + c});
    if (a > 0 && b < 0 && -b < 2 * a) {
      auto t = -b / (2 * a);
      low = std::min(low, c + t * (b + t * a));
    }
    volume += (a / 3 + b / 2 + c) / 6;
  }
  double h = *std::max_element(span.begin(), span.end());
  require(std::isfinite(volume) && volume > 0 && std::isfinite(low) &&
              low > 32 * std::numeric_limits<double>::epsilon() * h * h * h,
          "invalid Wedge6 Jacobian");
  return {volume, low};
}
template <class Cell> auto normalized(const Points &p, Cell ids, double &h) {
  valid(ids, p.size());
  std::array<Vec, std::tuple_size_v<Cell>> x;
  h = 0;
  for (size_t i = 0; i < x.size(); i++) {
    x[i] = p[ids[i]] - p[ids[0]];
    require(finite(x[i]), "invalid local coordinates");
    for (auto z : x[i])
      h = std::max(h, std::abs(z));
  }
  require(h > 0, "zero local scale");
  for (auto &v : x)
    for (auto &z : v)
      z /= h;
  return x;
}
Metrics pyramid(const Points &p, Pyramid ids) {
  double h;
  auto x = normalized(p, ids, h);
  double low = std::numeric_limits<double>::infinity(), v = 0;
  // Reduced bilinear determinant after removing the collapsed apex factor.
  for (int i = 0; i < 4; i++) {
    double d = det(x[(i + 1) % 4] - x[i], x[(i + 3) % 4] - x[i], x[4] - x[i]);
    require(d > 1e-12, "invalid Pyramid5 reduced Jacobian");
    low = std::min(low, d);
    v += d / 12;
  }
  v *= h * h * h;
  require(v > 0 && std::isfinite(v), "invalid Pyramid5 volume");
  return {v, low};
}
Row cycle(Row f) {
  std::rotate(f.begin(), std::min_element(f.begin(), f.end()), f.end());
  return f;
}
} // namespace
LayerMesh extrude(const Points &p, const std::vector<Face> &faces,
                  const Points &d, int layers, double growth) {
  require(!p.empty() && p.size() == d.size() && !faces.empty() && layers >= 1 &&
              layers <= 1000 && growth >= .1 && growth <= 10,
          "invalid layer inputs");
  LayerMesh out;
  std::vector<double> weights(layers);
  for (int i = 0; i < layers; i++)
    weights[i] =
        std::exp((i - (growth > 1 ? layers - 1 : 0)) * std::log(growth));
  auto sum = std::accumulate(weights.begin(), weights.end(), 0.);
  double s = 0;
  out.points = p;
  std::vector<bool> used(p.size());
  for (auto f : faces) {
    valid(f, p.size());
    for (auto i : f)
      used[i] = true;
  }
  require(std::find(used.begin(), used.end(), false) == used.end(),
          "unused layer vertex");
  for (int l = 0; l < layers; l++) {
    s += weights[l];
    double t = l + 1 == layers ? 1. : s / sum;
    for (size_t i = 0; i < p.size(); ++i) {
      auto y = p[i] + d[i] * t;
      require(finite(y), "invalid layer point");
      out.points.push_back(y);
    }
    for (auto f : faces) {
      Wedge w{};
      for (int i = 0; i < 6; i++)
        w[i] = f[i % 3] + Id(p.size()) * (l + 1 - i / 3);
      out.wedges.push_back(w);
    }
  }
  mixed(out.points, {}, out.wedges, {});
  return out;
}

MixedAudit mixed(const Points &p, const std::vector<Tet> &t,
                 const std::vector<Wedge> &w, const std::vector<Pyramid> &y) {
  require(!t.empty() || !w.empty() || !y.empty(), "empty mixed mesh");
  for (auto x : p)
    require(finite(x), "invalid mixed point");
  MixedAudit a;
  std::map<Row, size_t> index;
  std::vector<Id> root(t.size() + w.size() + y.size());
  std::iota(root.begin(), root.end(), Id(0));
  auto find = [&](Id i) {
    while (root[i] != i) {
      root[i] = root[root[i]];
      i = root[i];
    }
    return i;
  };
  auto face = [&](Row f) {
    auto [it, first] = index.emplace(sorted(f), a.faces.size());
    Id owner = Id(a.volumes.size()) - 1;
    if (first) {
      a.faces.push_back({f, owner});
      return;
    }
    auto &old = a.faces[it->second];
    require(old.neighbor == -1, "nonmanifold mixed face");
    std::reverse(f.begin(), f.end());
    require(cycle(f) == cycle(old.nodes),
            "inconsistent shared face orientation or cycle");
    old.neighbor = owner;
    root[find(owner)] = find(old.owner);
  };
  for (auto c : t) {
    valid(c, p.size());
    auto m = measure(p[c[0]], p[c[1]], p[c[2]], p[c[3]]);
    a.tet = std::min(a.tet, m.ratio);
    a.volumes.push_back(m.volume);
    for (int i = 0; i < 4; ++i) {
      auto f = outward(c, i);
      face(Row(f.begin(), f.end()));
    }
  }
  for (auto c : w) {
    auto m = prism(p, c);
    a.wedge = std::min(a.wedge, m.ratio);
    a.volumes.push_back(m.volume);
    face({c[0], c[2], c[1]});
    face({c[3], c[4], c[5]});
    for (int i = 0; i < 3; i++) {
      int j = (i + 1) % 3;
      face({c[i], c[j], c[j + 3], c[i + 3]});
    }
  }
  for (auto c : y) {
    auto m = pyramid(p, c);
    a.pyramid = std::min(a.pyramid, m.ratio);
    a.volumes.push_back(m.volume);
    face({c[0], c[3], c[2], c[1]});
    for (int i = 0; i < 4; i++)
      face({c[i], c[(i + 1) % 4], c[4]});
  }
  std::map<Edge, int> exterior;
  for (auto &record : a.faces) {
    auto &f = record.nodes;
    if (f.size() == 4)
      for (int i = 0; i < 4; i++) {
        auto tri = f;
        tri.erase(tri.begin() + i);
        require(!index.contains(sorted(tri)),
                "triangle overlaps a quadrilateral");
      }
    if (record.neighbor >= 0)
      continue;
    for (size_t i = 0; i < f.size(); i++) {
      Edge e = {f[i], f[(i + 1) % f.size()]};
      int sign = e[0] < e[1] ? 1 : -1;
      auto [it, first] = exterior.emplace(sorted(e), sign);
      if (!first) {
        require(it->second == -sign, "nonmanifold exterior edge");
        it->second = 0;
      }
    }
  }
  require(!exterior.empty(), "missing exterior");
  for (auto [e, s] : exterior)
    require(s == 0, "open mixed exterior");
  for (size_t i = 1; i < root.size(); i++)
    require(find(i) == find(0), "mixed mesh is not face-connected");
  return a;
}
QuadraticMesh elevate(const Mesh &m) {
  analyze(m);
  QuadraticMesh q{m.points, {}};
  std::map<Edge, Id> ids;
  for (auto t : m.cells) {
    Quadratic c{};
    std::copy(t.begin(), t.end(), c.begin());
    int j = 4;
    for (auto [u, v] : edges) {
      auto [it, fresh] = ids.emplace(sorted(Edge{t[u], t[v]}), q.points.size());
      if (fresh) {
        Vec x;
        for (int k = 0; k < 3; k++)
          x[k] = std::midpoint(m.points[t[u]][k], m.points[t[v]][k]);
        q.points.push_back(x);
      }
      c[j++] = it->second;
    }
    q.cells.push_back(c);
  }
  for (auto b : tet10(q.points, q.cells, 1e-10))
    require(b.status == 1, "unresolved elevated geometry");
  return q;
}
std::vector<Bounds> tet10(const Points &p, const std::vector<Quadratic> &cells,
                          double floor) {
  require(!cells.empty() && floor > 0 && floor < 1, "invalid Tet10 audit");
  for (auto v : p)
    require(finite(v), "invalid Tet10 point");
  std::vector<Bounds> out;
  for (auto c : cells) {
    double h;
    auto x = normalized(p, c, h);
    require(det(x[1], x[2], x[3]) > 0, "nonpositive Tet10 corner orientation");
    // J is affine. Form the cubic Bernstein coefficients directly by
    // symmetrizing the determinant columns at barycentric vertices.
    std::array<std::array<Vec, 3>, 4> J{};
    for (int i = 0; i < 4; i++) {
      std::array<Vec, 4> grad{};
      for (int j = 0; j < 4; j++)
        grad[j] = x[j] * (i == j ? 3. : -1.);
      int k = 4;
      for (auto [a, b] : edges) {
        if (i == a)
          grad[b] = grad[b] + x[k] * 4;
        if (i == b)
          grad[a] = grad[a] + x[k] * 4;
        ++k;
      }
      for (int j = 0; j < 3; j++)
        J[i][j] = grad[j + 1] - grad[0];
    }
    double low = 1e300, high = -1e300, sample = 1e300;
    for (int i = 0; i < 4; ++i)
      for (int j = i; j < 4; ++j)
        for (int k = j; k < 4; ++k) {
          std::array<int, 3> indices{i, j, k};
          double sum = 0;
          int count = 0;
          do {
            sum += det(J[indices[0]][0], J[indices[1]][1], J[indices[2]][2]);
            ++count;
          } while (std::next_permutation(indices.begin(), indices.end()));
          double coefficient = sum / count;
          low = std::min(low, coefficient);
          high = std::max(high, coefficient);
          auto column = [&](int r) {
            return (J[i][r] + J[j][r] + J[k][r]) * (1. / 3);
          };
          sample = std::min(sample, det(column(0), column(1), column(2)));
        }
    out.push_back(
        {low, high, sample, sample <= 0 ? -1 : (low > floor ? 1 : 0)});
  }
  return out;
}
} // namespace eonmesh
