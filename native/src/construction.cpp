#include "eonmesh/construction.hpp"
#include <numeric>
#include <set>
namespace eonmesh {
CadMesh cad_mesh(const std::vector<Id> &ids, const Points &xyz,
                 std::vector<Tet> cells, std::vector<Id> regions,
                 const std::vector<Face> &faces, const std::vector<Id> &tags,
                 double scale) {
  require(scale > 0 && std::isfinite(scale) && ids.size() == xyz.size() &&
              faces.size() == tags.size(),
          "CAD array mismatch");
  std::map<Id, Id> index;
  for (size_t j = 0; j < ids.size(); j++)
    require(ids[j] > 0 && index.emplace(ids[j], j).second,
            "invalid or duplicate CAD node");
  CadMesh out;
  for (auto &[id, row] : index) {
    out.mesh.points.push_back(xyz[row] * scale);
    row = out.mesh.points.size() - 1;
  }
  auto convert = [&](auto &nodes) {
    for (auto &v : nodes) {
      auto it = index.find(v);
      require(it != index.end(), "unknown CAD node");
      v = it->second;
    }
  };
  for (auto &cell : cells)
    convert(cell);
  out.mesh.cells = std::move(cells);
  out.mesh.regions = std::move(regions);
  for (size_t j = 0; j < faces.size(); ++j) {
    auto f = faces[j];
    convert(f);
    require(tags[j] > 0 && out.patches.emplace(sorted(f), tags[j]).second,
            "duplicate or invalid CAD exterior");
  }
  auto a = analyze(out.mesh);
  size_t n = 0;
  for (size_t j = 0; j < a.faces.size(); j++)
    if (a.neighbors[j] < 0) {
      require(out.patches.contains(sorted(a.faces[j])), "missing CAD exterior");
      ++n;
    }
  require(n == out.patches.size(), "unexpected CAD exterior");
  return out;
}

namespace {
using Segment = std::array<Id, 2>;
void valid(Face f, size_t n) {
  auto s = sorted(f);
  require(s[0] >= 0 && size_t(s[2]) < n && s[0] < s[1] && s[1] < s[2],
          "invalid surface triangle");
}
} // namespace
std::map<Id, Id> orient_surface(std::vector<Face> &faces, size_t n) {
  require(!faces.empty() && n > 0 && n <= faces.size() * 3,
          "invalid surface size");
  std::map<Segment, std::vector<std::pair<Id, bool>>> edges;
  std::set<Face> unique;
  std::vector<std::vector<Id>> fans(n);
  for (size_t i = 0; i < faces.size(); i++) {
    auto f = faces[i];
    valid(f, n);
    require(unique.insert(sorted(f)).second, "duplicate surface triangle");
    for (int j = 0; j < 3; ++j) {
      Id u = f[j], v = f[(j + 1) % 3];
      fans[u].push_back(i);
      auto &list = edges[sorted(Segment{u, v})];
      require(list.size() < 2, "non-manifold surface edge");
      list.emplace_back(i, u < v);
    }
  }
  // Propagate parity on the face dual and verify a single fan per vertex.
  std::vector<int> parity(faces.size(), -1);
  parity[0] = 0;
  std::vector<Id> stack{0};
  auto traverse = [&](Id node) {
    std::set<Id> seen;
    while (!stack.empty()) {
      auto i = stack.back();
      stack.pop_back();
      if (!seen.insert(i).second)
        continue;
      auto f = faces[i];
      for (int j = 0; j < 3; j++) {
        auto u = f[j], v = f[(j + 1) % 3];
        if (node >= 0 && u != node && v != node)
          continue;
        for (auto [k, dir] : edges.at(sorted(Segment{u, v})))
          if (k != i) {
            auto next = parity[i] ^ (dir == (u < v));
            require(parity[k] < 0 || parity[k] == next,
                    "non-orientable surface");
            parity[k] = next;
            stack.push_back(k);
          }
      }
    }
    return seen.size();
  };
  require(traverse(-1) == faces.size(), "disconnected surface");
  for (size_t i = 0; i < n; i++) {
    require(!fans[i].empty(), "orphan surface node");
    stack.push_back(fans[i][0]);
    require(traverse(i) == fans[i].size(), "non-manifold surface vertex");
  }
  std::map<Id, Id> rim;
  for (auto &[edge, side] : edges)
    if (side.size() == 1) {
      auto [i, forward] = side[0];
      int end = forward ^ parity[i];
      require(rim.emplace(edge[end], edge[1 - end]).second, "pinched rim");
    }
  for (size_t i = 0; i < faces.size(); ++i)
    if (parity[i])
      std::swap(faces[i][0], faces[i][2]);
  return rim;
}

std::vector<Face> triangulate(const std::vector<Id> &loop,
                              const std::vector<UV> &p) {
  const auto n = p.size();
  constexpr double eps = 64 * std::numeric_limits<double>::epsilon();
  require(n >= 3 && loop.size() == n &&
              std::set<Id>(loop.begin(), loop.end()).size() == n,
          "invalid opening");
  for (size_t i = 0; i < n; ++i)
    require(loop[i] >= 0 && std::isfinite(p[i][0]) && std::isfinite(p[i][1]),
            "invalid rim");
  auto side = [&](Id i, Id j, Id k) {
    auto a = p[i], b = p[j], c = p[k];
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
  };
  auto separates = [&](Id a, Id b, Id c, Id d) {
    double x = side(a, b, c), y = side(a, b, d);
    return std::min(x, y) > eps || std::max(x, y) < -eps;
  };
  for (size_t a = 0; a < n; ++a)
    for (size_t c = a + 2; c < n - (a == 0); ++c) {
      size_t b = a + 1, d = (c + 1) % n;
      bool overlap = true;
      for (int h = 0; h < 2; h++)
        overlap &=
            std::max(std::min(p[a][h], p[b][h]), std::min(p[c][h], p[d][h])) <=
            std::min(std::max(p[a][h], p[b][h]), std::max(p[c][h], p[d][h])) +
                eps;
      require(!overlap || separates(a, b, c, d) || separates(c, d, a, b),
              "self-intersecting opening");
    }
  std::vector<Id> live(n);
  std::iota(live.begin(), live.end(), 0);
  std::vector<Face> result;
  while (live.size() >= 3) {
    size_t m = live.size();
    for (size_t h = 0; h < m; h++) {
      auto a = live[(h + m - 1) % m], b = live[h], c = live[(h + 1) % m];
      if (side(a, b, c) <= eps)
        continue;
      if (std::any_of(live.begin(), live.end(), [&](Id d) {
            return d != a && d != b && d != c && side(a, b, d) >= -eps &&
                   side(b, c, d) >= -eps && side(c, a, d) >= -eps;
          }))
        continue;
      result.push_back({loop[a], loop[b], loop[c]});
      live.erase(live.begin() + h);
      break;
    }
    require(live.size() < m, "cannot triangulate opening");
  }
  return result;
}

Points wall_normals(const Points &p, const std::vector<Face> &wall,
                    const std::vector<Id> &nodes, const std::vector<Id> &rim,
                    const Points &planes, int smooth) {
  require(!wall.empty() && rim.size() == planes.size() && smooth >= 0 &&
              smooth <= 100,
          "invalid wall controls");
  Points normal(p.size());
  std::vector<std::set<Id>> neighbors(p.size());
  std::set<Id> active, constrained;
  for (auto t : wall) {
    valid(t, p.size());
    for (int j = 0; j < 3; ++j) {
      active.insert(t[j]);
      neighbors[t[j]].insert(t[(j + 1) % 3]);
      neighbors[t[j]].insert(t[(j + 2) % 3]);
    }
  }
  require(active.size() == nodes.size() &&
              std::equal(active.begin(), active.end(), nodes.begin()),
          "invalid wall nodes");
  for (int j = 0; j < 3; j++)
    for (auto t : wall) {
      auto n = cross(p[t[1]] - p[t[0]], p[t[2]] - p[t[0]]);
      require(finite(n) && norm2(n) > 0, "degenerate wall");
      normal[t[j]] = normal[t[j]] + n;
    }
  for (size_t i = 0; i < rim.size(); i++)
    require(active.contains(rim[i]) && constrained.insert(rim[i]).second &&
                std::abs(norm2(planes[i]) - 1.) < 1e-10,
            "invalid port constraints");
  for (int k = 0; k <= smooth; k++) {
    if (k) {
      auto old = normal;
      for (Id v : nodes) {
        Vec sum{};
        for (auto u : neighbors[v])
          sum = sum + old[u];
        normal[v] = old[v] + sum * (1. / neighbors[v].size());
      }
    }
    for (size_t i = 0; i < rim.size(); i++) {
      auto &x = normal[rim[i]];
      x = x - planes[i] * dot(x, planes[i]);
    }
    for (Id v : nodes) {
      double length = std::sqrt(norm2(normal[v]));
      require(length > 0 && std::isfinite(length), "undefined wall normal");
      normal[v] = normal[v] * (1. / length);
    }
  }
  Points out;
  for (Id v : nodes)
    out.push_back(normal[v]);
  return out;
}

LayerStep split_layer(const std::vector<Face> &wall,
                      const std::vector<Id> &lower,
                      const std::vector<Id> &upper) {
  require(!wall.empty() && lower.size() == upper.size(),
          "invalid layer mapping");
  LayerStep out;
  out.wedges.reserve(wall.size());
  out.cells.reserve(wall.size() * 3);
  std::set<Id> used, ids;
  for (auto f : wall) {
    valid(f, lower.size());
    for (auto v : f)
      if (used.insert(v).second)
        require(lower[v] >= 0 && upper[v] >= 0 && ids.insert(lower[v]).second &&
                    ids.insert(upper[v]).second,
                "invalid column IDs");
    auto [i, j, k] = sorted(f);
    auto a = lower[i], b = lower[j], c = lower[k], u = upper[i], v = upper[j],
         w = upper[k];
    Wedge prism{a, b, c, u, v, w};
    std::array<Tet, 3> tets{{{a, b, c, w}, {a, v, b, w}, {a, u, v, w}}};
    if (odd(f)) {
      std::swap(prism[0], prism[1]);
      std::swap(prism[3], prism[4]);
      for (auto &t : tets)
        std::swap(t[0], t[1]);
    }
    out.wedges.push_back(prism);
    out.cells.insert(out.cells.end(), tets.begin(), tets.end());
  }
  return out;
}
} // namespace eonmesh
