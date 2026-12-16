#include "eonmesh/editor.hpp"
#include "eonmesh/geometry.hpp"
#include <iterator>
#include <numeric>

namespace eonmesh {
namespace {
using Ids = std::vector<Id>;
using Cells = std::vector<Tet>;
using Graph = std::map<Id, std::set<Id>>;
using Edge = std::array<Id, 2>;

template <class Row> bool has(const Row &row, Id v) {
  return std::find(row.begin(), row.end(), v) != row.end();
}
bool connected(const Graph &graph) {
  if (graph.empty())
    return false;
  Ids todo{graph.begin()->first};
  std::set<Id> seen;
  while (!todo.empty()) {
    auto u = todo.back();
    todo.pop_back();
    if (seen.insert(u).second)
      for (auto v : graph.at(u))
        todo.push_back(v);
  }
  return seen.size() == graph.size();
}
bool cycle(const std::vector<Edge> &edges) {
  Graph g;
  for (auto [a, b] : edges) {
    if (a == b || !g[a].insert(b).second)
      return false;
    g[b].insert(a);
  }
  for (auto &[v, adj] : g)
    if (adj.size() != 2)
      return false;
  return connected(g);
}
std::vector<Edge> ring(const Cells &cells, Id u, Id v) {
  std::vector<Edge> link;
  for (auto t : cells) {
    Edge e{};
    int i = 0;
    for (Id w : t)
      if (w != u && w != v)
        e.at(i++) = w;
    link.push_back(e);
  }
  require(cycle(link), "edge link must be one interior cycle");
  return link;
}
using Complex = std::set<Ids>;
void closure(Complex &out, Ids simplex) {
  std::sort(simplex.begin(), simplex.end());
  for (size_t mask = 1; mask < (size_t(1) << simplex.size()); ++mask) {
    Ids face;
    for (size_t j = 0; j < simplex.size(); ++j)
      if (mask & (size_t(1) << j))
        face.push_back(simplex[j]);
    out.insert(face);
  }
}
Complex sphere(const Cells &cells, Id center) {
  Graph graph;
  std::map<Id, std::vector<Edge>> fans;
  std::set<Face> triangles;
  Complex link;
  for (auto t : cells) {
    Face f{};
    int k = 0;
    for (auto u : t)
      if (u != center)
        f.at(k++) = u;
    require(triangles.insert(sorted(f)).second, "duplicate link triangle");
    closure(link, {f[0], f[1], f[2]});
    for (int i = 0; i < 3; i++) {
      Id a = f[i], b = f[(i + 1) % 3], c = f[(i + 2) % 3];
      graph[a].insert(b);
      graph[b].insert(a);
      fans[a].push_back({b, c});
    }
  }
  for (auto &[v, fan] : fans)
    require(cycle(fan), "pinched vertex link");
  require(connected(graph) && 2 * graph.size() == triangles.size() + 4,
          "non-spherical vertex link");
  return link;
}
auto shell(const Cells &cells) {
  std::map<Face, int> sides;
  for (auto t : cells)
    for (int i = 0; i < 4; i++) {
      auto f = outward(t, i);
      int sign = odd(f) ? -1 : 1;
      auto [it, fresh] = sides.emplace(sorted(f), sign);
      if (!fresh) {
        require(it->second == -sign, "inconsistent or non-manifold cavity");
        it->second = 0;
      }
    }
  std::erase_if(sides, [](auto &kv) { return kv.second == 0; });
  return sides;
}
} // namespace

Editor::Editor(Mesh data, Ids protected_nodes, Ids face_tags, size_t max_star)
    : m(std::move(data)), budget(max_star) {
  require(budget > 0, "invalid star budget");
  auto a = analyze(m);
  require(face_tags.empty() || face_tags.size() == a.faces.size(),
          "wrong face tag count");
  for (size_t i = 0; i < a.faces.size(); ++i) {
    auto f = a.faces[i];
    locked.insert(f.begin(), f.end());
    if (!face_tags.empty()) {
      require(face_tags[i] > 0, "invalid tag");
      tags.emplace(sorted(f), face_tags[i]);
    }
  }
  stars.resize(m.points.size());
  for (size_t i = 0; i < m.cells.size(); ++i) {
    metrics.push_back({a.volumes[i], a.ratios[i]});
    for (Id v : m.cells[i])
      stars[v].push_back(i);
  }
  for (auto v : protected_nodes) {
    star(v);
    locked.insert(v);
  }
}
const Ids &Editor::star(Id v) const {
  require(v >= 0 && size_t(v) < stars.size() && !stars[v].empty(),
          "missing vertex");
  return stars[v];
}
Ids Editor::common(Id u, Id v) const {
  require(u != v, "invalid edge");
  auto &a = star(u);
  auto &b = star(v);
  Ids out;
  std::set_intersection(a.begin(), a.end(), b.begin(), b.end(),
                        std::back_inserter(out));
  return out;
}
Ids Editor::incident(Face f) const {
  require(f[0] != f[2] && f[1] != f[2], "invalid face");
  star(f[2]);
  auto ids = common(f[0], f[1]);
  std::erase_if(ids, [&](Id i) { return !has(m.cells[i], f[2]); });
  return ids;
}
Cells Editor::cells(const Ids &ids) const {
  require(ids.size() <= budget, "star budget exceeded");
  Cells out;
  for (auto id : ids)
    out.push_back(m.cells[id]);
  return out;
}
Tet Editor::positive(Tet t) const {
  auto &p = m.points;
  if (orient3d(p[t[0]], p[t[1]], p[t[2]], p[t[3]]) < 0)
    std::swap(t[0], t[1]);
  return t;
}

void Editor::apply(Ids ids, Cells next, double floor, bool improve,
                   std::optional<Vec> midpoint) {
  require(!ids.empty() && !next.empty() && floor >= 0 && floor <= 1,
          "empty patch or invalid quality threshold");
  auto old = cells(ids);
  require(shell(old) == shell(next), "oriented cavity boundary changed");
  Id region = m.regions[ids.front()];
  double before = 1, after = 1;
  long double oldvol = 0, newvol = 0;
  for (Id i : ids) {
    require(m.regions[i] == region, "material interface protected");
    oldvol += metrics[i].volume;
    before = std::min(before, metrics[i].ratio);
  }
  std::vector<Metrics> scores;
  auto point = [&](Id v) {
    return size_t(v) == m.points.size() ? midpoint.value() : m.points.at(v);
  };
  for (auto t : next) {
    auto a = point(t[0]), b = point(t[1]), c = point(t[2]), d = point(t[3]);
    require(orient3d(a, b, c, d) > 0, "nonpositive replacement");
    auto q = measure(a, b, c, d);
    scores.push_back(q);
    newvol += q.volume;
    after = std::min(after, q.ratio);
  }
  require(std::abs(newvol - oldvol) <= 1e-12L * oldvol,
          "cavity volume mismatch");
  require(after >= floor && (!improve || after > before + 1e-12),
          "local quality rejected");

  // Stage only touched incidence lists. Allocation and validation precede
  // publication. The same buffers hold the reverse patch after the swaps.
  Patch patch{m.points.size(), m.cells.size(), region, std::move(ids), {}};
  for (auto t : old)
    for (Id v : t)
      patch.stars.try_emplace(v, stars[v]);
  for (auto &[v, rows] : patch.stars)
    std::erase_if(rows, [&](Id i) {
      return std::binary_search(patch.old.begin(), patch.old.end(), i);
    });
  for (size_t j = 0; j < next.size(); ++j)
    for (auto v : next[j])
      patch.stars[v].push_back(m.cells.size() + j);

  // Geometric growth avoids a whole-mesh copy on every insertion.
  auto grow = [](auto &rows, size_t extra) {
    if (rows.size() + extra > rows.capacity())
      rows.reserve(
          std::max(rows.size() + extra, rows.size() + rows.size() / 2));
  };
  grow(m.cells, next.size());
  grow(m.regions, next.size());
  grow(metrics, next.size());
  if (midpoint) {
    grow(stars, 1);
    grow(m.points, 1);
  }
  history.push_back(std::move(patch));
  auto &step = history.back();
  if (midpoint) {
    m.points.push_back(*midpoint);
    stars.emplace_back();
  }
  for (Id i : step.old)
    m.regions[i] = 0;
  for (size_t j = 0; j < next.size(); ++j) {
    m.cells.push_back(next[j]);
    m.regions.push_back(region);
    metrics.push_back(scores[j]);
  }
  for (auto &[v, rows] : step.stars)
    stars[v].swap(rows);
}

Id Editor::split(Id u, Id v, double floor) {
  auto ids = common(u, v);
  auto old = cells(ids);
  ring(old, u, v);
  Id mid = m.points.size();
  Vec x;
  for (int j = 0; j < 3; ++j)
    x[j] = std::midpoint(m.points[u][j], m.points[v][j]);
  Cells next;
  for (auto t : old) {
    auto a = t, b = t;
    std::replace(a.begin(), a.end(), u, mid);
    std::replace(b.begin(), b.end(), v, mid);
    next.push_back(a);
    next.push_back(b);
  }
  apply(ids, next, floor, false, x);
  return mid;
}

void Editor::collapse(Id u, Id v, double floor) {
  require(!locked.contains(u) && !locked.contains(v), "protected endpoint");
  auto edge = common(u, v);
  auto loop = ring(cells(edge), u, v);
  auto left = cells(star(u)), right = cells(star(v));
  require(left.size() + right.size() - edge.size() <= budget,
          "star budget exceeded");
  for (auto i : star(u))
    require(m.regions[i] == m.regions[edge[0]], "material junction");
  auto a = sphere(left, u), b = sphere(right, v);
  Complex joint, link;
  std::set_intersection(a.begin(), a.end(), b.begin(), b.end(),
                        std::inserter(joint, joint.end()));
  for (auto e : loop)
    closure(link, {e[0], e[1]});
  require(joint == link, "simplicial link condition failed");
  Cells merged, next;
  for (auto t : left)
    if (!has(t, v))
      merged.push_back(t);
  for (auto t : right)
    if (!has(t, u)) {
      std::replace(t.begin(), t.end(), v, u);
      next.push_back(t);
      merged.push_back(t);
    }
  sphere(merged, u);
  apply(star(v), next, floor, true);
}

void Editor::flip23(Face f, double floor, bool improve) {
  auto ids = incident(f);
  require(ids.size() == 2, "expected an internal triangle");
  auto apex = [&](Id i) {
    for (auto v : m.cells[i])
      if (!has(f, v))
        return v;
    throw std::invalid_argument("missing apex");
  };
  Id a = apex(ids[0]), b = apex(ids[1]);
  require(common(a, b).empty(), "diagonal already present");
  Cells next;
  for (int j = 0; j < 3; ++j)
    next.push_back(positive({a, b, f[j], f[(j + 1) % 3]}));
  apply(ids, next, floor, improve);
}
void Editor::flip32(Id u, Id v, double floor, bool improve) {
  auto ids = common(u, v);
  require(ids.size() == 3, "expected a three-cell edge");
  auto loop = ring(cells(ids), u, v);
  std::set<Id> vertices;
  for (auto e : loop)
    vertices.insert(e.begin(), e.end());
  require(vertices.size() == 3, "invalid link");
  Face f;
  std::copy(vertices.begin(), vertices.end(), f.begin());
  require(incident(f).empty(), "replacement triangle already present");
  apply(ids, {positive({f[0], f[1], f[2], u}), positive({f[0], f[1], f[2], v})},
        floor, improve);
}
void Editor::flip44(Id u, Id v, Id a, Id b, double floor) {
  auto ids = common(u, v);
  require(ids.size() == 4, "expected a four-cell edge");
  auto old = cells(ids);
  auto loop = ring(old, u, v);
  std::set<Id> opposite;
  for (auto edge : loop) {
    require(has(edge, a) != has(edge, b),
            "replacement must be an opposite diagonal");
    for (auto w : edge)
      if (w != a && w != b)
        opposite.insert(w);
  }
  require(opposite.size() == 2 && common(a, b).empty(),
          "invalid replacement diagonal");
  auto &p = m.points;
  // Strict convexity: all other vertices lie inside every shell half-space.
  for (auto [f, sign] : shell(old)) {
    for (auto w : {a, b, u, v, *opposite.begin(), *opposite.rbegin()})
      if (!has(f, w))
        require(sign * orient3d(p[f[0]], p[f[1]], p[f[2]], p[w]) < 0,
                "nonconvex octahedron");
  }
  Cells next;
  for (auto w : opposite)
    for (auto x : {u, v})
      next.push_back(positive({a, b, w, x}));
  apply(ids, next, floor, true);
}
void Editor::undo() {
  require(!history.empty(), "no operation to undo");
  auto &step = history.back();
  for (auto &[v, rows] : step.stars)
    stars[v].swap(rows);
  stars.resize(step.points);
  m.points.resize(step.points);
  metrics.resize(step.cells);
  m.cells.resize(step.cells);
  m.regions.resize(step.cells);
  for (auto i : step.old)
    m.regions[i] = step.region;
  history.pop_back();
}
Snapshot Editor::snapshot() const {
  Snapshot out;
  auto &data = out.mesh;
  Ids inverse(stars.size(), -1);
  for (size_t v = 0; v < stars.size(); ++v)
    if (!stars[v].empty()) {
      inverse[v] = data.points.size();
      out.point_ids.push_back(v);
      data.points.push_back(m.points[v]);
    }
  for (size_t i = 0; i < m.cells.size(); ++i)
    if (m.regions[i]) {
      auto t = m.cells[i];
      for (auto &v : t)
        v = inverse[v];
      data.cells.push_back(t);
      data.regions.push_back(m.regions[i]);
      out.cell_ids.push_back(i);
    }
  auto check = analyze(data);
  if (!tags.empty()) {
    require(tags.size() == check.faces.size(), "boundary count changed");
    for (auto f : check.faces) {
      for (auto &v : f)
        v = out.point_ids[v];
      auto i = tags.find(sorted(f));
      require(i != tags.end(), "lost protected tag");
      out.tags.push_back(i->second);
    }
  }
  return out;
}
} // namespace eonmesh
