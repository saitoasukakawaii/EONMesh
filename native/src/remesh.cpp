#include "eonmesh/remesh.hpp"
#include "optimization_quality.hpp"
#include <set>
#include <tuple>

namespace eonmesh {
namespace {
using Edge = std::array<Id, 2>;
bool has(Tet t, Id v) { return std::find(t.begin(), t.end(), v) != t.end(); }

// The opposite edges of the tetrahedra in a closed edge star must form
// one simple polygon. An open chain would change the exterior.
std::vector<Id> polygon(const Mesh &m, Edge edge, const std::vector<Id> &star) {
  std::vector<Edge> sides;
  for (Id cell : star) {
    Edge side{};
    int n = 0;
    for (Id v : m.cells[cell])
      if (v != edge[0] && v != edge[1])
        side[n++] = v;
    sides.push_back(side);
  }
  std::vector<Id> ring{sides.back()[0], sides.back()[1]};
  sides.pop_back();
  while (!sides.empty()) {
    auto it = std::find_if(sides.begin(), sides.end(), [&](Edge e) {
      return e[0] == ring.back() || e[1] == ring.back();
    });
    if (it == sides.end())
      return {};
    Id next = (*it)[(*it)[0] == ring.back()];
    sides.erase(it);
    if (sides.empty())
      return next == ring.front() ? ring : std::vector<Id>{};
    if (std::find(ring.begin(), ring.end(), next) != ring.end())
      return {};
    ring.push_back(next);
  }
  return {};
}

struct Batch {
  const Mesh &m;
  const Audit &a;
  const std::vector<Id> &locks;
  Id region;
  double threshold;
  std::vector<bool> used;
  std::set<Edge> added;
  std::set<Face> added_faces;
  std::vector<Tet> fresh;
  std::vector<Id> labels;
  RemeshResult &stats;

  bool existing(Id u, Id v, Id third = -1) const {
    for (auto i = a.offsets[u]; i < a.offsets[u + 1]; ++i) {
      auto t = m.cells[a.incident[i]];
      if (has(t, v) && (third < 0 || has(t, third)))
        return true;
    }
    return false;
  }

  bool replace(Id seed, Edge edge) {
    std::vector<Id> star;
    double old_volume = 0, old_angle = 90;
    for (auto j = a.offsets[edge[0]]; j < a.offsets[edge[0] + 1]; ++j) {
      Id id = a.incident[j];
      if (!has(m.cells[id], edge[1]))
        continue;
      if (locks[id] || used[id] || m.regions[id] != m.regions[seed] ||
          a.ratios[id] < a.ratios[seed])
        return false;
      star.push_back(id);
      if (star.size() > 5)
        return false;
      old_volume += a.volumes[id];
    }
    if (star.size() < 3)
      return false;
    auto ring = polygon(m, edge, star);
    const size_t n = ring.size();
    if (!n)
      return false;
    for (auto id : star)
      old_angle = std::min(old_angle, detail::margin(m.points, m.cells[id]));
    // For triangles, quads and pentagons the cyclic fans enumerate every
    // triangulation. Reject any chord already occupied outside the cavity.
    double best = a.ratios[seed] + 1e-9;
    std::vector<Tet> winner;
    std::vector<Edge> chords;
    for (size_t k = 0; k < (n == 3 ? 1 : n == 4 ? 2 : n); ++k) {
      std::rotate(ring.begin(), ring.begin() + 1, ring.end());
      std::vector<Edge> diagonal;
      bool valid = true;
      for (size_t j = 2; j + 1 < n; ++j) {
        auto e = sorted(Edge{ring[0], ring[j]});
        if (added.count(e) || existing(e[0], e[1]))
          valid = false;
        diagonal.push_back(e);
      }
      if (!valid)
        continue;
      if (n == 3 &&
          (existing(ring[0], ring[1], ring[2]) ||
           added_faces.count(sorted(Face{ring[0], ring[1], ring[2]}))))
        continue;
      double volume = 0, low = 1;
      std::vector<Tet> trial;
      for (size_t j = 1; j + 1 < n && valid; ++j) {
        auto u = ring[0], v = ring[j], w = ring[j + 1];
        auto &p = m.points;
        Vec normal = cross(p[v] - p[u], p[w] - p[u]);
        double d0 = dot(normal, p[edge[0]] - p[u]),
               d1 = dot(normal, p[edge[1]] - p[u]);
        if (!((d0 < 0 && d1 > 0) || (d1 < 0 && d0 > 0))) {
          valid = false;
          break;
        }
        if (d0 < 0)
          std::swap(v, w);
        for (auto tet : {Tet{u, v, w, edge[0]}, Tet{u, w, v, edge[1]}}) {
          auto x = p[tet[0]], y = p[tet[1]], z = p[tet[2]], b = p[tet[3]];
          auto scale = std::max({norm2(y - x), norm2(z - x), norm2(b - x)});
          if (dot(cross(y - x, z - x), b - x) <=
              1e-12 * scale * std::sqrt(scale)) {
            valid = false;
            break;
          }
          auto q = measure(x, y, z, b);
          low = std::min(low, q.ratio);
          if (low <= best ||
              detail::margin(p, tet) < std::min(old_angle, 10.) - 1e-9) {
            valid = false;
            break;
          }
          volume += q.volume;
          trial.push_back(tet);
        }
      }
      if (!valid || std::abs(volume - old_volume) > 1e-10 * old_volume)
        continue;
      best = low;
      winner = std::move(trial);
      chords = std::move(diagonal);
    }
    if (winner.empty())
      return false;
    for (auto id : star)
      used[id] = true;
    added.insert(chords.begin(), chords.end());
    if (n == 3) {
      added_faces.insert(sorted(Face{ring[0], ring[1], ring[2]}));
      ++stats.flips32;
    } else if (n == 4)
      ++stats.flips44;
    else
      ++stats.expansions;
    fresh.insert(fresh.end(), winner.begin(), winner.end());
    labels.insert(labels.end(), winner.size(), m.regions[seed]);
    return true;
  }
  // If an edge cannot be removed, open a face between two poor tetrahedra.
  // Only use a missing diagonal with a positive, volume-preserving fan.
  bool flip_face(Id id) {
    if (a.ratios[id] >= .28)
      return false;
    auto t = m.cells[id];
    for (int j = 0; j < 4; ++j) {
      Id other = a.adjacent[id][j];
      if (other < 0 || used[other] || locks[other] ||
          m.regions[id] != m.regions[other])
        continue;
      Id v = -1;
      for (auto u : m.cells[other])
        if (!has(t, u))
          v = u;
      if (v < 0)
        continue;
      auto edge = sorted(Edge{t[j], v});
      if (added.count(edge) || existing(t[j], v))
        continue;
      auto f = outward(t, j);
      double sum = a.volumes[id] + a.volumes[other], volume = 0;
      double floor = std::min({10., detail::margin(m.points, t),
                               detail::margin(m.points, m.cells[other])});
      std::array<Tet, 3> trial;
      bool valid = true;
      for (int k = 0; k < 3; ++k) {
        Tet cell = {t[j], v, f[k], f[(k + 1) % 3]};
        auto &p = m.points;
        auto x = p[cell[0]], y = p[cell[1]], z = p[cell[2]], b = p[cell[3]];
        auto scale = std::max({norm2(y - x), norm2(z - x), norm2(b - x)});
        if (dot(cross(y - x, z - x), b - x) <=
            1e-12 * scale * std::sqrt(scale)) {
          valid = false;
          break;
        }
        auto q = measure(x, y, z, b);
        if (q.ratio <= a.ratios[id] + 1e-8 || detail::margin(p, cell) < floor) {
          valid = false;
          break;
        }
        trial[k] = cell;
        volume += q.volume;
      }
      if (!valid || std::abs(volume - sum) > 1e-10 * sum)
        continue;
      used[id] = used[other] = true;
      added.insert(edge);
      fresh.insert(fresh.end(), trial.begin(), trial.end());
      labels.insert(labels.end(), trial.size(), m.regions[id]);
      ++stats.expansions;
      return true;
    }
    return false;
  }
  void run() {
    std::vector<Id> queue;
    for (size_t i = 0; i < m.cells.size(); ++i)
      if (!locks[i] && (!region || region == m.regions[i]) &&
          a.ratios[i] < threshold)
        queue.push_back(Id(i));
    std::stable_sort(queue.begin(), queue.end(),
                     [&](Id u, Id v) { return a.ratios[u] < a.ratios[v]; });
    for (auto id : queue) {
      auto t = m.cells[id];
      for (int i = 1; i < 4 && !used[id]; ++i)
        for (int j = 0; j < i; ++j)
          if (replace(id, {t[i], t[j]}))
            break;
      if (!used[id])
        flip_face(id);
    }
  }
};

// For slivers pinned to a triangulated boundary, no legal edge flip may
// exist. Grow a visible cavity around an off-centre interior point instead.
// An exposed facet with a nonpositive or poor cone must be swallowed. The
// proposal is rejected if that would cross a lock, port or material face.
struct Cone {
  Vec point;
  std::set<Id> patch;
  std::vector<Tet> cells;
  double merit = 0;
};

Cone propose(const Mesh &m, const Audit &a, const std::vector<Id> &locked,
             Id seed, Vec point, double goal, double angle) {
  Cone trial{point, {seed}, {}, 1.};
  std::vector<Id> queue{seed};
  auto local = m.points.size();
  std::set<Id> vertices, exposed;
  double total = 0, volume = 0;
  auto cone = [&](Face f) {
    auto x = m.points[f[0]], y = m.points[f[1]], z = m.points[f[2]];
    auto u = x - point, v = y - point, w = z - point;
    double det = dot(u, cross(v, w));
    double scale = norm2(u) + norm2(v) + norm2(w) + norm2(y - x) +
                   norm2(z - x) + norm2(z - y);
    if (det <= 1e-12 * scale * std::sqrt(scale))
      return 0.;
    double root = std::cbrt(det / 2);
    double q = 12 * root * root / scale;
    if (q < goal)
      return 0.;
    std::vector<Vec> p{point, x, y, z};
    if (detail::margin(p, {0, 1, 2, 3}) < angle)
      return 0.;
    return q;
  };
  for (size_t k = 0; k < queue.size(); ++k) {
    auto id = queue[k];
    auto t = m.cells[id];
    for (int j = 0; j < 4; ++j) {
      Id other = a.adjacent[id][j];
      if (trial.patch.contains(other) || cone(outward(t, j)) > 0)
        continue;
      if (other < 0 || locked[other] || m.regions[other] != m.regions[seed] ||
          queue.size() >= 36)
        return {};
      trial.patch.insert(other);
      queue.push_back(other);
    }
  }
  for (Id id : queue) {
    auto t = m.cells[id];
    vertices.insert(t.begin(), t.end());
    total += a.volumes[id];
    for (int j = 0; j < 4; ++j) {
      if (trial.patch.contains(a.adjacent[id][j]))
        continue;
      auto f = outward(t, j);
      exposed.insert(f.begin(), f.end());
      auto q = cone(f);
      if (q <= 0)
        return {};
      trial.merit = std::min(trial.merit, q);
      volume += dot(m.points[f[0]] - point,
                    cross(m.points[f[1]] - point, m.points[f[2]] - point)) /
                6.;
      trial.cells.push_back({Id(local), f[0], f[1], f[2]});
    }
  }
  if (vertices != exposed || trial.cells.empty() ||
      std::abs(volume - total) > total * 1e-10)
    return {};
  return trial;
}

void slivers(Mesh &m, const Audit &a, const std::vector<Id> &locked, Id region,
             double threshold, Id limit, RemeshResult &result) {
  std::vector<Id> queue;
  const double target = std::min(.24, threshold);
  for (size_t i = 0; i < m.cells.size(); ++i)
    if (!locked[i] && (!region || region == m.regions[i]) &&
        a.ratios[i] < target)
      queue.push_back(Id(i));
  std::stable_sort(queue.begin(), queue.end(),
                   [&](Id u, Id v) { return a.ratios[u] < a.ratios[v]; });
  std::vector<Id> blocked = locked;
  std::vector<Tet> fresh;
  std::vector<Id> labels;
  std::set<Id> replaced;
  for (auto seed : queue) {
    if (result.insertions == limit)
      break;
    if (blocked[seed])
      continue;
    Cone best;
    auto t = m.cells[seed];
    auto &p = m.points;
    auto center = (p[t[0]] + p[t[1]] + p[t[2]] + p[t[3]]) * .25;
    std::vector<Vec> candidates;
    for (int j = 0; j < 4; ++j) {
      auto f = outward(t, j);
      auto x = p[f[0]], y = p[f[1]], z = p[f[2]];
      auto n = cross(y - x, z - x);
      auto h = std::sqrt((norm2(x - y) + norm2(y - z) + norm2(z - x)) /
                         (3 * norm2(n)));
      for (double factor : {.18, .32, .5}) {
        candidates.push_back(center + n * (h * factor));
        candidates.push_back(center - n * (h * factor));
      }
      auto neighbor = a.adjacent[seed][j];
      if (neighbor >= 0)
        for (auto v : m.cells[neighbor])
          if (!has(t, v)) {
            candidates.push_back((x + y + z + p[v]) * .25);
            candidates.push_back((center + p[v]) * .5);
          }
    }
    for (double floor : {.36, .27, target}) {
      for (auto point : candidates) {
        auto candidate = propose(m, a, blocked, seed, point, floor,
                                 std::min(9., floor * 30));
        if (candidate.merit > best.merit)
          best = std::move(candidate);
      }
      if (!best.cells.empty())
        break;
    }
    if (best.cells.empty())
      continue;
    for (auto id : best.patch) {
      blocked[id] = 1;
      replaced.insert(id);
    }
    fresh.insert(fresh.end(), best.cells.begin(), best.cells.end());
    labels.insert(labels.end(), best.cells.size(), m.regions[seed]);
    m.points.push_back(best.point);
    ++result.insertions;
  }
  if (fresh.empty())
    return;
  result.cone_delta = Id(fresh.size()) - Id(replaced.size());
  size_t next = 0;
  for (size_t i = 0; i < m.cells.size(); ++i)
    if (!replaced.contains(Id(i))) {
      m.cells[next] = m.cells[i];
      m.regions[next] = m.regions[i];
      ++next;
    }
  m.cells.resize(next);
  m.regions.resize(next);
  m.cells.insert(m.cells.end(), fresh.begin(), fresh.end());
  m.regions.insert(m.regions.end(), labels.begin(), labels.end());
}

// Improve mean ratio inside a selected region. For a free node x the
// logarithmic gradient of q is (2/3) grad(log V) - grad(log sum(edge^2)).
// A backtracking search retains positive orientation, the local quality
// floor up to 0.45, and each cell's dihedral margin up to ten degrees.
void fair(Mesh &m, const Audit &a, const std::vector<Id> &locks, Id region,
          Id sweeps) {
  std::vector<bool> fixed(m.points.size());
  for (auto f : a.faces)
    for (auto v : f)
      fixed[v] = true;
  for (size_t i = 0; i < m.cells.size(); ++i)
    if (locks[i] || (region && region != m.regions[i]))
      for (auto v : m.cells[i])
        fixed[v] = true;
  auto &p = m.points;
  for (Id sweep = 0; sweep < sweeps; ++sweep) {
    for (size_t v = 0; v < p.size(); ++v) {
      if (fixed[v])
        continue;
      auto x = p[v];
      Vec g{};
      struct Item {
        Tet t;
        Face f;
        Vec n;
        double margin;
      };
      std::vector<Item> ring;
      double scale = std::numeric_limits<double>::infinity(), old = 0,
             floor = .45;
      for (Id i = a.offsets[v]; i < a.offsets[v + 1]; ++i) {
        auto t = m.cells[a.incident[i]];
        auto f =
            outward(t, int(std::find(t.begin(), t.end(), Id(v)) - t.begin()));
        auto u = p[f[0]] - x, b = p[f[1]] - x, c = p[f[2]] - x;
        auto n = cross(b - u, c - u);
        double den = norm2(u) + norm2(b) + norm2(c) + norm2(u - b) +
                     norm2(u - c) + norm2(c - b);
        double det = dot(n, u);
        double root = std::cbrt(det / 2);
        double q = 12 * root * root / den;
        g = g + ((u + b + c) * (2. / den) - n * (2. / (3 * det))) * q;
        old += q;
        floor = std::min(floor, q);
        ring.push_back({t, f, n, std::min(10., detail::margin(p, t))});
        scale = std::min({scale, norm2(u), norm2(b), norm2(c)});
      }
      if (!(norm2(g) > 0))
        continue;
      g = g * std::sqrt(scale / norm2(g));
      double best = old;
      Vec chosen = x;
      for (double step = .32; step > .002; step *= .5) {
        p[v] = x + g * step;
        double sum = 0;
        bool ok = true;
        for (const auto &item : ring) {
          auto f = item.f;
          auto u = p[f[0]] - p[v], b = p[f[1]] - p[v], c = p[f[2]] - p[v];
          double det = dot(item.n, u);
          if (det <= 0) {
            ok = false;
            break;
          }
          double root = std::cbrt(det / 2);
          double q = 12 * root * root /
                     (norm2(u) + norm2(b) + norm2(c) + norm2(u - b) +
                      norm2(u - c) + norm2(c - b));
          if (q < floor - 1e-12) {
            ok = false;
            break;
          }
          sum += q;
        }
        if (!ok || sum <= best + 1e-10)
          continue;
        for (const auto &item : ring)
          if (detail::margin(p, item.t) < item.margin - 1e-9) {
            ok = false;
            break;
          }
        if (ok) {
          best = sum;
          chosen = p[v];
        }
      }
      p[v] = chosen;
    }
  }
}

using Shell = std::set<std::tuple<Face, bool, Id, Id>>;
Shell boundary(const Mesh &m, const Audit &a) {
  Shell ret;
  for (size_t i = 0; i < a.faces.size(); ++i)
    ret.emplace(sorted(a.faces[i]), odd(a.faces[i]), m.regions[a.owners[i]],
                a.neighbors[i] < 0 ? -1 : m.regions[a.neighbors[i]]);
  return ret;
}
} // namespace

RemeshResult remesh(Mesh m, std::vector<Id> locked, Id region, Id passes,
                    double threshold, Id max_points, Id relax_passes) {
  require(relax_passes >= 0 && relax_passes <= 8 && max_points >= 0 &&
              max_points <= 10000 && region >= 0 && passes >= 1 &&
              passes <= 12 && threshold > 0 && threshold <= 1 &&
              locked.size() == m.cells.size() &&
              std::all_of(locked.begin(), locked.end(),
                          [](Id n) { return n == 0 || n == 1; }),
          "invalid remesh selection");
  require(!region || std::find(m.regions.begin(), m.regions.end(), region) !=
                         m.regions.end(),
          "unknown remesh region");
  RemeshResult result;
  auto a = analyze(m, true);
  const auto constraints = boundary(m, a);
  for (Id k = 0; k < passes; ++k) {
    Batch batch{
        m,  a,  locked, region, threshold, std::vector<bool>(m.cells.size()),
        {}, {}, {},     {},     result};
    batch.run();
    if (batch.fresh.empty())
      break;
    size_t next = 0;
    for (size_t i = 0; i < m.cells.size(); ++i)
      if (!batch.used[i]) {
        m.cells[next] = m.cells[i];
        m.regions[next] = m.regions[i];
        locked[next] = locked[i];
        ++next;
      }
    m.cells.resize(next);
    m.regions.resize(next);
    m.cells.insert(m.cells.end(), batch.fresh.begin(), batch.fresh.end());
    m.regions.insert(m.regions.end(), batch.labels.begin(), batch.labels.end());
    locked.resize(next);
    locked.resize(m.cells.size(), 0);
    a = analyze(m, true);
    require(boundary(m, a) == constraints, "remeshing changed protected faces");
  }
  if (relax_passes) {
    fair(m, a, locked, region, relax_passes);
    a = analyze(m, true);
    require(boundary(m, a) == constraints,
            "relaxation changed a protected face");
  }
  if (max_points) {
    slivers(m, a, locked, region, threshold, max_points, result);
    require(boundary(m, analyze(m)) == constraints,
            "cavity insertion changed a protected face");
  }
  result.mesh = std::move(m);
  return result;
}
} // namespace eonmesh
