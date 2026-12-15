#include "eonmesh/adapt.hpp"
#include "eonmesh/geometry.hpp"
#include <map>
#include <numbers>
#include <numeric>
#include <set>
namespace eonmesh {
namespace {
void check_edge(EdgeId e, size_t n) {
  for (auto v : e)
    require(v >= 0 && size_t(v) < n, "invalid metric edge index");
  require(e[0] != e[1], "self edge");
}
void check_tensor(const Tensor &t) {
  for (auto v : t)
    require(std::isfinite(v), "nonfinite tensor");
  require(t[1] == t[3] && t[2] == t[6] && t[5] == t[7], "asymmetric metric");
}
void check_field(const std::vector<Vec> &p, const std::vector<Tensor> &m) {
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
double length(const std::vector<Vec> &p, const std::vector<Tensor> &m,
              EdgeId e) {
  auto [a, b] = e;
  auto d = p[b] - p[a];
  double q = 0;
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) {
      int k = 3 * i + j;
      q += d[i] * (.5 * m[a][k] + .5 * m[b][k]) * d[j];
    }
  require(q > 0 && std::isfinite(q), "unresolved metric length");
  return std::sqrt(q);
}
std::vector<bool> locks(size_t n, const std::vector<Id> &ids) {
  std::vector<bool> mask(n);
  for (auto i : ids) {
    require(i >= 0 && size_t(i) < n && !mask[i], "invalid fixed vertex");
    mask[i] = true;
  }
  return mask;
}
// atan2(sin(theta), abs(cos(theta))) measures distance to either
// singular dihedral limit without subtracting nearly equal angles.
double margin(const std::vector<Vec> &p, Tet t) {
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
bool dominates(const std::vector<double> &trial,
               const std::vector<double> &base, double tol) {
  double delta = 0;
  for (size_t j = 0; j < base.size(); j++) {
    delta += trial[j] - base[j];
    if (delta < -tol * (j + 1))
      return false;
  }
  return true;
}
Metrics score(const std::vector<Vec> &p, Tet t) {
  return measure(p[t[0]], p[t[1]], p[t[2]], p[t[3]]);
}
} // namespace
Graded gradation(std::vector<Tensor> x, const std::vector<EdgeId> &edges,
                 const std::vector<Id> &fixed, double limit, int passes) {
  require(limit > 0 && std::isfinite(limit) && passes > 0 && passes <= 1000 &&
              !edges.empty(),
          "invalid gradation controls");
  auto mask = locks(x.size(), fixed);
  std::vector<Id> deg(x.size());
  for (auto e : edges) {
    check_edge(e, x.size());
    for (auto i : e)
      deg[i]++;
  }
  for (auto &t : x)
    check_tensor(t);
  const double tol = 1e-10 * std::max(1., limit);
  std::vector<double> peaks;
  std::vector<Tensor> corr(x.size());
  for (int k = 0; k <= passes; k++) {
    double peak = 0;
    std::fill(corr.begin(), corr.end(), Tensor{});
    for (auto [a, b] : edges) {
      Tensor d;
      double q = 0;
      for (int i = 0; i < 9; i++) {
        d[i] = x[a][i] - x[b][i];
        q += d[i] * d[i];
      }
      require(std::isfinite(q), "nonfinite log metric");
      double v = std::sqrt(q);
      peak = std::max(peak, v);
      if (v <= limit)
        continue;
      int count = int(!mask[a]) + int(!mask[b]);
      require(count || v <= limit + tol, "incompatible fixed metric edge");
      if (!count)
        continue;
      double step = (1 - limit / v) / count;
      for (int i = 0; i < 9; i++) {
        corr[a][i] -= step * d[i];
        corr[b][i] += step * d[i];
      }
    }
    peaks.push_back(peak);
    if (peak <= limit + tol)
      return {std::move(x), std::move(peaks)};
    for (size_t i = 0; i < x.size(); i++)
      if (deg[i] && !mask[i])
        for (int j = 0; j < 9; j++)
          x[i][j] += corr[i][j] / deg[i];
  }
  throw std::invalid_argument("metric gradation did not converge");
}
std::vector<double> lengths(const std::vector<Vec> &p,
                            const std::vector<Tensor> &m,
                            const std::vector<EdgeId> &e) {
  check_field(p, m);
  std::vector<double> out;
  for (auto edge : e) {
    check_edge(edge, p.size());
    out.push_back(length(p, m, edge));
  }
  return out;
}
Refinement adapt(const Mesh &data, const std::vector<Tensor> &m,
                 const std::vector<Id> &marked, double threshold, Id budget,
                 double floor, const std::string &policy) {
  require(!marked.empty() && threshold > 0 && std::isfinite(threshold) &&
              budget > 0 && floor >= 0 && floor <= 1,
          "invalid refinement controls");
  require(policy == "interior" || policy == "interface" || policy == "both",
          "unknown edge policy");
  auto &p = data.points;
  check_field(p, m);
  auto a = analyze(data, true);
  std::set<EdgeId> outside, interface;
  for (size_t i = 0; i < a.faces.size(); ++i) {
    auto f = a.faces[i];
    for (int j = 0; j < 3; j++)
      (a.neighbors[i] < 0 ? outside : interface)
          .insert(sorted(EdgeId{f[j], f[(j + 1) % 3]}));
  }
  std::vector<std::pair<double, EdgeId>> order;
  std::vector<bool> seen(data.cells.size());
  for (auto i : marked) {
    require(i >= 0 && size_t(i) < data.cells.size() && !seen[i],
            "invalid marked cell");
    seen[i] = true;
    auto t = data.cells[i];
    for (int j = 0; j < 4; j++)
      for (int k = 0; k < j; k++) {
        auto e = sorted(EdgeId{t[j], t[k]});
        if (outside.contains(e) ||
            (policy != "both" &&
             interface.contains(e) != (policy == "interface")))
          continue;
        double l = length(p, m, e);
        if (l > threshold)
          order.emplace_back(-l, e);
      }
  }
  std::sort(order.begin(), order.end());
  order.erase(std::unique(order.begin(), order.end()), order.end());
  Refinement out;
  out.mesh.points = p;
  std::vector<Id> owner(data.cells.size(), -1);
  std::set<Vec> existing(p.begin(), p.end());
  std::vector<Id> star;
  for (auto [neg, e] : order) {
    if (Id(out.edges.size()) >= budget)
      break;
    auto [u, v] = e;
    star.clear();
    std::set_intersection(a.incident.begin() + a.offsets[u],
                          a.incident.begin() + a.offsets[u + 1],
                          a.incident.begin() + a.offsets[v],
                          a.incident.begin() + a.offsets[v + 1],
                          std::back_inserter(star));
    if (std::any_of(star.begin(), star.end(),
                    [&](Id i) { return owner[i] >= 0; })) {
      out.conflicts++;
      continue;
    }
    Vec mid;
    for (int j = 0; j < 3; j++)
      mid[j] = std::midpoint(p[u][j], p[v][j]);
    // Traverse the closed edge ring via the two faces containing the edge.
    std::set<Id> visited, labels;
    Id prev = -1, here = star.front();
    while (here >= 0 && visited.insert(here).second) {
      auto t = data.cells[here];
      Id next = -1;
      for (int j = 0; j < 4; j++)
        if (t[j] != u && t[j] != v && a.adjacent[here][j] != prev)
          next = a.adjacent[here][j];
      prev = here;
      here = next;
    }
    bool good = star.size() >= 3 && here == star.front() &&
                visited.size() == star.size() && !existing.contains(mid);
    for (auto i : star) {
      labels.insert(data.regions[i]);
      if (!good)
        break;
      for (auto endpoint : e) {
        auto t = data.cells[i];
        std::array<Vec, 4> x;
        for (int k = 0; k < 4; k++)
          x[k] = t[k] == endpoint ? mid : p[t[k]];
        try {
          auto q = measure(x[0], x[1], x[2], x[3]);
          good = good && q.ratio >= floor &&
                 std::abs(2 * q.volume / a.volumes[i] - 1) <= 2e-10 &&
                 orient3d(x[0], x[1], x[2], x[3]) > 0;
        } catch (const std::invalid_argument &) {
          good = false;
        }
      }
    }
    if (!good || (interface.contains(e) ? labels != std::set<Id>{10, 20}
                                        : labels.size() != 1)) {
      out.invalid++;
      continue;
    }
    for (auto i : star)
      owner[i] = out.edges.size();
    out.edges.push_back(e);
    out.lengths.push_back(-neg);
    existing.insert(mid);
    out.mesh.points.push_back(mid);
  }
  auto emit = [&](Id i, Tet t) {
    out.mesh.cells.push_back(t);
    out.mesh.regions.push_back(data.regions[i]);
    out.parent.push_back(i);
  };
  for (size_t i = 0; i < data.cells.size(); i++) {
    if (owner[i] < 0) {
      emit(i, data.cells[i]);
      continue;
    }
    auto [u, v] = out.edges[owner[i]];
    for (auto endpoint : {v, u}) {
      auto t = data.cells[i];
      std::replace(t.begin(), t.end(), endpoint, Id(p.size() + owner[i]));
      emit(i, t);
    }
  }
  auto b = analyze(out.mesh);
  // Exterior identity is invariant even when the interior FSI triangulation
  // changes.
  for (size_t i = 0; i < std::max(a.faces.size(), b.faces.size()); i++) {
    bool old_ext = i < a.faces.size() && a.neighbors[i] < 0,
         new_ext = i < b.faces.size() && b.neighbors[i] < 0;
    if (!old_ext && !new_ext)
      break;
    require(old_ext && new_ext && a.faces[i] == b.faces[i] &&
                out.parent[b.owners[i]] == a.owners[i],
            "exterior changed");
  }
  return out;
}
Repair optimize(const Mesh &m, const std::vector<Id> &fixed, double target,
                Id passes, Id max_moves, double volume_floor, double angle) {
  require(target > 0 && target <= 1 && passes >= 1 && passes <= 20 &&
              max_moves > 0 && max_moves <= 100000 && volume_floor > 0 &&
              volume_floor <= 1 && angle >= 0 && angle <= 70,
          "invalid optimization controls");
  auto a = analyze(m, true);
  auto locked = locks(m.points.size(), fixed);
  for (auto f : a.faces)
    for (auto v : f)
      locked[v] = true;
  Repair out{m.points};
  auto &p = out.points;
  auto ratios = a.ratios;
  std::vector<double> angles;
  if (angle > 0)
    for (auto t : m.cells)
      angles.push_back(margin(p, t));
  auto severity = [&](double quality, double degrees) {
    return angle > 0 ? std::min(quality / target, degrees / angle) : quality;
  };
  for (Id pass = 0; pass < passes && out.visited < max_moves; pass++) {
    std::vector<std::pair<double, Id>> order;
    for (size_t u = 0; u < p.size(); u++)
      if (!locked[u]) {
        double low = 1;
        auto first = m.regions[a.incident[a.offsets[u]]];
        for (Id k = a.offsets[u]; k < a.offsets[u + 1]; k++) {
          Id i = a.incident[k];
          if (m.regions[i] != first) {
            low = 1;
            break;
          }
          low = std::min(low, severity(ratios[i], angle > 0 ? angles[i] : 0));
        }
        if (low < (angle > 0 ? 1. : target))
          order.emplace_back(low, u);
      }
    if (order.empty())
      break;
    std::sort(order.begin(), order.end());
    ++out.passes;
    Id start = out.accepted;
    for (auto [priority, u] : order) {
      if (out.visited >= max_moves)
        break;
      out.visited++;
      std::vector<Id> star(a.incident.begin() + a.offsets[u],
                           a.incident.begin() + a.offsets[u + 1]);
      std::vector<double> base, angular;
      std::set<Id> adj;
      Vec weighted{};
      double sum = 0;
      for (auto i : star) {
        base.push_back(ratios[i]);
        if (angle > 0)
          angular.push_back(angles[i]);
        double w = 1 / std::pow(std::max(1e-6, ratios[i]), 2);
        Vec center{};
        for (Id v : m.cells[i])
          if (v != u) {
            adj.insert(v);
            center = center + p[v];
          }
        sum += w;
        weighted = weighted + center * (w / 3);
      }
      std::sort(base.begin(), base.end());
      std::sort(angular.begin(), angular.end());
      if (base[0] >= target && (angle == 0 || angular.front() >= angle))
        continue;
      Vec mean{};
      for (auto i : adj)
        mean = mean + p[i];
      Vec old = p[u], best = old;
      double bestq = severity(base[0], angle > 0 ? angular.front() : 0);
      for (Vec aim : {mean * (1. / adj.size()), weighted * (1 / sum)})
        for (double step : {1., .5, .25, .125}) {
          p[u] = old + (aim - old) * step;
          std::vector<double> trial, degrees;
          for (auto i : star) {
            try {
              auto q = score(p, m.cells[i]);
              if (q.volume < volume_floor * a.volumes[i])
                break;
              if (angle > 0)
                degrees.push_back(margin(p, m.cells[i]));
              trial.push_back(q.ratio);
            } catch (const std::invalid_argument &) {
              break;
            }
          }
          if (trial.size() != base.size())
            continue;
          std::sort(trial.begin(), trial.end());
          std::sort(degrees.begin(), degrees.end());
          double quality =
              severity(trial.front(), angle > 0 ? degrees.front() : 0);
          if (quality > bestq + 1e-12 && dominates(trial, base, 1e-14) &&
              dominates(degrees, angular, 1e-12)) {
            best = p[u];
            bestq = quality;
          }
        }
      p[u] = best;
      if (best != old) {
        for (auto i : star)
          ratios[i] = score(p, m.cells[i]).ratio;
        if (angle > 0)
          for (auto i : star)
            angles[i] = margin(p, m.cells[i]);
        out.accepted++;
      }
    }
    if (out.accepted == start)
      break;
  }
  return out;
}
} // namespace eonmesh
