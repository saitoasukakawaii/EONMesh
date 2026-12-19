#include "eonmesh/optimization.hpp"
#include "optimization_quality.hpp"
#include <span>

namespace eonmesh {
namespace {
using detail::Summary;
struct StarEntry {
  Tet cell;
  Tensor metric;
  detail::Score initial;
  Vec gradient;
};

// Solve M x = b for the three search directions with one Cholesky factor.
// The preconditioner is the mean of the incident SPD cell metrics.
std::array<Vec, 3> directions(Tensor m, std::array<Vec, 3> rhs) {
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j <= i; ++j) {
      double v = m[3 * i + j];
      for (int k = 0; k < j; ++k)
        v -= m[3 * i + k] * m[3 * j + k];
      if (i == j) {
        require(v > 0 && std::isfinite(v), "singular smoothing metric");
        m[3 * i + j] = std::sqrt(v);
      } else
        m[3 * i + j] = v / m[3 * j + j];
    }
  for (auto &v : rhs) {
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < i; ++j)
        v[i] -= m[3 * i + j] * v[j];
      v[i] /= m[3 * i + i];
    }
    for (int i = 2; i >= 0; --i) {
      for (int j = i + 1; j < 3; ++j)
        v[i] -= m[3 * j + i] * v[j];
      v[i] /= m[3 * i + i];
    }
    double length = std::sqrt(norm2(v));
    if (length > 0)
      v = v * (1 / length);
  }
  return rhs;
}

Vec gradient(const Mesh &m, Tet t, const Tensor &metric) {
  const auto &p = m.points;
  const Vec x = p[t[0]], a = p[t[1]], b = p[t[2]], c = p[t[3]];
  const auto n = cross(b - a, c - a);
  const auto h = dot(n, x - a);
  const auto mean = (x + a + b + c) * .25;
  double den = 0;
  for (auto id : t) {
    const auto y = p[id] - mean;
    den += dot(y, detail::product(metric, y));
  }
  require(den > 0 && h != 0, "invalid smoothing star");
  return n * ((2. / 3) / h) - detail::product(metric, x - mean) * (2 / den);
}

// The mesh is a private working copy. Each trial is relative to the same
// starting position and only the best admissible step survives the search.
bool step(Mesh &m, const std::vector<Tensor> &field, Id node,
          std::span<const Id> ids, std::vector<StarEntry> &ring) {
  const Vec start = m.points[node];
  double span2 = std::numeric_limits<double>::infinity();
  Summary before;
  Tensor mean{};
  ring.clear();
  for (auto id : ids) {
    auto t = m.cells[id];
    auto slot = std::find(t.begin(), t.end(), node);
    auto f = outward(t, int(slot - t.begin()));
    Tet local{node, f[0], f[1], f[2]};
    auto M = detail::average(field, local);
    auto q = detail::evaluate(m.points, local, M);
    ring.push_back({local, M, q, gradient(m, local, M)});
    for (int k = 0; k < 9; ++k)
      mean[k] += M[k];
    before.add(q);
    for (Id v : f)
      span2 = std::min(span2, norm2(m.points[v] - start));
  }
  const double inv = 1. / double(ring.size());
  for (auto &value : mean)
    value *= inv;
  Vec weighted{}, average{}, worst{};
  bool found = false;
  for (const auto &e : ring) {
    double ratio = before.metric.low / e.initial.metric;
    double cube = ratio * ratio * ratio;
    weighted = weighted + e.gradient * (cube * cube);
    average = average + e.gradient;
    if (!found && e.initial.metric == before.metric.low) {
      worst = e.gradient;
      found = true;
    }
  }
  Vec best = start;
  double bound = before.metric.low + 1e-9;
  bool have_angles = false;
  for (auto dir : directions(mean, {weighted, worst, average * inv})) {
    double distance = .25 * std::sqrt(span2);
    for (int j = 0; j < 8; ++j, distance *= .5) {
      auto trial = start + dir * distance;
      m.points[node] = trial;
      Summary after;
      bool valid = true;
      for (const auto &e : ring) {
        auto q = detail::evaluate(m.points, e.cell, e.metric);
        if (q.volume6 <= .1 * e.initial.volume6 || q.metric <= bound) {
          valid = false;
          break;
        }
        after.add(q);
      }
      if (!valid || !after.euclidean.preserves(before.euclidean) ||
          !after.metric.preserves(before.metric))
        continue;
      if (!have_angles) {
        m.points[node] = start;
        for (const auto &e : ring)
          before.angles(m, e.cell);
        m.points[node] = trial;
        have_angles = true;
      }
      for (const auto &e : ring)
        after.angles(m, e.cell);
      if (after.angle >= before.angle - 1e-10 &&
          after.below10 <= before.below10) {
        best = trial;
        bound = after.metric.low;
      }
    }
  }
  m.points[node] = best;
  return best != start;
}

Id smooth(Mesh &mesh, const std::vector<Tensor> &field,
          const std::vector<Id> &fixed, double target) {
  const auto audit = analyze(mesh, true);
  std::vector<double> lowest(mesh.points.size(), 2.);
  for (auto t : mesh.cells) {
    double q = detail::score(mesh, field, t).metric;
    for (auto i : t)
      lowest[i] = std::min(lowest[i], q);
  }
  for (auto f : audit.faces)
    for (auto v : f)
      lowest[v] = 2.;
  std::vector<Id> work;
  for (size_t v = 0; v < fixed.size(); ++v)
    if (!fixed[v] && lowest[v] < target)
      work.push_back(static_cast<Id>(v));
  std::stable_sort(work.begin(), work.end(),
                   [&](Id a, Id b) { return lowest[a] < lowest[b]; });
  std::vector<StarEntry> ring;
  Id moves = 0;
  for (auto v : work) {
    auto incident =
        std::span<const Id>(audit.incident)
            .subspan(audit.offsets[v], audit.offsets[v + 1] - audit.offsets[v]);
    moves += step(mesh, field, v, incident, ring);
  }
  return moves;
}
} // namespace

OptimizedMesh optimize_tets(Mesh mesh, const std::vector<Tensor> &field,
                            const std::vector<Id> &locked,
                            const std::vector<Id> &fixed_nodes,
                            OptimizationOptions p) {
  require(p.passes >= 1 && p.passes <= 10 && (p.reconnect || p.smooth) &&
              p.spr.target > 0 && p.spr.target <= 1,
          "invalid optimization options");
  const auto binary = [](Id i) { return i == 0 || i == 1; };
  require(locked.size() == mesh.cells.size() &&
              fixed_nodes.size() == mesh.points.size() &&
              std::all_of(locked.begin(), locked.end(), binary) &&
              std::all_of(fixed_nodes.begin(), fixed_nodes.end(), binary),
          "invalid optimization masks");
  detail::check_field(mesh.points, field);
  auto fixed = fixed_nodes;
  for (size_t i = 0; i < locked.size(); ++i)
    if (locked[i])
      for (auto v : mesh.cells[i]) {
        require(v >= 0 && size_t(v) < fixed.size(), "invalid locked node");
        fixed[v] = 1;
      }
  std::vector<OptimizationStats> history;
  for (Id pass = 0; pass < p.passes; ++pass) {
    OptimizationStats stats;
    if (p.reconnect) {
      auto result = spr_pass(mesh, field, locked, p.spr);
      mesh.cells = std::move(result.cells);
      stats.search = result.stats;
    }
    if (p.smooth)
      stats.moves = smooth(mesh, field, fixed, p.spr.target);
    history.push_back(stats);
    if (!stats.moves && !stats.search.cavities)
      break;
  }
  return {std::move(mesh), std::move(history)};
}
} // namespace eonmesh
