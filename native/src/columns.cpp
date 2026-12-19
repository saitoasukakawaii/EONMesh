#include "eonmesh/optimization.hpp"
#include "optimization_quality.hpp"
#include <set>

namespace eonmesh {
namespace {
using Points = std::vector<Vec>;
using Field = std::vector<Tensor>;

struct Range {
  double low = std::numeric_limits<double>::infinity(), sum = 0;
  Id n = 0, below = 0;
  void add(double x, double threshold = 0) {
    low = std::min(low, x);
    sum += x;
    ++n;
    below += x < threshold;
  }
  double mean() const { return n ? sum / static_cast<double>(n) : 0.; }
};
struct Group {
  Range euclidean, metric, angle;
  Id under5 = 0;
  double penalty = 0;
  void add(const detail::Score &s, double degrees, double target) {
    euclidean.add(s.quality, target);
    metric.add(s.metric, target);
    angle.add(degrees, 10.);
    under5 += degrees < 5;
    auto deficit = std::max(0., 1. - s.quality / target);
    auto angle_loss = std::max(0., 1. - degrees / 5.);
    penalty += deficit * deficit + .25 * angle_loss * angle_loss;
  }
};
struct Assessment {
  Group wall, core;
  Range triangles;
  double merit() const {
    double result = -double(wall.euclidean.below) + .28 * wall.euclidean.low +
                    .2 * wall.euclidean.mean() + .1 * wall.metric.low +
                    .25 * wall.angle.low / 20;
    if (triangles.n)
      result += .1 * triangles.low + .1 * triangles.mean();
    return result;
  }
};

bool acceptable(const Assessment &trial, const Assessment &base,
                const Assessment &floor) {
  bool win = trial.wall.euclidean.below < base.wall.euclidean.below;
  auto group_ok = [&](const Group &a, const Group &b, const Group &limits,
                      bool wall) {
    if (!b.euclidean.n)
      return true;
    auto keep = [&](const Range &u, const Range &v, const Range &limit) {
      return u.low >= std::max(limit.low, .97 * v.low) - 1e-12 &&
             u.mean() >= v.mean() - 1e-12 - (win ? .001 : 0.) &&
             (!wall || u.below <= v.below);
    };
    return keep(a.euclidean, b.euclidean, limits.euclidean) &&
           keep(a.metric, b.metric, limits.metric) &&
           a.angle.low >=
               std::max(limits.angle.low, .97 * b.angle.low) - 1e-9 &&
           a.angle.below <= b.angle.below && a.under5 <= b.under5;
  };
  if (!group_ok(trial.wall, base.wall, floor.wall, true) ||
      !group_ok(trial.core, base.core, floor.core, false))
    return false;
  return !base.triangles.n ||
         (trial.triangles.low >=
              std::max(floor.triangles.low, .98 * base.triangles.low) - 1e-12 &&
          trial.triangles.mean() >=
              base.triangles.mean() - 1e-12 - (win ? .002 : 0.));
}

// Small local tradeoffs are allowed only if both fluid groups preserve
// their global quality bounds and the triangle quality does not regress.
bool preserves(const Assessment &result, const Assessment &original) {
  auto keep = [](const Range &a, const Range &b) {
    return a.low >= b.low - 1e-11 && a.mean() >= b.mean() - 1e-11;
  };
  auto group = [&](const Group &a, const Group &b) {
    return keep(a.euclidean, b.euclidean) && keep(a.metric, b.metric) &&
           a.euclidean.below <= b.euclidean.below &&
           a.angle.low >= b.angle.low - 1e-9 &&
           a.angle.below <= b.angle.below && a.under5 <= b.under5;
  };
  return group(result.wall, original.wall) &&
         group(result.core, original.core) &&
         keep(result.triangles, original.triangles);
}

// During sliver repair prioritize threshold crossings in the incident
// band. Use the post-relaxation minima as hard limits for all candidates.
// Only a reduction in the defect counts can spend local quality headroom.
bool rescue(const Assessment &trial, const Assessment &base,
            const Assessment &limit) {
  const auto &a = trial.wall, &b = base.wall;
  if (a.euclidean.below > b.euclidean.below || a.angle.below > b.angle.below ||
      a.under5 > b.under5)
    return false;
  bool fewer = a.euclidean.below < b.euclidean.below || a.under5 < b.under5 ||
               a.angle.below < b.angle.below;
  if (!fewer)
    return acceptable(trial, base, limit);
  auto safe = [](const Group &u, const Group &v, const Group &min) {
    return !v.angle.n ||
           (u.angle.low >= min.angle.low - 1e-10 &&
            u.angle.below <= v.angle.below && u.under5 <= v.under5 &&
            u.euclidean.below <= v.euclidean.below &&
            u.euclidean.low >= min.euclidean.low - 1e-12 &&
            u.metric.low >= min.metric.low - 1e-12 &&
            u.euclidean.mean() >= v.euclidean.mean() - .004 &&
            u.metric.mean() >= v.metric.mean() - .004);
  };
  return safe(a, b, limit.wall) && safe(trial.core, base.core, limit.core) &&
         (!base.triangles.n ||
          (trial.triangles.low >= limit.triangles.low - 1e-12 &&
           trial.triangles.mean() >= base.triangles.mean() - .002));
}

double objective(const Assessment &s, bool slivers) {
  if (!slivers)
    return s.merit();
  return -double(s.wall.euclidean.below) - .25 * double(s.wall.under5) -
         .1 * double(s.wall.angle.below) - .2 * s.wall.penalty +
         .01 * s.merit();
}

double triangle(const Points &p, Face f) {
  Vec a = p[f[1]] - p[f[0]], b = p[f[2]] - p[f[0]];
  return 2 * std::sqrt(3.) * std::sqrt(norm2(cross(a, b))) /
         (norm2(a) + norm2(b) + norm2(a - b));
}

struct Column {
  std::vector<Id> nodes, wall, core, faces;
  Id rank = -1;
  Id at(Id level) const {
    return nodes[std::min(size_t(level), nodes.size() - 1)];
  }
  bool active(Id level) const { return size_t(level) < nodes.size(); }
};

// A single permutation is shared by every level. Nonadvancing corners
// stay at their last station in a transition triangle.
class Columns {
  Mesh &mesh;
  const Field &field;
  const ColumnLayout &layout;
  const ColumnOptions options;
  Points reference;
  std::vector<Column> cols;
  std::vector<Id> owner, order;
  std::vector<Face> shells;
  Assessment floor;

  void initialize() {
    const size_t n = mesh.points.size();
    const auto &root = layout.root;
    const auto &level = layout.station;
    require(layout.layer.size() == mesh.cells.size() && root.size() == n &&
                level.size() == n,
            "invalid column array sizes");
    const auto audit = analyze(mesh);
    std::vector<bool> boundary(n), interface(n), requested(n);
    for (size_t k = 0; k < audit.faces.size(); ++k)
      for (auto v : audit.faces[k]) {
        if (audit.neighbors[k] < 0)
          boundary[v] = true;
        else
          interface[v] = true;
      }
    // Size each column from the number of assigned nodes before indexing by
    // station. Even a malformed, very large station must not cause allocation.
    for (size_t j = 0; j < n; ++j) {
      Id r = root[j];
      require((r == -1 && level[j] == -1) ||
                  (r >= 0 && size_t(r) < n && interface[r] && level[j] >= 0 &&
                   ((level[j] == 0) == (size_t(r) == j))),
              "invalid column node");
      require(!interface[j] || r == Id(j), "missing interface root");
      if (r >= 0)
        cols[r].nodes.push_back(-1);
    }
    for (size_t j = 0; j < n; ++j)
      if (root[j] >= 0) {
        auto &nodes = cols[root[j]].nodes;
        require(size_t(level[j]) < nodes.size() && nodes[level[j]] == -1,
                "invalid column station");
        nodes[level[j]] = Id(j);
      }
    for (size_t i = 0; i < n; ++i)
      if (cols[i].active(1)) {
        cols[i].rank = Id(order.size());
        order.push_back(Id(i));
      }
    require(!order.empty(), "empty layer columns");
    for (auto r : layout.work) {
      require(r >= 0 && size_t(r) < n && cols[r].active(1) && !requested[r],
              "invalid column work list");
      for (auto v : cols[r].nodes)
        require(!boundary[v], "cannot move port columns");
      requested[r] = true;
    }

    // Recover the advancing shell triangles directly from the FSI topology.
    // Every advancing corner owns exactly one Tet4 in each shell band.
    std::set<Tet> expected;
    for (size_t k = 0; k < audit.faces.size(); ++k)
      if (audit.neighbors[k] >= 0) {
        auto f = audit.faces[k];
        for (Id h = 1;; ++h) {
          Face shell{};
          bool advancing = false;
          for (int j = 0; j < 3; ++j) {
            auto r = f[j];
            shell[j] = cols[r].at(h);
            if (cols[r].active(h)) {
              advancing = true;
              Tet t{cols[r].at(h - 1), cols[r].at(h), 0, 0};
              for (int off = 1; off <= 2; ++off) {
                auto v = f[(j + off) % 3];
                t[off + 1] = cols[v].at(h - (v > r));
              }
              require(expected.size() < mesh.cells.size() &&
                          expected.insert(sorted(t)).second,
                      "duplicate layer template");
            }
          }
          if (!advancing)
            break;
          for (auto r : f)
            if (requested[r])
              cols[r].faces.push_back(Id(shells.size()));
          shells.push_back(shell);
        }
      }
    for (size_t id = 0; id < mesh.cells.size(); ++id) {
      auto t = mesh.cells[id];
      Id h = layout.layer[id];
      require((h == -1 && mesh.regions[id] == 20) ||
                  (h >= 0 && mesh.regions[id] == 10),
              "incompatible column domain");
      for (auto v : t)
        if (root[v] >= 0) {
          if (h < 0)
            require(level[v] == 0, "solid touches layer node");
          if (h == 0)
            require(cols[root[v]].nodes.back() == v, "invalid core contact");
        }
      if (h < 0)
        continue;
      if (h > 0) {
        require(expected.erase(sorted(t)) == 1, "invalid layer template");
        for (int i = 0; i < 4; ++i)
          for (int j = 0; j < i; ++j)
            if (root[t[i]] == root[t[j]]) {
              require(std::max(level[t[i]], level[t[j]]) == h,
                      "wrong layer ID");
              owner[id] = root[t[i]];
            }
        require(owner[id] >= 0, "no advancing column");
      }
      for (int j = 0; j < 4; ++j) {
        Id r = root[t[j]];
        if (r < 0 || !requested[r])
          continue;
        auto &cells = h > 0 ? cols[r].wall : cols[r].core;
        if (cells.empty() || cells.back() != Id(id))
          cells.push_back(Id(id));
      }
    }
    require(expected.empty(), "missing layer cells");
    for (auto i : layout.work)
      require(!cols[i].wall.empty() && !cols[i].faces.empty(),
              "inactive work item");
  }

  Assessment global() const {
    Assessment out;
    for (size_t i = 0; i < mesh.cells.size(); ++i)
      if (layout.layer[i] >= 0) {
        Tet t = mesh.cells[i];
        auto &group = layout.layer[i] > 0 ? out.wall : out.core;
        group.add(detail::score(mesh, field, t), detail::margin(mesh.points, t),
                  options.target);
      }
    for (auto f : shells)
      out.triangles.add(triangle(mesh.points, f));
    return out;
  }

  // Evaluate the same incident cells for every candidate. Baseline volumes
  // are captured before editing, so a successful step cannot collapse a cell.
  bool assess(const Column &column, bool motion, Assessment &out,
              std::vector<double> &volumes, bool initial = false) const {
    size_t pos = 0;
    auto add = [&](const auto &ids, Group &group) {
      for (auto id : ids) {
        auto t = mesh.cells[id];
        auto q = detail::score(mesh, field, t);
        if (initial)
          volumes.push_back(q.volume6);
        else if (q.volume6 <= .1 * volumes[pos++])
          return false;
        group.add(q, detail::margin(mesh.points, t), options.target);
      }
      return true;
    };
    if (!add(column.wall, out.wall))
      return false;
    if (motion) {
      if (!add(column.core, out.core))
        return false;
      for (auto j : column.faces)
        out.triangles.add(triangle(mesh.points, shells[j]));
    }
    return true;
  }

  bool reorder(Id root, bool slivers = false) {
    auto &column = cols[root];
    std::set<Id> neighbors;
    for (auto id : column.wall)
      for (auto node : mesh.cells[id]) {
        Id v = layout.root[node];
        if (v != root && cols[v].rank >= 0)
          neighbors.insert(cols[v].rank);
      }
    if (neighbors.empty())
      return false;

    // A cut at k inserts this column just before the old rank k. Only
    // incident rows are touched. Restore the best cut after trying all.
    auto apply = [&](Id cut) {
      for (auto id : column.wall) {
        auto h = layout.layer[id], advancing = owner[id];
        auto &t = mesh.cells[id];
        for (auto &v : t) {
          Id r = layout.root[v];
          if (r == advancing || (advancing != root && r != root))
            continue;
          bool lower =
              r == root ? cut <= cols[advancing].rank : cols[r].rank < cut;
          v = cols[r].at(h - !lower);
        }
      }
    };
    std::vector<double> volumes;
    Assessment base;
    assess(column, false, base, volumes, true);
    if (slivers && !base.wall.euclidean.below && !base.wall.under5)
      return false;
    double best = objective(base, slivers);
    Id chosen = column.rank;
    neighbors.insert(*neighbors.rbegin() + 1);
    for (Id cut : neighbors) {
      apply(cut);
      Assessment candidate;
      if (assess(column, false, candidate, volumes) &&
          (slivers ? rescue(candidate, base, floor)
                   : acceptable(candidate, base, floor)) &&
          objective(candidate, slivers) > best) {
        best = objective(candidate, slivers);
        chosen = cut;
      }
    }
    if (best <= objective(base, slivers) + 1e-11)
      chosen = column.rank;
    apply(chosen);
    if (chosen == column.rank)
      return false;
    Id start = column.rank, end = chosen - (chosen > start);
    if (end > start)
      std::rotate(order.begin() + start, order.begin() + start + 1,
                  order.begin() + end + 1);
    else
      std::rotate(order.begin() + end, order.begin() + start,
                  order.begin() + start + 1);
    for (Id j = std::min(start, end); j <= std::max(start, end); ++j)
      cols[order[j]].rank = j;
    return true;
  }

  bool relax(Id root, Id sweep, bool slivers = false) {
    auto &column = cols[root];
    const auto &nodes = column.nodes;
    const Vec anchor = reference[root];
    auto unit = [](Vec x) {
      double len = std::sqrt(norm2(x));
      require(len > 0 && std::isfinite(len), "invalid column direction");
      return x * (1. / len);
    };
    Vec normal = unit(reference[nodes.back()] - anchor);
    Vec axis = unit(mesh.points[nodes.back()] - anchor);
    auto least =
        std::min_element(normal.begin(), normal.end(), [](double a, double b) {
          return std::abs(a) < std::abs(b);
        });
    Vec basis{};
    basis[least - normal.begin()] = 1;
    Vec u = unit(cross(normal, basis)), v = cross(normal, u);
    Vec tangent = axis * (1. / dot(axis, normal)) - normal;
    double limit = std::tan(options.max_tilt_deg * std::numbers::pi / 180.);
    double step = std::ldexp(limit, -int(sweep));
    std::vector<Vec> keep;
    std::vector<double> length;
    for (auto node : nodes) {
      keep.push_back(mesh.points[node]);
      length.push_back(std::sqrt(norm2(reference[node] - anchor)));
    }
    Assessment base;
    std::vector<double> volumes;
    assess(column, true, base, volumes, true);
    if (slivers && !base.wall.euclidean.below && !base.wall.under5)
      return false;
    auto score = [&](const Assessment &s) { return objective(s, slivers); };
    double best = score(base);
    Vec selected{};
    auto apply = [&](Vec direction) {
      for (size_t j = 1; j < nodes.size(); ++j)
        mesh.points[nodes[j]] = anchor + direction * length[j];
    };
    // Concentrate the extra search on deficient cells. Rotate a fine
    // stencil between sweeps to reach narrow descent cones near the tilt cap.
    int count = slivers ? 32 : 12;
    for (auto radius : {step, .25 * step})
      for (int k = 0; k < count; ++k) {
        double angle = slivers ? (k + .5 * (sweep % 2)) * std::numbers::pi / 16
                               : k * std::numbers::pi / 6;
        auto delta =
            tangent + (u * std::cos(angle) + v * std::sin(angle)) * radius;
        delta = delta * (limit / std::max(limit, std::sqrt(norm2(delta))));
        auto direction = unit(normal + delta);
        apply(direction);
        Assessment candidate;
        if (assess(column, true, candidate, volumes) &&
            (slivers ? rescue(candidate, base, floor)
                     : acceptable(candidate, base, floor)) &&
            score(candidate) > best) {
          best = score(candidate);
          selected = direction;
        }
      }
    if (best > score(base) + 1e-11) {
      apply(selected);
      return true;
    }
    for (size_t j = 1; j < nodes.size(); ++j)
      mesh.points[nodes[j]] = keep[j];
    return false;
  }

public:
  Columns(Mesh &m, const Field &f, const ColumnLayout &l, ColumnOptions p)
      : mesh(m), field(f), layout(l), options(p), reference(m.points),
        cols(m.points.size()), owner(m.cells.size(), -1) {
    initialize();
    floor = global();
  }

  ColumnResult run() {
    const auto original = mesh.cells;
    const auto original_order = order;
    std::vector<ColumnStats> history;
    for (Id pass = 0; pass < options.passes; ++pass) {
      ColumnStats s;
      for (Id i : layout.work) {
        if (options.reconnect)
          s.insertions += reorder(i);
        if (options.max_tilt_deg > 0)
          s.moves += relax(i, pass);
      }
      history.push_back(s);
      if (!s.moves && !s.insertions)
        break;
    }
    if (options.sliver_passes) {
      auto checkpoint = mesh.points;
      auto saved_cells = mesh.cells;
      auto saved_order = order;
      auto start = global();
      auto initial = floor;
      floor = start;
      auto previous = history.size();
      for (Id pass = 0; pass < options.sliver_passes; ++pass) {
        ColumnStats s;
        for (auto i : layout.work) {
          if (options.reconnect)
            s.insertions += reorder(i, true);
          s.moves += relax(i, pass, true);
        }
        history.push_back(s);
        if (!s.moves && !s.insertions)
          break;
      }
      floor = initial;
      if (!preserves(global(), initial)) {
        mesh.cells = std::move(saved_cells);
        order = std::move(saved_order);
        mesh.points = std::move(checkpoint);
        history.resize(previous);
      }
    }
    if (!preserves(global(), floor)) {
      mesh.points = std::move(reference);
      mesh.cells = original;
      order = original_order;
      history.clear();
    }
    analyze(mesh);
    return {std::move(mesh), std::move(order), std::move(history)};
  }
};
} // namespace

ColumnResult optimize_columns(Mesh m, const std::vector<Tensor> &metric,
                              const ColumnLayout &layout, ColumnOptions p) {
  require(p.passes >= 1 && p.passes <= 10 && p.target > 0 && p.target <= 1 &&
              p.max_tilt_deg >= 0 && p.max_tilt_deg <= 12 &&
              (p.reconnect || p.max_tilt_deg > 0) && p.sliver_passes >= 0 &&
              p.sliver_passes <= 8 &&
              (!p.sliver_passes || p.max_tilt_deg > 0) &&
              layout.work.size() <= 100000,
          "invalid column optimization options");
  detail::check_field(m.points, metric);
  return Columns(m, metric, layout, p).run();
}
} // namespace eonmesh
