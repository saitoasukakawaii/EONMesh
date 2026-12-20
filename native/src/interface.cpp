#include "eonmesh/interface.hpp"
#include "optimization_quality.hpp"

#include <numeric>
#include <set>

namespace eonmesh {
namespace {
using IDs = std::vector<Id>;
struct Column {
  IDs nodes, incident, faces;
  std::vector<Vec> samples, shortlist;
  Id rank = -1;
  bool free = false;
  Id at(Id j) const { return nodes[std::min(size_t(j), nodes.size() - 1)]; }
};
struct Group {
  double low = 1, metric = 1, angle = 90, sum = 0, msum = 0, deficit = 0;
  int additional = 0, bad = 0, under5 = 0, under10 = 0, metric_bad = 0;
  void add(detail::Score s, double margin, double target) {
    low = std::min(low, s.quality);
    metric = std::min(metric, s.metric);
    angle = std::min(angle, margin);
    sum += s.quality;
    msum += s.metric;
    bad += s.quality < target;
    under5 += margin < 5;
    under10 += margin < 10;
    metric_bad += s.metric < target;
    auto gap = std::max(0., 1. - s.quality / target);
    deficit += gap * gap;
  }
};
struct Local {
  Group wall, core, solid;
  double tri = 1, tri_sum = 0;
  bool valid = true;
  double merit() const {
    return -wall.bad - .14 * wall.under5 - .04 * wall.under10 -
           .6 * wall.deficit + .4 * wall.low + .5 * wall.metric +
           .03 * wall.angle + .2 * wall.sum + .15 * wall.msum +
           1.05 * (core.sum + core.msum) + .55 * (solid.sum + solid.msum) +
           .65 * tri_sum;
  }
};
struct Patch {
  IDs cells, faces;
};
void unique(IDs &v) {
  std::sort(v.begin(), v.end());
  v.erase(std::unique(v.begin(), v.end()), v.end());
}

// Every edit is a translation of a full column or a new pulling
// triangulation on a connected union of incident triangular bands.
class Solver {
  Mesh &m;
  const std::vector<Tensor> &field;
  const ColumnLayout &l;
  InterfaceOptions opt;
  InterfaceResult &result;
  IDs &order;
  std::vector<Column> col;
  IDs owner;
  std::vector<Vec> reference;
  std::vector<Face> shells;
  std::vector<bool> interface;
  std::vector<double> volumes, initial;
  Local floor;
  std::set<IDs> joints;

  Patch patch(const IDs &group) const {
    Patch a;
    for (auto i : group) {
      auto &c = col[i];
      a.cells.insert(a.cells.end(), c.incident.begin(), c.incident.end());
      a.faces.insert(a.faces.end(), c.faces.begin(), c.faces.end());
    }
    unique(a.cells);
    unique(a.faces);
    return a;
  }

  Local evaluate(const Patch &a) const {
    Local s;
    for (auto i : a.cells) {
      auto t = m.cells[i];
      auto q = detail::score(m, field, t);
      if (!(q.volume6 > .15 * volumes[i])) {
        s.valid = false;
        return s;
      }
      auto &g = l.layer[i] > 0 ? s.wall : (l.layer[i] < 0 ? s.solid : s.core);
      g.add(q, detail::margin(m.points, t), opt.target);
      g.additional += q.quality < opt.target && initial[i] >= opt.target;
    }
    for (auto i : a.faces) {
      auto f = shells[i];
      auto u = m.points[f[1]] - m.points[f[0]],
           v = m.points[f[2]] - m.points[f[0]];
      auto normal = cross(u, v);
      if (dot(normal, cross(reference[f[1]] - reference[f[0]],
                            reference[f[2]] - reference[f[0]])) <= 0) {
        s.valid = false;
        return s;
      }
      if (interface[i])
        continue;
      double q = 2 * std::sqrt(3. * norm2(normal)) /
                 (norm2(u) + norm2(v) + norm2(u - v));
      s.tri = std::min(s.tri, q);
      s.tri_sum += q;
    }
    return s;
  }

  bool accept(const Local &a, const Local &b) const {
    if (!a.valid)
      return false;
    // Without CAD mobility later sweeps cannot redistribute shape loss.
    if (!opt.max_slide && (a.wall.sum < b.wall.sum - 1.e-12 ||
                           a.wall.msum < b.wall.msum - 1.e-12))
      return false;
    auto check = [](const Group &u, const Group &v, const Group &lim) {
      return u.low >= lim.low - 1e-12 && u.metric >= lim.metric - 1e-12 &&
             u.angle >= lim.angle - 1.e-9 && u.additional <= v.additional &&
             u.bad <= v.bad && u.under5 <= v.under5 && u.under10 <= v.under10 &&
             u.metric_bad <= v.metric_bad;
    };
    return check(a.wall, b.wall, floor.wall) &&
           check(a.core, b.core, floor.core) &&
           check(a.solid, b.solid, floor.solid) && a.tri >= floor.tri - 1e-12;
  }

  // The advancing vertex of a Tet4 stays in its slot. Other corners
  // contribute their top or bottom station according to the common rank.
  void rebuild(const Patch &a) {
    for (auto i : a.cells)
      if (l.layer[i] > 0) {
        Id root = owner[i], h = l.layer[i];
        for (auto &v : m.cells[i]) {
          Id r = l.root[v];
          if (r != root)
            v = col[r].at(h - (col[r].rank > col[root].rank));
        }
      }
  }

  void arrange(const IDs &group, const IDs &ranks, const Patch &a) {
    for (size_t k = 0; k < group.size(); ++k)
      col[group[k]].rank = ranks[k];
    rebuild(a);
  }

  void translate(Id i, Vec point) {
    for (auto j : col[i].nodes)
      m.points[j] = j == i ? point : reference[j] + (point - reference[i]);
  }

  bool slide(Id i) {
    auto &c = col[i];
    if (c.samples.empty())
      return false;
    auto a = patch({i});
    auto base = evaluate(a);
    if (!base.wall.bad && !base.wall.under5 && base.wall.low > .36)
      return false;
    std::vector<std::pair<double, Vec>> choices;
    auto best = base.merit() + 1e-10;
    Vec keep = m.points[i], selected = keep;
    for (auto p : c.samples) {
      translate(i, p);
      auto s = evaluate(a);
      if (opt.joint && s.valid)
        choices.emplace_back(-s.merit(), p);
      if (accept(s, base) && s.merit() > best) {
        best = s.merit();
        selected = p;
      }
    }
    translate(i, selected);
    std::sort(choices.begin(), choices.end());
    c.shortlist.clear();
    for (auto &entry : choices)
      if (entry.second != selected && c.shortlist.size() < 8)
        c.shortlist.push_back(entry.second);
    return selected != keep;
  }

  // One bounded coupled search after single-column sweeps. Two moves
  // rejected separately can be feasible on the union of the two stars.
  void coupled() {
    std::set<std::pair<Id, Id>> edges;
    for (size_t k = 0; k < m.cells.size(); ++k) {
      if (l.layer[k] <= 0 ||
          detail::score(m, field, m.cells[k]).quality >= opt.target)
        continue;
      for (auto v : m.cells[k])
        for (auto w : m.cells[k]) {
          Id i = l.root[v], j = l.root[w];
          if (i < j && !col[i].shortlist.empty() && !col[j].shortlist.empty())
            edges.emplace(i, j);
        }
    }
    for (auto [i, j] : edges) {
      auto a = patch({i, j});
      auto base = evaluate(a);
      if (!base.wall.bad)
        continue;
      Vec x = m.points[i], y = m.points[j], bx = x, by = y;
      bool swap = false;
      double best = base.merit() + 1e-10;
      for (bool flip : {false, true}) {
        if (flip) {
          std::swap(col[i].rank, col[j].rank);
          rebuild(a);
        }
        for (auto u : col[i].shortlist) {
          translate(i, u);
          for (auto v : col[j].shortlist) {
            translate(j, v);
            auto s = evaluate(a);
            if (accept(s, base) && s.wall.bad < base.wall.bad &&
                s.merit() > best) {
              best = s.merit();
              bx = u;
              by = v;
              swap = flip;
            }
          }
        }
      }
      translate(i, bx);
      translate(j, by);
      result.slides += (bx != x) + (by != y);
      if (!swap) {
        std::swap(col[i].rank, col[j].rank);
        rebuild(a);
      } else {
        std::swap(order[col[i].rank], order[col[j].rank]);
        ++result.cavities;
      }
    }
  }

  bool joint(const IDs &group) {
    auto a = patch(group);
    auto base = evaluate(a);
    if (!base.wall.bad && !base.wall.under5)
      return false;
    IDs origin;
    for (auto i : group)
      origin.push_back(col[i].rank);
    auto ranks = origin, chosen = origin;
    std::sort(ranks.begin(), ranks.end());
    double best = base.merit() + 1e-10;
    do {
      if (ranks == origin)
        continue;
      arrange(group, ranks, a);
      auto s = evaluate(a);
      if (accept(s, base) && s.merit() > best) {
        best = s.merit();
        chosen = ranks;
      }
    } while (std::next_permutation(ranks.begin(), ranks.end()));
    arrange(group, chosen, a);
    for (auto i : group)
      order[col[i].rank] = i;
    return chosen != origin;
  }

  // A locally constant SPD metric defines a paraboloid over this star.
  // The integral of its piecewise-linear lift over each admissible filling
  // is affine in an extra weight on one vertex. Sweep the lower envelope
  // of those lines. The common factor 1/24 cancels for all triangulations.
  struct Lift {
    Id rank;
    double energy = 0, slope = 0;
  };
  bool exude(Id i) {
    auto a = patch({i});
    auto base = evaluate(a);
    if (!base.wall.bad && !base.wall.under5)
      return false;
    auto &c = col[i];
    Id original = c.rank;
    std::set<Id> cuts{original};
    double length2 = std::numeric_limits<double>::infinity();
    const auto &metric = field[i];
    for (auto id : a.cells)
      if (l.layer[id] > 0)
        for (auto v : m.cells[id]) {
          auto r = l.root[v];
          if (r == i || col[r].rank < 0)
            continue;
          auto rank = col[r].rank;
          cuts.insert(rank - (rank > original));
          cuts.insert(rank + (rank < original));
          auto d = m.points[r] - m.points[i];
          length2 = std::min(length2, dot(d, detail::product(metric, d)));
        }
    if (cuts.size() < 2)
      return false;
    auto apply = [&](Id rank) {
      c.rank = rank;
      if (rank != original) {
        Id dir = rank > original ? 1 : -1;
        for (Id j = original + dir; j != rank + dir; j += dir)
          col[order[j]].rank = j - dir;
      }
      rebuild(a);
      for (Id k = std::min(rank, original); k <= std::max(rank, original); ++k)
        col[order[k]].rank = k;
    };
    double best = base.merit() + 1e-10, increment = 0;
    Id chosen = original, weighted = -1;
    for (auto node : c.nodes) {
      std::vector<Lift> lifts;
      std::vector<Local> qualities;
      for (auto rank : cuts) {
        apply(rank);
        auto s = evaluate(a);
        if (!s.valid)
          continue;
        Lift line{rank};
        for (auto id : a.cells)
          if (l.layer[id] > 0) {
            auto t = m.cells[id];
            double vol = detail::score(m, field, t).volume6;
            for (auto v : t) {
              auto d = m.points[v] - m.points[i];
              line.energy += vol * (dot(d, detail::product(metric, d)) -
                                    result.weights[v]);
              if (v == node)
                line.slope += vol;
            }
          }
        lifts.push_back(line);
        qualities.push_back(s);
      }
      double cap = opt.weight_limit * length2 - result.weights[node];
      for (size_t j = 0; j < lifts.size(); ++j) {
        auto line = lifts[j];
        auto &s = qualities[j];
        if (line.rank == original || !accept(s, base) || s.merit() <= best)
          continue;
        double lower = 0, upper = cap;
        for (auto other : lifts) {
          double d = line.slope - other.slope, b = line.energy - other.energy;
          if (d > 0)
            lower = std::max(lower, b / d);
          else if (d < 0)
            upper = std::min(upper, b / d);
          else if (b > 0)
            upper = -1;
        }
        if (upper > lower + 1.e-10 * length2 && lower > 1e-12 * length2) {
          best = s.merit();
          chosen = line.rank;
          weighted = node;
          increment = (lower + upper) * .5;
        }
      }
    }
    apply(chosen);
    if (chosen == original)
      return false;
    if (chosen < original)
      std::rotate(order.begin() + chosen, order.begin() + original,
                  order.begin() + original + 1);
    else
      std::rotate(order.begin() + original, order.begin() + original + 1,
                  order.begin() + chosen + 1);
    for (Id j = std::min(original, chosen); j <= std::max(original, chosen);
         ++j)
      col[order[j]].rank = j;
    result.weights[weighted] += increment;
    return true;
  }

public:
  Solver(InterfaceResult &out, const std::vector<Tensor> &tensors,
         const ColumnLayout &layout, InterfaceOptions options)
      : m(out.mesh), field(tensors), l(layout), opt(options), result(out),
        order(out.order), col(m.points.size()), owner(m.cells.size(), -1),
        reference(m.points) {}

  void run(const IDs &ids, const std::vector<Vec> &targets) {
    size_t n = m.points.size();
    require(l.root.size() == n && l.station.size() == n &&
                l.layer.size() == m.cells.size() &&
                ids.size() == targets.size(),
            "invalid interface arrays");
    auto audit = analyze(m);
    initial = audit.ratios;
    volumes = audit.volumes;
    for (auto &v : volumes)
      v *= 6.;
    std::vector<bool> wall(n), edge(n);
    for (size_t j = 0; j < audit.faces.size(); ++j)
      for (auto v : audit.faces[j])
        (audit.neighbors[j] < 0 ? edge : wall)[v] = true;
    for (size_t j = 0; j < n; ++j) {
      Id r = l.root[j], s = l.station[j];
      require((r == -1 && s == -1 && !wall[j]) ||
                  (r >= 0 && size_t(r) < n && wall[r] && s >= 0 &&
                   ((s == 0) == (size_t(r) == j)) && (!wall[j] || s == 0)),
              "invalid root or station");
      if (r >= 0)
        col[r].nodes.push_back(-1);
    }
    for (size_t j = 0; j < n; ++j)
      if (l.root[j] >= 0) {
        auto &nodes = col[l.root[j]].nodes;
        require(size_t(l.station[j]) < nodes.size() && nodes[l.station[j]] < 0,
                "duplicate or invalid station");
        nodes[l.station[j]] = Id(j);
      }
    for (size_t j = 0; j < order.size(); ++j) {
      auto i = order[j];
      require(i >= 0 && size_t(i) < n && col[i].nodes.size() >= 2 &&
                  col[i].rank < 0,
              "invalid initial column order");
      col[i].rank = Id(j);
    }
    for (auto &c : col)
      require(c.nodes.size() < 2 || c.rank >= 0, "missing column rank");
    for (auto i : l.work) {
      require(i >= 0 && size_t(i) < n && col[i].rank >= 0 && !col[i].free,
              "invalid interface worklist");
      col[i].free = true;
      for (auto v : col[i].nodes)
        require(!edge[v], "port column is locked");
    }
    for (size_t j = 0; j < ids.size(); ++j) {
      auto i = ids[j];
      require(i >= 0 && size_t(i) < n && col[i].free && finite(targets[j]) &&
                  norm2(targets[j] - m.points[i]) <=
                      opt.max_slide * opt.max_slide * (1 + 1e-12),
              "invalid CAD proposal");
      col[i].samples.push_back(targets[j]);
    }
    for (size_t k = 0; k < audit.faces.size(); ++k)
      if (audit.neighbors[k] >= 0) {
        auto f = audit.faces[k];
        IDs free;
        for (auto v : f)
          if (col[v].free)
            free.push_back(v);
        std::sort(free.begin(), free.end());
        if (free.size() >= 2)
          joints.insert(free);
        for (auto i : free)
          col[i].faces.push_back(Id(shells.size()));
        shells.push_back(f);
        interface.push_back(true);
        for (Id h = 1;; ++h) {
          bool advancing = false;
          Face s = f;
          for (auto &r : s) {
            advancing |= size_t(h) < col[r].nodes.size();
            r = col[r].at(h);
          }
          if (!advancing)
            break;
          for (auto i : free)
            col[i].faces.push_back(Id(shells.size()));
          shells.push_back(s);
          interface.push_back(false);
        }
      }
    for (size_t k = 0; k < m.cells.size(); ++k) {
      auto t = m.cells[k];
      Id h = l.layer[k];
      require((h == -1 && m.regions[k] == 20) || (h >= 0 && m.regions[k] == 10),
              "invalid layer domain");
      for (int j = 0; j < 4; ++j) {
        auto v = t[j], r = l.root[v];
        if (h > 0) {
          require(r >= 0, "missing band root");
          for (int b = 0; b < j; ++b)
            if (l.root[t[b]] == r) {
              require(owner[k] < 0 &&
                          std::max(l.station[t[b]], l.station[v]) == h &&
                          std::min(l.station[t[b]], l.station[v]) == h - 1,
                      "invalid advancing edge");
              owner[k] = r;
            }
        }
        if (r >= 0 && col[r].free)
          col[r].incident.push_back(Id(k));
      }
      if (h > 0) {
        require(owner[k] >= 0, "missing advancing edge");
        for (auto v : t) {
          Id r = l.root[v];
          require(r == owner[k] ||
                      v == col[r].at(h - (col[r].rank > col[owner[k]].rank)),
                  "order mismatch");
        }
      }
    }
    Patch all;
    all.cells.resize(m.cells.size());
    all.faces.resize(shells.size());
    std::iota(all.cells.begin(), all.cells.end(), 0);
    std::iota(all.faces.begin(), all.faces.end(), 0);
    floor = evaluate(all);
    result.weights.assign(n, 0);
    for (Id j = 0; j < opt.passes; ++j) {
      Id changed = 0;
      for (auto i : l.work)
        if (slide(i)) {
          ++result.slides;
          ++changed;
        }
      if (opt.weight_limit > 0)
        for (auto i : l.work)
          if (exude(i)) {
            ++result.exudations;
            ++changed;
          }
      if (opt.joint)
        for (auto &group : joints)
          if (joint(group)) {
            ++result.cavities;
            ++changed;
          }
      if (!changed)
        break;
    }
    if (opt.joint && !ids.empty())
      coupled();
    auto after = analyze(m);
    require(audit.faces.size() == after.faces.size(), "changed interface size");
    for (size_t i = 0; i < audit.faces.size(); ++i)
      require(sorted(audit.faces[i]) == sorted(after.faces[i]) &&
                  odd(audit.faces[i]) == odd(after.faces[i]) &&
                  (audit.neighbors[i] < 0) == (after.neighbors[i] < 0) &&
                  m.regions[audit.owners[i]] == m.regions[after.owners[i]],
              "changed protected surface");
  }
};
} // namespace

InterfaceResult refine_interface(Mesh input, const std::vector<Tensor> &field,
                                 const ColumnLayout &layout,
                                 std::vector<Id> order,
                                 const std::vector<Id> &roots,
                                 const std::vector<Vec> &proposals,
                                 InterfaceOptions options) {
  require(options.target > 0 && options.target <= 1 && options.passes >= 1 &&
              options.passes <= 8 && options.weight_limit >= 0 &&
              options.weight_limit <= 1 && options.max_slide >= 0 &&
              std::isfinite(options.max_slide),
          "invalid interface settings");
  detail::check_field(input.points, field);
  InterfaceResult result;
  result.mesh = std::move(input);
  result.order = std::move(order);
  Solver(result, field, layout, options).run(roots, proposals);
  return result;
}
} // namespace eonmesh
