#include "eonmesh/spr.hpp"
#include "tet_quality.hpp"
#include <bitset>
#include <map>
#include <numeric>
#include <set>
#include <tuple>

namespace eonmesh {
namespace {
using Star = std::vector<std::vector<Id>>;
struct Score {
  double volume6, quality, metric;
};

// Compute the metric MR in physical coordinates. Degenerate candidates
// are discarded, while the input mesh has already passed analyze().
Score score(const Mesh &m, const std::vector<Tensor> &field, Tet t) {
  Tensor M{};
  for (auto v : t)
    for (size_t k = 0; k < 9; ++k)
      M[k] += 0.25 * field[v][k];
  auto &p = m.points;
  Vec a = p[t[0]], b = p[t[1]], c = p[t[2]], d = p[t[3]];
  double vol = dot(b - a, cross(c - a, d - a));
  if (vol == 0 || !std::isfinite(vol))
    return {};
  double den = 0, weighted = 0;
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < i; ++j) {
      Vec e = p[t[i]] - p[t[j]];
      den += norm2(e);
      for (int row = 0; row < 3; ++row)
        weighted +=
            e[row] * dot(e, {M[3 * row], M[3 * row + 1], M[3 * row + 2]});
    }
  double determinant =
      dot({M[0], M[1], M[2]}, cross({M[3], M[4], M[5]}, {M[6], M[7], M[8]}));
  double root = std::cbrt(std::abs(vol) / 2);
  double num = 12 * root * root;
  require(determinant > 0 && den > 0 && weighted > 0 &&
              std::isfinite(determinant) && std::isfinite(den) &&
              std::isfinite(weighted) && std::isfinite(num),
          "unresolved SPR metric quality");
  return {vol, num / den, num * std::cbrt(determinant) / weighted};
}

struct Quality {
  double low = 2, sum = 0;
  int under2 = 0, under3 = 0, under4 = 0;
  void add(double q) {
    low = std::min(low, q);
    sum += q;
    under2 += q < .2;
    under3 += q < .3;
    under4 += q < .4;
  }
  bool preserves(const Quality &old) const {
    return low >= old.low - 1e-12 && sum >= old.sum - 1e-12 &&
           under2 <= old.under2 && under3 <= old.under3 && under4 <= old.under4;
  }
};

struct Summary {
  double volume6 = 0, angle = 90;
  int below10 = 0;
  Quality euclidean, metric;
  void add(const Score &s) {
    volume6 += std::abs(s.volume6);
    euclidean.add(s.quality);
    metric.add(s.metric);
  }
  void angles(const Mesh &m, Tet t) {
    double v = detail::margin(m.points, t);
    angle = std::min(angle, v);
    below10 += v < 10;
  }
};

// A ten-vertex cavity has at most 120 distinct faces. Rank triples in
// lexicographic order; the sign is their orientation. This gives the same
// deterministic tie break as the signed base-16 keys in the Python kernel.
constexpr int max_nodes = 10, max_faces = 120;
using Faces = std::array<int, 4>;
using Front = std::array<int, max_faces + 1>;
constexpr int closed = 2;
int key(Face f) {
  auto [a, b, c] = sorted(f);
  auto c2 = [](Id n) { return n * (n - 1) / 2; };
  auto c3 = [](Id n) { return n * (n - 1) * (n - 2) / 6; };
  int k = static_cast<int>(max_faces - c3(max_nodes - a) +
                           c2(max_nodes - a - 1) - c2(max_nodes - b) + c - b);
  return odd(f) ? -k : k;
}
Faces faces(Tet t) {
  return {key(outward(t, 0)), key(outward(t, 1)), key(outward(t, 2)),
          key(outward(t, 3))};
}
using Edges = std::bitset<max_nodes * max_nodes>;
int edge(Id a, Id b) {
  return int(std::min(a, b) * max_nodes + std::max(a, b));
}
struct Candidate {
  Tet local;
  Faces sides;
  Score q;
};
struct Options {
  // At most seven choices for the fourth vertex.
  std::array<int, max_nodes - 3> indices;
  int count = 0;
};

struct Cavity {
  const Mesh &mesh;
  const std::vector<Tensor> &field;
  const Star &star;
  const std::vector<Id> &ids;
  const std::vector<Id> &nodes;
  const Id limit;
  Front shell{};
  Edges interior;
  Summary original;
  std::vector<Candidate> choices;
  std::array<Options, 2 * max_faces + 1> options;
  std::vector<int> chosen;
  std::vector<Tet> best;
  Id states = 0;
  double lower = 0;
  bool have_angles = false;

  Cavity(const Mesh &m, const std::vector<Tensor> &f, const Star &s,
         const std::vector<Id> &patch, const std::vector<Id> &vertices, Id cap)
      : mesh(m), field(f), star(s), ids(patch), nodes(vertices), limit(cap) {}

  Tet global(Tet t) const {
    for (auto &v : t)
      v = nodes[v];
    return t;
  }

  bool initialize() {
    std::array<int, max_nodes * max_nodes> counts{};
    for (auto id : ids) {
      Tet t = mesh.cells[id];
      original.add(score(mesh, field, t));
      for (auto &v : t)
        v = std::lower_bound(nodes.begin(), nodes.end(), v) - nodes.begin();
      for (int j = 0; j < 4; ++j) {
        auto face = outward(t, j);
        int k = key(face), sign = k > 0 ? 1 : -1;
        int &state = shell[std::abs(k)];
        require(state == 0 || state == -sign, "incompatible SPR facets");
        int change = state ? -1 : 1;
        state += sign;
        for (int h = 0; h < 3; ++h) {
          int e = edge(face[h], face[(h + 1) % 3]);
          interior.set(e);
          counts[e] += change;
        }
      }
    }
    int edges = 0;
    std::bitset<max_nodes> surface;
    for (int i = 0; i < int(counts.size()); ++i)
      if (counts[i]) {
        if (counts[i] != 2)
          return false;
        ++edges;
        surface.set(i / max_nodes);
        surface.set(i % max_nodes);
      }
    lower = original.metric.low + 1e-9;
    int nf = int(std::count_if(shell.begin(), shell.end(),
                               [](int x) { return x != 0; }));
    return nf > 0 && int(surface.count()) + nf - edges == 2;
  }

  void enumerate() {
    const Id n = static_cast<Id>(nodes.size());
    for (Id a = 0; a < n - 3; ++a)
      for (Id b = a + 1; b < n - 2; ++b)
        for (Id c = b + 1; c < n - 1; ++c)
          for (Id d = c + 1; d < n; ++d) {
            Tet t{a, b, c, d};
            auto s = score(mesh, field, global(t));
            if (s.metric <= lower ||
                s.quality < original.euclidean.low - 1e-12 ||
                std::abs(s.volume6) >= original.volume6)
              continue;
            if (s.volume6 < 0)
              std::swap(t[0], t[1]);
            choices.push_back({t, faces(t), s});
          }
    if (choices.size() < ids.size())
      return;
    std::stable_sort(
        choices.begin(), choices.end(),
        [](const auto &a, const auto &b) { return a.q.metric > b.q.metric; });
    for (int i = 0; i < int(choices.size()); ++i) {
      const auto &sides = choices[i].sides;
      if (std::any_of(sides.begin(), sides.end(),
                      [&](int k) { return shell[std::abs(k)] * k < 0; }))
        continue;
      for (auto k : sides) {
        auto &opts = options[k + max_faces];
        opts.indices[opts.count++] = i;
      }
    }
    visit(shell, 1.0 + 1e-8);
  }

  bool admit() {
    Summary updated;
    std::bitset<max_nodes> used;
    Edges checked = interior;
    for (auto i : chosen) {
      const auto &trial = choices[i];
      updated.add(trial.q);
      for (auto u : trial.local) {
        used.set(u);
        for (auto v : trial.local)
          if (u < v && !checked.test(edge(u, v))) {
            // An introduced edge cannot already exist in the outside mesh.
            auto &a = star[nodes[u]];
            auto &b = star[nodes[v]];
            for (auto id : a)
              if (std::find(b.begin(), b.end(), id) != b.end())
                return false;
            checked.set(edge(u, v));
          }
      }
    }
    if (used.count() != nodes.size() ||
        !updated.euclidean.preserves(original.euclidean) ||
        !updated.metric.preserves(original.metric) ||
        std::abs(updated.volume6 - original.volume6) > 1e-11 * original.volume6)
      return false;
    if (!have_angles) {
      for (auto id : ids)
        original.angles(mesh, mesh.cells[id]);
      have_angles = true;
    }
    for (auto i : chosen)
      updated.angles(mesh, global(choices[i].local));
    return updated.angle >= original.angle - 1e-10 &&
           updated.below10 <= original.below10;
  }

  void visit(const Front &front, double minimum) {
    if (states >= limit || minimum <= lower)
      return;
    int key = 0, degree = max_nodes;
    size_t remaining = 0;
    for (int f = 1; f <= max_faces; ++f)
      if (front[f] && front[f] != closed) {
        ++remaining;
        int k = f * front[f], count = options[k + max_faces].count;
        if (count < degree || (count == degree && k < key)) {
          degree = count;
          key = k;
        }
      }
    if (remaining > 4 * (ids.size() - chosen.size()))
      return;
    ++states;
    if (!remaining) {
      if (chosen.size() == ids.size() && admit()) {
        best.clear();
        for (auto i : chosen)
          best.push_back(global(choices[i].local));
        lower = minimum;
      }
      return;
    }
    auto &opts = options[key + max_faces];
    for (int j = 0; j < opts.count; ++j) {
      int index = opts.indices[j];
      const auto &item = choices[index];
      if (states >= limit || item.q.metric <= lower)
        break;
      Front next = front;
      bool ok = true;
      for (auto k : item.sides) {
        int &s = next[std::abs(k)];
        if (s == closed || k * s < 0) {
          ok = false;
          break;
        }
        s = s ? closed : (k > 0 ? -1 : 1);
      }
      if (!ok)
        continue;
      chosen.push_back(index);
      visit(next, std::min(minimum, item.q.metric));
      chosen.pop_back();
    }
  }
};

// Accepted patches are disjoint in cell IDs, so adjacency among untouched
// cells stays valid. Update vertex incidence for outside-edge tests.
Id replace(std::vector<Tet> &cells, Star &star, const std::vector<Id> &ids,
           const std::vector<Tet> &proposal) {
  std::vector<Id> changed;
  std::vector<bool> common(proposal.size());
  for (Id id : ids) {
    auto key = sorted(cells[id]);
    auto it = std::find_if(proposal.begin(), proposal.end(),
                           [&](auto t) { return sorted(t) == key; });
    if (it == proposal.end())
      changed.push_back(id);
    else
      common[it - proposal.begin()] = true;
  }
  size_t offset = 0;
  for (size_t j = 0; j < proposal.size(); ++j)
    if (!common[j]) {
      Id id = changed.at(offset++);
      for (Id v : cells[id])
        std::erase(star[v], id);
      for (Id v : proposal[j])
        star[v].push_back(id);
      cells[id] = proposal[j];
    }
  require(offset == changed.size(), "invalid SPR replacement size");
  return static_cast<Id>(offset);
}

void verify_boundary(const Mesh &m, const Audit &a, const Audit &b) {
  require(a.faces.size() == b.faces.size(), "SPR changed boundary size");
  for (size_t i = 0; i < a.faces.size(); ++i) {
    require(sorted(a.faces[i]) == sorted(b.faces[i]) &&
                odd(a.faces[i]) == odd(b.faces[i]) &&
                m.regions[a.owners[i]] == m.regions[b.owners[i]] &&
                (a.neighbors[i] < 0
                     ? b.neighbors[i] < 0
                     : b.neighbors[i] >= 0 && m.regions[a.neighbors[i]] ==
                                                  m.regions[b.neighbors[i]]),
            "SPR changed oriented boundary");
  }
}

struct Sweep {
  Mesh mesh;
  const std::vector<Tensor> &field;
  SprOptions options;
  SprStats stats;
  Audit topology;
  Star star;
  std::vector<double> q;
  std::vector<Id> blocked;

  Sweep(const Mesh &m, const std::vector<Tensor> &f,
        const std::vector<Id> &skip, SprOptions p)
      : mesh(m), field(f), options(p), topology(analyze(m, true)),
        star(m.points.size()), q(m.cells.size()), blocked(skip) {
    for (size_t i = 0; i < star.size(); ++i)
      star[i].assign(topology.incident.begin() + topology.offsets[i],
                     topology.incident.begin() + topology.offsets[i + 1]);
  }

  void grow(Id seed) {
    ++stats.seeds;
    std::set<Id> patch{seed}, fringe,
        nodes(mesh.cells[seed].begin(), mesh.cells[seed].end());
    auto neighbors = [&](Id id) {
      for (auto v : topology.adjacent[id])
        if (v >= 0 && !blocked[v] && !patch.contains(v) &&
            mesh.regions[v] == mesh.regions[seed])
          fringe.insert(v);
    };
    neighbors(seed);
    while (!fringe.empty() && Id(nodes.size()) < options.max_vertices) {
      // Most exposed vertex, then lowest sum of incident qualities, then ID.
      std::map<Id, std::pair<int, double>> exposure;
      for (auto id : fringe)
        for (auto v : mesh.cells[id])
          if (!nodes.contains(v)) {
            auto &e = exposure[v];
            --e.first;
            e.second += q[id];
          }
      require(!exposure.empty(), "invalid SPR fringe");
      auto next = std::min_element(
          exposure.begin(), exposure.end(),
          [](auto &a, auto &b) { return a.second < b.second; });
      nodes.insert(next->first);
      while (true) {
        auto it = std::find_if(fringe.begin(), fringe.end(), [&](Id id) {
          auto &t = mesh.cells[id];
          return std::all_of(t.begin(), t.end(),
                             [&](Id v) { return nodes.contains(v); });
        });
        if (it == fringe.end())
          break;
        Id id = *it;
        fringe.erase(it);
        patch.insert(id);
        neighbors(id);
      }
      if (nodes.size() < 6 || patch.size() < 4)
        continue;
      std::vector<Id> ids(patch.begin(), patch.end()),
          vertices(nodes.begin(), nodes.end());
      Cavity cavity(mesh, field, star, ids, vertices, options.max_states);
      ++stats.searches;
      if (!cavity.initialize())
        continue;
      cavity.enumerate();
      stats.states += cavity.states;
      stats.limited += cavity.states == options.max_states;
      if (cavity.best.empty())
        continue;
      auto count = replace(mesh.cells, star, ids, cavity.best);
      for (auto id : ids)
        blocked[id] = 1;
      ++stats.cavities;
      stats.replaced += count;
      stats.over_four += count > 4;
      return;
    }
  }

  SprResult run() {
    std::vector<Id> seeds;
    for (size_t i = 0; i < q.size(); ++i)
      if (!blocked[i]) {
        q[i] = score(mesh, field, mesh.cells[i]).metric;
        if (q[i] < options.target)
          seeds.push_back(static_cast<Id>(i));
      }
    std::stable_sort(seeds.begin(), seeds.end(),
                     [&](Id a, Id b) { return q[a] < q[b]; });
    if (Id(seeds.size()) > options.max_seeds)
      seeds.resize(options.max_seeds);
    for (auto seed : seeds)
      if (!blocked[seed])
        grow(seed);
    if (stats.cavities)
      verify_boundary(mesh, topology, analyze(mesh));
    return {std::move(mesh.cells), stats};
  }
};
} // namespace

SprResult spr_pass(const Mesh &m, const std::vector<Tensor> &field,
                   const std::vector<Id> &locked, SprOptions p) {
  require(p.max_seeds >= 1 && p.max_seeds <= 100000 && p.max_vertices >= 6 &&
              p.max_vertices <= max_nodes && p.max_states >= 1 &&
              p.max_states <= 10000 && p.target > 0 && p.target <= 1,
          "invalid SPR options");
  require(locked.size() == m.cells.size() &&
              std::all_of(locked.begin(), locked.end(),
                          [](auto k) { return k == 0 || k == 1; }),
          "invalid SPR lock mask");
  detail::check_field(m.points, field);
  return Sweep(m, field, locked, p).run();
}
} // namespace eonmesh
