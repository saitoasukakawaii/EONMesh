#include "eonmesh/distributed.hpp"
#include "eonmesh/adapt.hpp"
#include "eonmesh/editor.hpp"
#include "eonmesh/geometry.hpp"
#include "eonmesh/transfer.hpp"
#include <bit>
#include <climits>
#include <deque>
#include <numeric>
#include <set>
#include <type_traits>

namespace eonmesh::distributed {
namespace {
struct World {
  MPI_Comm comm;
  int rank, size;
  explicit World(MPI_Comm c) : comm(c) {
    MPI_Comm_rank(c, &rank);
    MPI_Comm_size(c, &size);
  }
  void check(bool valid, const char *msg) const {
    int local = valid, ok = 0;
    MPI_Allreduce(&local, &ok, 1, MPI_INT, MPI_MIN, comm);
    require(ok, msg);
  }
  Id reduce(Id value, MPI_Op op = MPI_SUM) const {
    Id out;
    MPI_Allreduce(&value, &out, 1, MPI_INT64_T, op, comm);
    return out;
  }
  double peak(double x) const {
    double out;
    MPI_Allreduce(&x, &out, 1, MPI_DOUBLE, MPI_MAX, comm);
    return out;
  }
  int bucket(Id x) const {
    uint64_t z = uint64_t(x) + 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return int((z ^ (z >> 31)) % size);
  }
  template <class T> using Queue = std::vector<std::vector<T>>;
  // Exchange fixed-size records, guarding MPI's int byte counts collectively.
  template <class T> std::vector<T> route(Queue<T> &q) const {
    static_assert(std::is_trivially_copyable_v<T>);
    std::vector<int> send(size), recv(size), in(size), out(size);
    size_t n = 0, m = 0;
    for (auto &v : q)
      n += v.size();
    check(n <= INT_MAX / sizeof(T), "MPI send exceeds byte budget");
    std::vector<T> flat;
    flat.reserve(n);
    for (int i = 0; i < size; i++) {
      out[i] = int(flat.size() * sizeof(T));
      send[i] = int(q[i].size() * sizeof(T));
      flat.insert(flat.end(), q[i].begin(), q[i].end());
    }
    q.clear();
    MPI_Alltoall(send.data(), 1, MPI_INT, recv.data(), 1, MPI_INT, comm);
    for (int count : recv)
      m += count;
    check(m <= INT_MAX, "MPI receive exceeds byte budget");
    for (int i = 1; i < size; i++)
      in[i] = in[i - 1] + recv[i - 1];
    std::vector<T> result(m / sizeof(T));
    MPI_Alltoallv(flat.data(), send.data(), out.data(), MPI_BYTE, result.data(),
                  recv.data(), in.data(), MPI_BYTE, comm);
    return result;
  }
};
Metrics metrics(const Cell &c) {
  return measure(c.xyz[0], c.xyz[1], c.xyz[2], c.xyz[3]);
}
struct Vertex {
  Id id;
  Vec x;
  int rank;
};
struct Owner {
  Id id;
  int rank;
};
struct Side {
  Face key;
  Id id, pos, region, tag;
  int rank, slot;
  bool parity;
  double average;
};
struct Reply {
  Id pos;
  int slot;
  Neighbor other;
};

void directory(const World &w, const Shard &local, Topology &result) {
  World::Queue<Id> cells(w.size);
  std::map<Id, Vec> vertices;
  bool ok = true;
  for (auto &c : local) {
    auto t = sorted(c.nodes);
    ok &= c.id >= 0 && c.region > 0 && t[0] >= 0 &&
          std::adjacent_find(t.begin(), t.end()) == t.end() && c.cost > 0 &&
          std::isfinite(c.cost) && std::isfinite(c.average);
    cells[w.bucket(c.id)].push_back(c.id);
    for (int i = 0; i < 4; i++) {
      auto [it, fresh] = vertices.emplace(c.nodes[i], c.xyz[i]);
      ok &= finite(c.xyz[i]) && (fresh || it->second == c.xyz[i]) &&
            c.tags[i] >= 0;
    }
    try {
      metrics(c);
    } catch (const std::invalid_argument &) {
      ok = false;
    }
  }
  w.check(ok, "invalid local Tet4, duplicate vertex coordinates or payload");
  auto ids = w.route(cells);
  std::sort(ids.begin(), ids.end());
  result.cells = w.reduce(ids.size());
  w.check(result.cells > 0 &&
              std::adjacent_find(ids.begin(), ids.end()) == ids.end(),
          "empty mesh or duplicate global cell ID");
  World::Queue<Vertex> requests(w.size);
  for (auto &[i, x] : vertices)
    requests[w.bucket(i)].push_back({i, x, w.rank});
  auto copies = w.route(requests);
  std::map<Id, Vertex> owner;
  for (auto v : copies) {
    auto [it, first] = owner.emplace(v.id, v);
    if (!first) {
      ok &= it->second.x == v.x;
      it->second.rank = std::min(it->second.rank, v.rank);
    }
  }
  w.check(ok, "inconsistent shared vertex coordinate");
  result.nodes = w.reduce(owner.size());
  // The inverse directory catches coincident coordinates assigned different
  // global IDs, including a proposed midpoint that already exists elsewhere.
  World::Queue<Vec> points(w.size);
  for (auto &[id, v] : owner) {
    uint64_t hash = 0;
    for (double x : v.x)
      hash = hash * 0x9e3779b97f4a7c15ULL +
             std::bit_cast<uint64_t>(x == 0. ? 0. : x);
    points[w.bucket(std::bit_cast<Id>(hash))].push_back(v.x);
  }
  auto unique = w.route(points);
  std::sort(unique.begin(), unique.end());
  w.check(std::adjacent_find(unique.begin(), unique.end()) == unique.end(),
          "coincident distributed point IDs");
  World::Queue<Owner> replies(w.size);
  for (auto v : copies)
    replies[v.rank].push_back({v.id, owner.at(v.id).rank});
  for (auto v : w.route(replies))
    result.node_owner.emplace(v.id, v.rank);
}
} // namespace
Topology topology(MPI_Comm comm, const Shard &local) {
  World w(comm);
  Topology result;
  directory(w, local, result);
  result.faces.resize(local.size());
  World::Queue<Side> q(w.size);
  for (size_t i = 0; i < local.size(); i++) {
    auto &c = local[i];
    for (int j = 0; j < 4; j++) {
      auto f = outward(c.nodes, j);
      auto key = sorted(f);
      q[w.bucket(key[1])].push_back({key, c.id, Id(i), c.region, c.tags[j],
                                     w.rank, j, odd(f), c.average});
    }
  }
  auto all = w.route(q);
  std::sort(all.begin(), all.end(),
            [](auto &a, auto &b) { return a.key < b.key; });
  World::Queue<Reply> answers(w.size);
  auto pair = [&](const Side &a, const Side &b) {
    answers[a.rank].push_back(
        {a.pos, a.slot, {b.id, b.region, b.rank, b.average}});
  };
  Id outside = 0, interface = 0;
  bool ok = true;
  for (size_t i = 0; i < all.size();) {
    size_t j = i + 1;
    while (j < all.size() && all[j].key == all[i].key)
      ++j;
    auto &a = all[i];
    if (j == i + 1) {
      outside++;
      ok &= a.tag > 0;
    } else if (j == i + 2) {
      auto &b = all[i + 1];
      ok &= a.parity != b.parity && a.tag == 0 && b.tag == 0;
      interface += a.region != b.region;
      pair(a, b);
      pair(b, a);
    } else
      ok = false;
    i = j;
  }
  w.check(ok, "nonmanifold, unoriented or mistagged distributed face");
  for (auto r : w.route(answers))
    result.faces[r.pos][r.slot] = r.other;
  result.exterior = w.reduce(outside);
  result.interfaces = w.reduce(interface);
  return result;
}

std::map<Id, Vec> synchronize(MPI_Comm comm, const Topology &topo,
                              const std::map<Id, Vec> &owned) {
  World w(comm);
  World::Queue<Owner> requests(w.size);
  bool ok = true;
  for (auto [id, rank] : topo.node_owner) {
    if (rank < 0 || rank >= w.size) {
      ok = false;
      continue;
    }
    requests[rank].push_back({id, w.rank});
  }
  for (auto &[id, x] : owned) {
    auto it = topo.node_owner.find(id);
    ok &= it != topo.node_owner.end() && it->second == w.rank && finite(x);
  }
  w.check(ok, "invalid or non-owner nodal field");
  World::Queue<Vertex> replies(w.size);
  for (auto v : w.route(requests)) {
    auto it = owned.find(v.id);
    if (it == owned.end())
      ok = false;
    else
      replies[v.rank].push_back({v.id, it->second, w.rank});
  }
  w.check(ok, "missing owner field");
  std::map<Id, Vec> result;
  for (auto v : w.route(replies))
    result.emplace(v.id, v.x);
  return result;
}

namespace {
struct Link {
  Id index;
  Edge other;
};
bool closed(const std::vector<Edge> &edges) {
  std::map<Id, std::set<Id>> graph;
  for (auto [u, v] : edges) {
    if (!graph[u].insert(v).second)
      return false;
    graph[v].insert(u);
  }
  if (graph.size() < 3)
    return false;
  for (auto &[v, g] : graph)
    if (g.size() != 2)
      return false;
  std::set<Id> seen;
  std::vector<Id> stack{graph.begin()->first};
  while (!stack.empty()) {
    auto v = stack.back();
    stack.pop_back();
    if (seen.insert(v).second)
      for (auto u : graph[v])
        stack.push_back(u);
  }
  return seen.size() == graph.size();
}
} // namespace
Adapted refine(MPI_Comm comm, const Shard &local, std::vector<Edge> edges,
               double floor) {
  World w(comm);
  auto before = topology(comm, local);
  Id count = edges.size();
  MPI_Bcast(&count, 1, MPI_INT64_T, 0, comm);
  MPI_Bcast(&floor, 1, MPI_DOUBLE, 0, comm);
  require(count > 0 && count <= 100000 && floor >= 0 && floor <= 1,
          "invalid batch");
  edges.resize(count);
  MPI_Bcast(edges.data(), int(count * sizeof(Edge)), MPI_BYTE, 0, comm);
  std::map<Edge, Id> index;
  for (Id i = 0; i < count; i++) {
    auto e = sorted(edges[i]);
    require(e[0] >= 0 && e[0] != e[1] && index.emplace(e, i).second,
            "invalid or repeated split edge");
  }
  World::Queue<Link> links(w.size);
  Id maxid = -1, maxnode = -1, n = 0;
  std::vector<Id> selected(local.size(), -1);
  bool ok = true;
  for (size_t i = 0; i < local.size(); i++) {
    auto &c = local[i];
    maxid = std::max(maxid, c.id);
    for (int j = 0; j < 4; j++) {
      maxnode = std::max(maxnode, c.nodes[j]);
      for (int k = 0; k < j; k++) {
        auto it = index.find(sorted(Edge{c.nodes[j], c.nodes[k]}));
        if (it == index.end())
          continue;
        if (selected[i] >= 0)
          ok = false;
        selected[i] = it->second;
        ++n;
        Edge other{};
        int l = 0;
        for (int h = 0; h < 4; h++)
          if (h != j && h != k)
            other[l++] = c.nodes[h];
        links[w.bucket(it->second)].push_back({it->second, other});
      }
    }
  }
  w.check(ok, "overlapping edge stars");
  std::map<Id, std::vector<Edge>> rings;
  for (auto r : w.route(links))
    rings[r.index].push_back(r.other);
  for (Id i = 0; i < count; i++)
    if (w.bucket(i) == w.rank)
      ok &= closed(rings[i]);
  w.check(ok, "missing, open or pinched edge star");
  Id high = w.reduce(maxid, MPI_MAX), top = w.reduce(maxnode, MPI_MAX),
     extra = w.reduce(n);
  require(top <= INT64_MAX - count && high <= INT64_MAX - extra,
          "global ID overflow");
  Id offset = 0;
  MPI_Exscan(&n, &offset, 1, MPI_INT64_T, MPI_SUM, comm);
  if (w.rank == 0)
    offset = 0;
  Adapted out;
  for (Id i = 0; i < count; i++)
    out.midpoints.push_back(top + 1 + i);
  for (size_t i = 0; i < local.size(); i++) {
    auto &c = local[i];
    auto split = selected[i];
    if (split < 0) {
      out.local.push_back(c);
      continue;
    }
    auto [u, v] = edges[split];
    auto j = std::find(c.nodes.begin(), c.nodes.end(), u) - c.nodes.begin();
    auto k = std::find(c.nodes.begin(), c.nodes.end(), v) - c.nodes.begin();
    Vec mid;
    for (int h = 0; h < 3; h++)
      mid[h] = std::midpoint(c.xyz[j][h], c.xyz[k][h]);
    for (int side = 0; side < 2; side++) {
      Cell child = c;
      auto replace = side ? j : k;
      child.parent = c.id;
      if (side)
        child.id = high + (++offset);
      child.nodes[replace] = out.midpoints[split];
      child.xyz[replace] = mid;
      // Opposite the retained endpoint lies the new sibling face.
      child.tags[side ? k : j] = 0;
      try {
        auto score = metrics(child);
        auto &x = child.xyz;
        ok &= score.ratio >= floor &&
              std::abs(2 * score.volume / metrics(c).volume - 1) < 2e-10 &&
              orient3d(x[0], x[1], x[2], x[3]) > 0;
      } catch (const std::invalid_argument &) {
        ok = false;
      }
      out.local.push_back(child);
    }
  }
  w.check(ok, "distributed split rejected by local quality or volume");
  auto after = topology(comm, out.local);
  require(after.nodes == before.nodes + count &&
              after.cells == before.cells + extra &&
              after.exterior == before.exterior,
          "distributed split changed exterior or coverage");
  return out;
}

Balance rebalance(MPI_Comm comm, const Shard &local) {
  World w(comm);
  auto before = topology(comm, local);
  long double cost = 0;
  for (auto &c : local)
    cost += c.cost;
  long double prefix = 0, total = 0;
  MPI_Exscan(&cost, &prefix, 1, MPI_LONG_DOUBLE, MPI_SUM, comm);
  if (w.rank == 0)
    prefix = 0;
  MPI_Allreduce(&cost, &total, 1, MPI_LONG_DOUBLE, MPI_SUM, comm);
  require(std::isfinite(double(total)) && total > 0, "invalid total cost");
  World::Queue<Cell> send(w.size);
  Id moved = 0;
  for (auto &c : local) {
    int dest =
        std::clamp(int((prefix + c.cost / 2) / total * w.size), 0, w.size - 1);
    prefix += c.cost;
    send[dest].push_back(c);
    moved += dest != w.rank;
  }
  auto candidate = w.route(send);
  long double next = 0;
  for (auto &c : candidate)
    next += c.cost;
  auto peak = w.peak(double(cost)), trial = w.peak(double(next));
  if (trial >= peak)
    return {local, peak, peak, 0};
  auto after = topology(comm, candidate);
  require(after.cells == before.cells && after.nodes == before.nodes &&
              after.interfaces == before.interfaces &&
              after.exterior == before.exterior,
          "migration changed topology");
  return {std::move(candidate), peak, trial, w.reduce(moved)};
}

namespace {
struct Located {
  Cell cell;
  int rank;
};
bool has(Tet t, Id v) { return std::find(t.begin(), t.end(), v) != t.end(); }

// Copy an entire endpoint star for collapse, including unchanged neighbours
// needed by the link test. Flips require only the incident cells.
bool selected(const Cell &c, Request q) {
  auto [u, v, a, b] = q.nodes;
  bool left = has(c.nodes, u), right = has(c.nodes, v);
  switch (q.op) {
  case Operation::collapse:
    return left || right;
  case Operation::smooth:
    return left;
  case Operation::flip23:
    return left && right && has(c.nodes, a);
  default:
    return left && right;
  }
}

Edge patch(std::vector<Located> &input, Request q, Id high,
           World::Queue<Cell> &result) {
  std::sort(input.begin(), input.end(),
            [](auto &a, auto &b) { return a.cell.id < b.cell.id; });
  Mesh m;
  std::map<Id, Id> index;
  std::vector<Id> global;
  std::map<Face, Id> tags;
  auto &first = input.front().cell;
  for (auto &l : input) {
    auto &c = l.cell;
    require(c.region == first.region && c.anatomy == first.anatomy,
            "protected material or anatomy boundary");
    Tet t{};
    for (int j = 0; j < 4; j++) {
      auto [it, inserted] = index.emplace(c.nodes[j], global.size());
      if (inserted) {
        global.push_back(c.nodes[j]);
        m.points.push_back(c.xyz[j]);
      }
      t[j] = it->second;
      if (c.tags[j])
        tags.emplace(sorted(outward(c.nodes, j)), c.tags[j]);
    }
    m.cells.push_back(t);
    m.regions.push_back(c.region);
  }
  auto at = [&](int j) {
    auto i = index.find(q.nodes[j]);
    require(i != index.end(), "missing requested node");
    return i->second;
  };
  Snapshot snap;
  Edge diagonal{-1, -1};
  if (q.op == Operation::smooth) {
    std::vector<Id> fixed;
    for (Id j = 0; j < Id(global.size()); ++j)
      if (j != at(0))
        fixed.push_back(j);
    auto move = optimize(m, fixed, 1., 1, 1, .05);
    require(move.accepted == 1, "no improving interior move");
    snap.mesh = std::move(m);
    snap.mesh.points = std::move(move.points);
    snap.point_ids.resize(global.size());
    std::iota(snap.point_ids.begin(), snap.point_ids.end(), 0);
  } else {
    Editor editor(std::move(m));
    switch (q.op) {
    case Operation::collapse:
      editor.collapse(at(0), at(1), q.floor);
      break;
    case Operation::flip23: {
      editor.flip23({at(0), at(1), at(2)}, q.floor, q.improve);
      int j = 0;
      for (auto id : global)
        if (id != q.nodes[0] && id != q.nodes[1] && id != q.nodes[2])
          diagonal.at(j++) = id;
      break;
    }
    case Operation::flip32:
      editor.flip32(at(0), at(1), q.floor, q.improve);
      break;
    case Operation::flip44:
      editor.flip44(at(0), at(1), at(2), at(3), q.floor);
      diagonal = {q.nodes[2], q.nodes[3]};
      break;
    default:
      throw std::invalid_argument("unknown edit");
    }
    snap = editor.snapshot();
  }
  auto &next = snap.mesh;
  auto audit = analyze(next);
  std::vector<Located> old;
  for (auto &l : input)
    if (q.op != Operation::collapse || has(l.cell.nodes, q.nodes[1]))
      old.push_back(l);
  std::vector<Cell> changed;
  std::vector<Id> i, j;
  Field overlap, av, bv, field;
  for (auto &l : old) {
    av.push_back(metrics(l.cell).volume);
    field.push_back(l.cell.average);
  }
  for (size_t k = 0; k < next.cells.size(); ++k) {
    if (q.op == Operation::collapse &&
        size_t(snap.cell_ids[k]) < input.size()) {
      auto &l = input[snap.cell_ids[k]];
      result[l.rank].push_back(l.cell);
      continue;
    }
    size_t pos = changed.size();
    auto c = old[pos % old.size()].cell;
    if (q.op != Operation::smooth) {
      require(high < INT64_MAX, "cell ID overflow");
      c.id = ++high;
      c.parent = -1; // many-to-many transfer
    }
    for (int h = 0; h < 4; h++) {
      Id v = next.cells[k][h];
      c.nodes[h] = global[snap.point_ids[v]];
      c.xyz[h] = next.points[v];
    }
    for (int h = 0; h < 4; h++) {
      auto key = sorted(outward(c.nodes, h));
      c.tags[h] = tags.contains(key) ? tags.at(key) : 0;
    }
    require(audit.ratios[k] >= q.floor, "quality floor");
    bv.push_back(audit.volumes[k]);
    for (size_t s = 0; s < old.size(); ++s) {
      double volume = intersection_volume(old[s].cell.xyz, c.xyz);
      if (volume > 0) {
        i.push_back(s);
        j.push_back(pos);
        overlap.push_back(volume);
      }
    }
    changed.push_back(c);
  }
  auto values =
      remap(i, j, overlap, av, bv, std::vector<Id>(av.size(), first.region),
            std::vector<Id>(bv.size(), first.region), field, 1, 1e-9);
  for (size_t k = 0; k < changed.size(); ++k) {
    changed[k].average = values[k];
    result[old[k % old.size()].rank].push_back(changed[k]);
  }
  return diagonal;
}
} // namespace

Shard edit(MPI_Comm comm, const Shard &local, Request q) {
  World w(comm);
  auto before = topology(comm, local);
  MPI_Bcast(&q, sizeof(q), MPI_BYTE, 0, comm);
  require(q.floor >= 0 && q.floor <= 1, "invalid quality floor");
  World::Queue<Located> requests(w.size);
  Shard out;
  Id high = -1;
  for (auto &c : local) {
    high = std::max(high, c.id);
    if (selected(c, q))
      requests[0].push_back({c, w.rank});
    else
      out.push_back(c);
  }
  high = w.reduce(high, MPI_MAX);
  Id count = w.reduce(requests[0].size());
  require(count > 0 && count <= 256, "empty or oversized cavity");
  auto input = w.route(requests);
  World::Queue<Cell> result(w.size);
  Edge diagonal{-1, -1};
  bool ok = true;
  if (!w.rank)
    try {
      diagonal = patch(input, q, high, result);
    } catch (const std::exception &) {
      ok = false;
    }
  w.check(ok, "cavity rejected by topology, quality or transfer");
  MPI_Bcast(diagonal.data(), 2, MPI_INT64_T, 0, comm);
  if (diagonal[0] >= 0)
    for (auto &c : local)
      ok &= !(has(c.nodes, diagonal[0]) && has(c.nodes, diagonal[1]));
  w.check(ok, "replacement diagonal already exists");
  for (auto &c : w.route(result))
    out.push_back(c);
  auto after = topology(comm, out);
  require(before.exterior == after.exterior &&
              before.interfaces == after.interfaces &&
              after.nodes == before.nodes - (q.op == Operation::collapse),
          "protected topology changed");
  return out;
}

Partition partition(MPI_Comm comm, const Shard &local, double imbalance) {
  World w(comm);
  MPI_Bcast(&imbalance, 1, MPI_DOUBLE, 0, comm);
  auto topo = topology(comm, local);
  require(topo.cells <= 1000000 && imbalance >= 1. && std::isfinite(imbalance),
          "invalid graph size or tolerance");
  struct Record {
    Id id;
    Tet adjacent;
    double cost;
    int rank;
  };
  World::Queue<Record> graph(w.size);
  Id cut = 0;
  double cost = 0;
  for (size_t i = 0; i < local.size(); ++i) {
    Record r{local[i].id, {}, local[i].cost, w.rank};
    cost += r.cost;
    for (int j = 0; j < 4; j++) {
      auto &f = topo.faces[i][j];
      r.adjacent[j] = f.cell;
      if (f.rank >= 0 && f.rank != w.rank && r.id < f.cell)
        ++cut;
    }
    graph[0].push_back(r);
  }
  cut = w.reduce(cut);
  double peak = w.peak(cost), total;
  MPI_Allreduce(&cost, &total, 1, MPI_DOUBLE, MPI_SUM, comm);
  require(std::isfinite(total), "weight overflow");
  auto rows = w.route(graph);
  struct Move {
    Id id;
    int rank;
  };
  World::Queue<Move> moves(w.size);
  if (!w.rank) {
    // A deterministic BFS order on the face dual, then weighted quantiles.
    std::map<Id, size_t> unvisited;
    for (size_t i = 0; i < rows.size(); ++i)
      unvisited.emplace(rows[i].id, i);
    std::deque<size_t> queue;
    double prefix = 0;
    while (!unvisited.empty() || !queue.empty()) {
      if (queue.empty()) {
        queue.push_back(unvisited.begin()->second);
        unvisited.erase(unvisited.begin());
      }
      auto &r = rows[queue.front()];
      queue.pop_front();
      int dest =
          std::min(w.size - 1, int((prefix + .5 * r.cost) / total * w.size));
      prefix += r.cost;
      moves[r.rank].push_back({r.id, dest});
      for (auto id : sorted(r.adjacent)) {
        auto it = unvisited.find(id);
        if (it == unvisited.end())
          continue;
        queue.push_back(it->second);
        unvisited.erase(it);
      }
    }
  }
  std::map<Id, int> owner;
  for (auto m : w.route(moves))
    owner.emplace(m.id, m.rank);
  World::Queue<Cell> send(w.size);
  Id migrated = 0;
  for (auto &c : local) {
    int rank = owner.at(c.id);
    migrated += rank != w.rank;
    send[rank].push_back(c);
  }
  auto candidate = w.route(send);
  double trial = 0;
  for (auto &c : candidate)
    trial += c.cost;
  trial = w.peak(trial);
  auto after = topology(comm, candidate);
  Id next = 0;
  for (size_t i = 0; i < candidate.size(); ++i)
    for (auto &f : after.faces[i])
      next += f.rank >= 0 && f.rank != w.rank && candidate[i].id < f.cell;
  next = w.reduce(next);
  if (trial > imbalance * (total / w.size) || next > cut ||
      (next == cut && trial >= peak))
    return {{local, peak, peak, 0}, cut, cut};
  return {{std::move(candidate), peak, trial, w.reduce(migrated)}, cut, next};
}
} // namespace eonmesh::distributed
