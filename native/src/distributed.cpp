#include "eonmesh/distributed.hpp"
#include "eonmesh/geometry.hpp"
#include <bit>
#include <climits>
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
} // namespace eonmesh::distributed
