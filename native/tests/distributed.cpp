#include "eonmesh/distributed.hpp"
#include <iostream>
#include <set>
using namespace eonmesh;
using namespace eonmesh::distributed;
namespace {
const std::array<Vec, 6> p{
    {{0, 0, -3}, {0, 0, 3}, {-1, 0, 0}, {0, -2, 0}, {1, 0, 0}, {0, 2, 0}}};
Shard shard(int rank, int size, bool skew) {
  Shard a;
  for (int i = 0; i < 4; i++)
    if (rank == (skew ? 0 : i % size)) {
      Cell c{};
      c.id = 100 + i;
      c.nodes = {0, 1, 2 + i, 2 + (i + 1) % 4};
      c.region = i < 2 ? 10 : 20;
      c.tags = {11 + i, 21 + i, 0, 0};
      c.anatomy = i + 1;
      c.average = double(i) - 1.;
      c.cost = i + 1;
      for (int j = 0; j < 4; j++)
        c.xyz[j] = p[c.nodes[j]];
      a.push_back(c);
    }
  return a;
}
template <class F> void reject(F fn) {
  try {
    fn();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("invalid collective accepted");
}
void run(int rank, int size) {
  auto comm = MPI_COMM_WORLD;
  auto a = shard(rank, size, false);
  auto topo = topology(comm, a);
  require(topo.cells == 4 && topo.nodes == 6 && topo.interfaces == 2 &&
              topo.exterior == 8,
          "topology");
  for (size_t i = 0; i < a.size(); ++i) {
    for (int j : {2, 3}) {
      auto n = topo.faces[i][j];
      int expected = (a[i].id - 100 + (j == 2 ? 1 : 3)) % 4;
      require(n.cell == 100 + expected && n.rank == expected % size &&
                  n.average == expected - 1,
              "halo");
    }
  }
  std::map<Id, Vec> values;
  for (auto [id, owner] : topo.node_owner)
    if (rank == owner)
      values[id] = p[id] * 2;
  auto field = synchronize(comm, topo, values);
  for (auto [id, v] : topo.node_owner)
    require(field.at(id) == p[id] * 2, "shared node");
  if (rank == 0)
    values.erase(0);
  reject([&] { synchronize(comm, topo, values); });
  auto bad = a;
  if (rank == 0)
    bad.front().xyz[0][2] -= .1;
  reject([&] { topology(comm, bad); });
  bad = a;
  for (auto &c : bad)
    if (c.id == 101)
      c.id = 100;
  reject([&] { topology(comm, bad); });
  reject([&] { refine(comm, a, {{2, 3}}); });
  reject([&] { refine(comm, a, {{0, 1}, {1, 0}}); });
  reject([&] { refine(comm, a, {{0, 1}, {1, 2}}); });
  reject([&] { refine(comm, a, {{0, 1}}, 1.); });
  auto b = refine(comm, a,
                  rank == 0 ? std::vector<Edge>{{0, 1}} : std::vector<Edge>{});
  require(b.midpoints == std::vector<Id>{6} && b.local.size() == 2 * a.size(),
          "midpoint");
  auto next = topology(comm, b.local);
  require(next.cells == 8 && next.nodes == 7 && next.interfaces == 4 &&
              next.exterior == 8,
          "conformity");
  for (size_t i = 0; i < a.size(); ++i) {
    auto &parent = a[i];
    std::set<Id> tags;
    double integral = 0;
    for (size_t j : {2 * i, 2 * i + 1}) {
      auto &child = b.local[j];
      require(child.parent == parent.id && child.anatomy == parent.anatomy &&
                  child.region == parent.region,
              "lineage");
      auto x = child.xyz;
      integral += dot(x[1] - x[0], cross(x[2] - x[0], x[3] - x[0])) *
                  child.average / 6.;
      for (auto tag : child.tags)
        if (tag)
          tags.insert(tag);
    }
    require(tags == std::set<Id>{parent.tags[0], parent.tags[1]} &&
                integral == 2 * parent.average,
            "patch or integral");
  }
  auto second = refine(comm, b.local, {{0, 6}});
  require(topology(comm, second.local).cells == 12, "second round");
  auto input = shard(rank, size, true);
  auto balance = rebalance(comm, input);
  require(balance.before == 10 &&
              (size == 1 ? balance.migrated == 0
                         : balance.migrated > 0 && balance.after < 10),
          "weighted migration");
  auto source = shard(0, 1, false);
  for (auto &c : balance.local) {
    auto &old = source.at(c.id - 100);
    require(c.nodes == old.nodes && c.tags == old.tags && c.xyz == old.xyz &&
                c.anatomy == old.anatomy && c.average == old.average &&
                c.cost == old.cost,
            "migration payload");
  }
  for (auto &c : a)
    c.cost = 1;
  require(rebalance(comm, a).migrated == 0, "reject equal peak");
  if (!rank)
    std::cout << "ranks=" << size << " cells=4->8->12 peak=" << balance.before
              << "->" << balance.after << " migrated=" << balance.migrated
              << "\n";
}
} // namespace
int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank, size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  try {
    run(rank, size);
  } catch (const std::exception &e) {
    std::cerr << rank << " " << e.what() << "\n";
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  MPI_Finalize();
}
