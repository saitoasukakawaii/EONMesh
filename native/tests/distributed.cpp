#include "eonmesh/distributed.hpp"
#include <iomanip>
#include <iostream>
#include <set>
#include <string>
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
Shard distribute(const Mesh &m, int rank, int size) {
  auto a = analyze(m, true);
  Shard local;
  for (size_t i = 0; i < m.cells.size(); ++i)
    if (int(i % size) == rank) {
      Cell c{};
      c.id = 50 + i;
      c.region = m.regions[i];
      c.nodes = m.cells[i];
      c.anatomy = 3;
      c.average = double(i) - 1.5;
      for (int j = 0; j < 4; ++j) {
        c.xyz[j] = m.points[c.nodes[j]];
        if (a.adjacent[i][j] < 0)
          c.tags[j] = 100 + 4 * i + j;
      }
      local.push_back(c);
    }
  return local;
}

void edits(int rank, int size) {
  auto comm = MPI_COMM_WORLD;
  auto audit = [&](const Shard &a) {
    double s = 0, sum;
    for (auto &c : a) {
      auto &x = c.xyz;
      require(c.anatomy == 3, "anatomy lost");
      s += c.average * dot(x[1] - x[0], cross(x[2] - x[0], x[3] - x[0])) / 6.;
    }
    MPI_Allreduce(&s, &sum, 1, MPI_DOUBLE, MPI_SUM, comm);
    return sum;
  };
  Mesh m{{{0, 0, 0},
          {1, 0, 0},
          {.5, .866, 0},
          {.24046318, .19629248, .40305419},
          {.66428016, .270842, -.05577399}},
         {{0, 1, 2, 3}, {0, 2, 1, 4}},
         {10, 10}};
  auto a = distribute(m, rank, size);
  auto b = edit(comm, a, {Operation::flip23, {0, 1, 2}});
  require(topology(comm, b).cells == 3 && std::abs(audit(a) - audit(b)) < 1e-11,
          "flip23");
  reject([&] { edit(comm, b, {Operation::flip32, {3, 4}}); });
  auto c = edit(comm, b, {Operation::flip32, {3, 4}, .01, false});
  require(topology(comm, c).cells == 2 && std::abs(audit(a) - audit(c)) < 1e-11,
          "flip32");
  m.regions[0] = 20;
  reject([&] {
    edit(comm, distribute(m, rank, size), {Operation::flip23, {0, 1, 2}});
  });
  Mesh oct{{p.begin(), p.end()},
           {{0, 1, 2, 3}, {0, 1, 3, 4}, {0, 1, 4, 5}, {0, 1, 5, 2}},
           {10, 10, 10, 10}};
  a = distribute(oct, rank, size);
  b = edit(comm, a, {Operation::flip44, {0, 1, 2, 4}});
  require(std::abs(audit(a) - audit(b)) < 1e-11, "flip44");
  Mesh fine{{{0, 0, 0},
             {1, 0, 0},
             {.5, std::sqrt(3.) / 2, 0},
             {.5, std::sqrt(3.) / 6, std::sqrt(2. / 3)}},
            {{4, 1, 2, 3},
             {5, 4, 2, 3},
             {0, 5, 2, 3},
             {5, 1, 4, 3},
             {0, 1, 5, 3},
             {5, 1, 2, 4},
             {0, 1, 2, 5}},
            std::vector<Id>(7, 10)};
  Vec center{};
  for (auto x : fine.points)
    center = center + x * .25;
  fine.points.push_back(center);
  fine.points.push_back(center * .98);
  a = distribute(fine, rank, size);
  reject([&] { edit(comm, a, {Operation::collapse, {4, 0}}); });
  b = edit(comm, a, {Operation::collapse, {4, 5}});
  require(topology(comm, b).cells == 4 && std::abs(audit(a) - audit(b)) < 1e-11,
          "collapse");
  for (auto &cell : b)
    for (int j = 0; j < 4; j++)
      if (cell.nodes[j] == 4)
        cell.xyz[j] = center * .45;
  c = edit(comm, b, {Operation::smooth, {4}});
  require(std::abs(audit(b) - audit(c)) < 1e-11, "smooth");
  reject([&] { edit(comm, b, {Operation::smooth, {0}}); });
}

// Six Freudenthal tetrahedra per cube. Every body diagonal is an independent
// interior edge, including cubes touching the outer wall. Use sparse 64-bit
// IDs.
void lattice(int rank, int size, Id n = 8) {
  require(n >= 2 && n <= 46 && n % 2 == 0,
          "even lattice size required in [2,46]");
  const Id stride = n + 1, base = Id(1) << 34;
  auto id = [=](Id i, Id j, Id k) {
    return base + 3 * (i + stride * (j + stride * k));
  };
  auto xyz = [=](Id node) {
    Id s = (node - base) / 3;
    return Vec{double(s % stride), double(s / stride % stride),
               double(s / stride / stride)};
  };
  Shard data;
  std::vector<Edge> batch;
  Id index = 0;
  for (Id k = 0; k < n; ++k)
    for (Id j = 0; j < n; ++j)
      for (Id i = 0; i < n; ++i) {
        Id lo = id(i, j, k), hi = id(i + 1, j + 1, k + 1);
        if (!rank)
          batch.push_back({lo, hi});
        Face steps{3, 3 * stride, 3 * stride * stride};
        do {
          auto number = index++;
          if (number % size != rank)
            continue;
          Cell c{};
          c.id = base + number;
          c.nodes = {lo, lo + steps[0], hi - steps[2], hi};
          c.region = i < n / 2 ? 10 : 20;
          c.average = c.region == 10 ? 1. : 3.;
          c.cost = c.average;
          for (int h = 0; h < 4; h++)
            c.xyz[h] = xyz(c.nodes[h]);
          if (dot(c.xyz[1] - c.xyz[0],
                  cross(c.xyz[2] - c.xyz[0], c.xyz[3] - c.xyz[0])) < 0) {
            std::swap(c.xyz[1], c.xyz[2]);
            std::swap(c.nodes[1], c.nodes[2]);
          }
          for (int h = 0; h < 4; h++) {
            auto f = outward(c.nodes, h);
            for (int axis = 0; axis < 3; axis++)
              for (int end : {0, int(n)})
                if (std::all_of(f.begin(), f.end(),
                                [&](Id v) { return xyz(v)[axis] == end; }))
                  c.tags[h] = 1 + 2 * axis + (end != 0);
          }
          data.push_back(c);
        } while (std::next_permutation(steps.begin(), steps.end()));
      }
  auto comm = MPI_COMM_WORLD;
  MPI_Barrier(comm);
  double t0 = MPI_Wtime();
  auto graph = partition(comm, data);
  double t1 = MPI_Wtime();
  require(size == 1 || graph.cut_after < graph.cut_before, "dual cut");
  if (!rank)
    std::cout << "graph cut " << graph.cut_before << " -> " << graph.cut_after
              << "\n";
  auto next = refine(comm, graph.balance.local, batch);
  double t2 = MPI_Wtime();
  auto out = rebalance(comm, next.local);
  double t3 = MPI_Wtime();
  auto mesh = topology(comm, out.local);
  double t4 = MPI_Wtime();
  require(mesh.cells == 12 * n * n * n &&
              mesh.nodes == stride * stride * stride + n * n * n &&
              mesh.interfaces == 2 * n * n && mesh.exterior == 12 * n * n,
          "lattice counts");
  double sum = 0, integral;
  for (auto &c : out.local) {
    auto x = c.xyz;
    sum += dot(x[1] - x[0], cross(x[2] - x[0], x[3] - x[0])) * c.average / 6;
  }
  MPI_Allreduce(&sum, &integral, 1, MPI_DOUBLE, MPI_SUM, comm);
  require(std::abs(integral - 2 * n * n * n) < 1e-10 * n * n * n,
          "lattice integral");
  double times[] = {t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0}, maximum[5]{};
  MPI_Reduce(times, maximum, 5, MPI_DOUBLE, MPI_MAX, 0, comm);
  if (!rank)
    std::cout << std::setprecision(13)
              << "ranks,cells,cut_before,cut_after,partition_s,refine_s,"
                 "rebalance_s,topology_s,total_s,integral\n"
              << size << "," << mesh.cells << "," << graph.cut_before << ","
              << graph.cut_after << "," << maximum[0] << "," << maximum[1]
              << "," << maximum[2] << "," << maximum[3] << "," << maximum[4]
              << "," << integral << "\n";
  if (!rank)
    std::cout << "lattice cells=" << mesh.cells << " integral=" << integral
              << "\n";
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
    if (argc == 3 && std::string(argv[1]) == "--benchmark")
      lattice(rank, size, std::stoi(argv[2]));
    else {
      require(argc == 1, "usage: native_distributed [--benchmark N]");
      run(rank, size);
      edits(rank, size);
      lattice(rank, size);
    }
  } catch (const std::exception &e) {
    std::cerr << rank << " " << e.what() << "\n";
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  MPI_Finalize();
}
