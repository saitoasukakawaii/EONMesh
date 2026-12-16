#pragma once
#include "core.hpp"
#include <map>
#include <mpi.h>

namespace eonmesh::distributed {
using Edge = std::array<Id, 2>;
// Local records use global IDs. tags[j] belongs to the face opposite node j.
// Zero is required on internal faces. Positive tags denote exterior patches.
struct Cell {
  Id id, region;
  Tet nodes;
  std::array<Vec, 4> xyz;
  Tet tags{};
  Id anatomy = 0, parent = -1;
  double cost = 1, average = 0;
};
using Shard = std::vector<Cell>;
struct Neighbor {
  Id cell = -1, region = 0;
  int rank = -1;
  double average = 0;
};
struct Topology {
  std::vector<std::array<Neighbor, 4>> faces;
  std::map<Id, int> node_owner;
  Id cells = 0, nodes = 0, exterior = 0, interfaces = 0;
};
struct Adapted {
  Shard local;
  std::vector<Id> midpoints;
};
struct Balance {
  Shard local;
  double before, after;
  Id migrated;
};
// Collective operations on a homogeneous MPI intracommunicator. Empty ranks
// participate. All outputs are staged and inputs are immutable.
Topology topology(MPI_Comm, const Shard &);
// Owner supplies values for all its nodes. Returns values for all local nodes.
std::map<Id, Vec> synchronize(MPI_Comm, const Topology &,
                              const std::map<Id, Vec> &owned);
// Only rank zero supplies edges and floor. Reject the entire batch if any
// requested star is open, pinched, conflicting or fails geometry checks.
Adapted refine(MPI_Comm, const Shard &, std::vector<Edge> edges,
               double floor = .01);
// Weighted contiguous prefix redistribution. Keep the original partition
// unless the maximum estimated work strictly decreases.
Balance rebalance(MPI_Comm, const Shard &);

// Collective, one bounded cavity per request. Rank zero supplies controls.
// collapse keeps nodes[0]. flip44 replaces the first edge by the second.
enum class Operation { collapse, flip23, flip32, flip44, smooth };
struct Request {
  Operation op;
  Tet nodes;
  double floor = .01;
  bool improve = true;
};
Shard edit(MPI_Comm, const Shard &, Request);
struct Partition {
  Balance balance;
  Id cut_before, cut_after;
};
// Bounded dual graph partitioner. Only graph records visit rank zero.
Partition partition(MPI_Comm, const Shard &, double imbalance = 1.10);
} // namespace eonmesh::distributed
