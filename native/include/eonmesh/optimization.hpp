#pragma once
#include "spr.hpp"

namespace eonmesh {

// All masks use 0/1. The optimizer additionally pins exterior and material
// interface vertices and every vertex of a locked cell.
struct OptimizationOptions {
  SprOptions spr;
  Id passes = 1;
  bool reconnect = true;
  bool smooth = true;
};
struct OptimizationStats {
  SprStats search;
  Id moves = 0;
};
struct OptimizedMesh {
  Mesh mesh;
  std::vector<OptimizationStats> sweeps;
};
OptimizedMesh optimize_tets(Mesh mesh, const std::vector<Tensor> &metric,
                            const std::vector<Id> &locked_cells,
                            const std::vector<Id> &fixed_nodes,
                            OptimizationOptions options = {});

// A root node is its own root at station zero. Unrelated points have root -1.
// Stations ascend from wall to tip. Positive layer IDs identify advancing
// tetrahedra, zero denotes the fluid core and -1 the solid.
struct ColumnLayout {
  std::vector<Id> layer, root, station;
  std::vector<Id> work;
};
struct ColumnOptions {
  Id passes = 2;
  double max_tilt_deg = 5;
  double target = .2;
  bool reconnect = true;
  Id sliver_passes = 0;
};
struct ColumnStats {
  Id insertions = 0, moves = 0;
};
struct ColumnResult {
  Mesh mesh;
  std::vector<Id> order;
  std::vector<ColumnStats> sweeps;
};

// The initial layer follows node-ID order. Work is a unique priority list
// selected by the caller, omitting columns touching exterior ports.
ColumnResult optimize_columns(Mesh mesh, const std::vector<Tensor> &metric,
                              const ColumnLayout &layout,
                              ColumnOptions options = {});
} // namespace eonmesh
