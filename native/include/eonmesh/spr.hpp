#pragma once
#include "core.hpp"

namespace eonmesh {
struct SprOptions {
  Id max_seeds = 1000;
  Id max_vertices = 8;
  Id max_states = 256;
  double target = 0.65;
};
struct SprStats {
  Id seeds = 0, searches = 0, states = 0, limited = 0;
  Id cavities = 0, replaced = 0, over_four = 0;
};
struct SprResult {
  std::vector<Tet> cells;
  SprStats stats;
};

// One count-preserving sweep on a conforming positive Tet4 mesh. Mask values
// are 0 (eligible) or 1 (locked). No cavity crosses a region boundary.
// Input coordinates and cell slots are retained, including locked layers.
SprResult spr_pass(const Mesh &, const std::vector<Tensor> &nodal_metric,
                   const std::vector<Id> &locked, SprOptions options = {});
} // namespace eonmesh
