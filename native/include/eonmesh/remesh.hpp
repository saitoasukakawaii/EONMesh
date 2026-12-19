#pragma once
#include "core.hpp"
namespace eonmesh {
struct RemeshResult {
  Mesh mesh;
  Id flips32 = 0, flips44 = 0, expansions = 0, insertions = 0, cone_delta = 0;
};
// A positive region selects a physical volume, 0 selects all. Only
// unlocked cells may enter an edge star. Boundaries remain fixed.
RemeshResult remesh(Mesh mesh, std::vector<Id> locked, Id region, Id passes,
                    double threshold, Id max_points = 0, Id relax_passes = 0);
} // namespace eonmesh
