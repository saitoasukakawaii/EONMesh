#pragma once
#include "core.hpp"
namespace eonmesh {
// Closed triangular PLC. No isolated points or boundary splitting. The
// first points in the output are the prescribed points, in original order.
Mesh delaunay(const std::vector<Vec> &points, const std::vector<Face> &facets,
              Id region, double radius_edge, double max_volume,
              Id steiner_limit);
} // namespace eonmesh
