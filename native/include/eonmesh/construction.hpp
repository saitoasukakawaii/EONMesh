#pragma once
#include "mixed.hpp"
#include <map>
namespace eonmesh {
struct CadMesh {
  Mesh mesh;
  std::map<Face, Id> patches;
};
// Gmsh connectivity is expressed in arbitrary positive node tags.
CadMesh cad_mesh(const std::vector<Id> &, const Points &, std::vector<Tet>,
                 std::vector<Id>, const std::vector<Face> &,
                 const std::vector<Id> &, double scale);
// Seed winding is preserved. Boundary maps follow the opposite (cap) direction.
std::map<Id, Id> orient_surface(std::vector<Face> &, size_t nodes);
using UV = std::array<double, 2>;
std::vector<Face> triangulate(const std::vector<Id> &, const std::vector<UV> &);
Points wall_normals(const Points &, const std::vector<Face> &,
                    const std::vector<Id> &, const std::vector<Id> &rim,
                    const Points &plane_normals, int smooth);
struct LayerStep {
  std::vector<Wedge> wedges;
  std::vector<Tet> cells;
};
LayerStep split_layer(const std::vector<Face> &, const std::vector<Id> &lower,
                      const std::vector<Id> &upper);
} // namespace eonmesh
