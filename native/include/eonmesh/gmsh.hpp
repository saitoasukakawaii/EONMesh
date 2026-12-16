#pragma once
#include "construction.hpp"
#include <filesystem>
#include <gmsh.h>

namespace eonmesh {
// Optional Gmsh C++ SDK. The caller owns a fresh, serialized Gmsh model and
// chooses units, sizing fields and algorithm before invoking mesh generation.
inline void import_solids(const std::filesystem::path &path) {
  gmsh::vectorpair entities, shapes, bodies;
  gmsh::model::getEntities(entities);
  require(entities.empty(), "expected an empty Gmsh model");
  auto ext = path.extension().string();
  require(ext == ".brep" || ext == ".step" || ext == ".stp",
          "unsupported CAD format");
  gmsh::model::occ::importShapes(path.string(), shapes, true,
                                 ext == ".brep" ? "brep" : "step");
  for (auto entity : shapes)
    if (entity.first == 3)
      bodies.push_back(entity);
  require(!bodies.empty(), "no closed CAD volume");
  if (bodies.size() > 1) {
    std::vector<gmsh::vectorpair> ancestry;
    gmsh::vectorpair tools(bodies.begin() + 1, bodies.end());
    gmsh::model::occ::fragment({bodies[0]}, tools, entities, ancestry);
  }
  gmsh::model::occ::synchronize();
}

inline CadMesh mesh_solids(const std::map<int, Id> &volumes,
                           const std::map<int, Id> &exterior, double scale) {
  gmsh::vectorpair entities;
  gmsh::model::getEntities(entities, 3);
  require(entities.size() == volumes.size() && !entities.empty(),
          "incomplete volume assignments");
  for (auto [dim, id] : entities)
    require(volumes.contains(id) && volumes.at(id) > 0, "missing volume tag");
  for (auto [id, tag] : exterior)
    require(id > 0 && tag > 0, "invalid CAD patch");
  gmsh::model::mesh::generate(3);
  std::vector<size_t> ids;
  std::vector<double> coords, parameters;
  gmsh::model::mesh::getNodes(ids, coords, parameters, -1, -1, false, false);
  require(coords.size() == ids.size() * 3, "invalid CAD coordinates");
  Points points(ids.size());
  for (size_t i = 0; i < ids.size(); ++i)
    std::copy_n(coords.begin() + 3 * i, 3, points[i].begin());
  auto extract = [](int dim, int id, auto &rows, std::vector<Id> &labels,
                    Id label) {
    std::vector<int> types;
    std::vector<std::vector<size_t>> elements, nodes;
    gmsh::model::mesh::getElements(types, elements, nodes, dim, id);
    require(types.size() == 1 && types[0] == (dim == 3 ? 4 : 2) &&
                !elements[0].empty() &&
                nodes[0].size() == elements[0].size() * (dim + 1),
            "expected first-order simplices");
    for (size_t i = 0; i < elements[0].size(); ++i) {
      auto &row = rows.emplace_back();
      std::copy_n(nodes[0].begin() + i * row.size(), row.size(), row.begin());
      labels.push_back(label);
    }
  };
  std::vector<Tet> cells;
  std::vector<Face> faces;
  std::vector<Id> regions, tags;
  for (auto [id, tag] : volumes)
    extract(3, id, cells, regions, tag);
  for (auto [id, tag] : exterior)
    extract(2, id, faces, tags, tag);
  return cad_mesh({ids.begin(), ids.end()}, points, std::move(cells),
                  std::move(regions), faces, tags, scale);
}
} // namespace eonmesh
