#pragma once
#include "core.hpp"
#include <map>
namespace eonmesh {
struct LabelledTet {
  Mesh mesh;
  std::vector<Id> anatomy;
  std::map<Face, Id> patches;
};
inline LabelledTet from_medimage(std::vector<Vec> points,
                                 std::vector<Tet> cells,
                                 std::vector<Id> anatomy,
                                 const std::vector<Face> &faces,
                                 const std::vector<Id> &tags, double scale) {
  require(scale > 0 && std::isfinite(scale), "invalid length scale");
  require(anatomy.size() == cells.size() && faces.size() == tags.size(),
          "invalid label count");
  LabelledTet out{
      {std::move(points), std::move(cells), {}}, std::move(anatomy), {}};
  for (auto &p : out.mesh.points)
    p = p * scale;
  unsigned mask = 0;
  for (auto id : out.anatomy) {
    require(id >= 1 && id <= 5, "invalid anatomy ID");
    mask |= 1u << id;
    out.mesh.regions.push_back(id == 3 || id == 4 ? 20 : 10);
  }
  require(mask == 62, "expected all five dissection anatomy IDs");
  for (size_t i = 0; i < faces.size(); ++i)
    require(out.patches.emplace(sorted(faces[i]), tags[i]).second,
            "duplicate exterior triangle");
  auto a = analyze(out.mesh);
  size_t exterior = 0;
  for (size_t i = 0; i < a.faces.size(); ++i) {
    if (a.neighbors[i] >= 0)
      continue;
    ++exterior;
    auto it = out.patches.find(sorted(a.faces[i]));
    require(it != out.patches.end(), "missing exterior triangle");
    Id t = it->second;
    bool fluid = out.mesh.regions[a.owners[i]] == 10;
    require(fluid ? (t == 1 || t == 2 || (t >= 100 && t <= 2147483647))
                  : (t == 11 || t == 12 || t == 14),
            "exterior tag incompatible with owner");
  }
  require(exterior == faces.size(), "unexpected exterior triangle");
  require(exterior < a.faces.size(), "missing shared FSI interface");
  return out;
}
} // namespace eonmesh
