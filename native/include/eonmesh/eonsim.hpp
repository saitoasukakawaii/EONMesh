#pragma once
#include "core.hpp"
#include <eonsim/mesh.hpp>
#include <map>

namespace eonmesh {
// Exterior keys are sorted zero-based vertex triples. Preserve outward winding
// from the volume, never infer a physical tag from a material interface.
inline eonsim::MeshPartition to_eonsim(const Mesh &m,
                                       const std::map<Face, Id> &patches) {
  using Local = eonsim::LocalId;
  constexpr auto limit = std::numeric_limits<Local>::max();
  require(m.points.size() <= limit && m.cells.size() <= limit &&
              patches.size() <= limit,
          "EONSim local index overflow");
  auto a = analyze(m);
  auto tag = [](Id id) {
    require(id > 0 && id <= std::numeric_limits<int>::max(),
            "invalid physical tag");
    return static_cast<int>(id);
  };
  eonsim::MeshPartition out;
  out.nodes.reserve(m.points.size());
  out.cells.reserve(m.cells.size());
  out.boundary.reserve(patches.size());
  for (const auto &p : m.points)
    out.nodes.push_back({Id(out.nodes.size()) + 1, p});
  for (size_t i = 0; i < m.cells.size(); ++i) {
    auto t = m.cells[i];
    out.cells.push_back({Id(i) + 1,
                         {Local(t[0]), Local(t[1]), Local(t[2]), Local(t[3])},
                         tag(m.regions[i])});
  }
  for (size_t i = 0; i < a.faces.size(); ++i) {
    if (a.neighbors[i] >= 0)
      continue;
    auto f = a.faces[i];
    auto it = patches.find(sorted(f));
    require(it != patches.end(), "missing exterior tag");
    out.boundary.push_back({Id(m.cells.size() + out.boundary.size()) + 1,
                            {Local(f[0]), Local(f[1]), Local(f[2])},
                            tag(it->second)});
  }
  require(out.boundary.size() == patches.size(), "unexpected patch");
  eonsim::initialize_serial_partition(out);
  return out;
}
} // namespace eonmesh
