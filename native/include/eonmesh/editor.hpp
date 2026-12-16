#pragma once
#include "core.hpp"
#include <map>
#include <optional>
#include <set>

namespace eonmesh {
struct Snapshot {
  Mesh mesh;
  std::vector<Id> point_ids, cell_ids, tags;
};

// Stable internal IDs. Only snapshot() compacts, and returns both ID maps.
// Input is assumed embedded. Operations preserve the oriented cavity shell.
class Editor {
  using Ids = std::vector<Id>;
  struct Patch {
    size_t points, cells;
    Id region;
    Ids old;
    std::map<Id, Ids> stars;
  };
  Mesh m;
  std::vector<Ids> stars;
  std::vector<Metrics> metrics;
  std::set<Id> locked;
  std::map<Face, Id> tags;
  std::vector<Patch> history;
  size_t budget;
  const Ids &star(Id) const;
  Ids common(Id, Id) const;
  Ids incident(Face) const;
  std::vector<Tet> cells(const Ids &) const;
  Tet positive(Tet) const;
  void apply(Ids, std::vector<Tet>, double, bool, std::optional<Vec> = {});

public:
  explicit Editor(Mesh, Ids protected_nodes = {}, Ids face_tags = {},
                  size_t max_star = 4096);
  Id split(Id u, Id v, double floor = .01);
  void collapse(Id keep, Id remove, double floor = .05);
  void flip23(Face, double floor = .01, bool improve = true);
  void flip32(Id, Id, double floor = .01, bool improve = true);
  void flip44(Id u, Id v, Id a, Id b, double floor = .01);
  void undo();
  size_t depth() const { return history.size(); }
  Snapshot snapshot() const;
};
} // namespace eonmesh
