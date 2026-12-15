#include "eonmesh/editor.hpp"
#include "eonmesh/geometry.hpp"
using namespace eonmesh;
int main() {
  Mesh m{{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0, 0, -1}},
         {{0, 1, 2, 3}, {0, 2, 1, 4}},
         {20, 10}};
  auto a = analyze(m, true);
  require(a.faces.size() == 7 && a.owners.back() == 1 &&
              a.neighbors.back() == 0,
          "interface");
  require(a.adjacent[1][3] == 0 && a.incident.size() == 8 &&
              a.offsets.back() == 8,
          "adjacency");
  require(a.volumes[0] == 1. / 6, "volume");
  require(orient3d(m.points[0], m.points[1], m.points[2], m.points[3]) == 1,
          "orientation");
  Surface surface(m.points, {{0, 1, 2}});
  require(surface.nearest({.25, .25, 1}) == Vec{.25, .25, 0}, "projection");
  Mesh oct{
      {{0, 0, -3}, {0, 0, 3}, {-1, 0, 0}, {0, -2, 0}, {1, 0, 0}, {0, 2, 0}},
      {{0, 1, 2, 3}, {0, 1, 3, 4}, {0, 1, 4, 5}, {0, 1, 5, 2}},
      {10, 10, 10, 10}};
  Editor ed(oct);
  ed.flip44(0, 1, 2, 4);
  auto mid = ed.split(2, 4);
  require(mid == 6 && ed.snapshot().mesh.cells.size() == 8, "split");
  ed.undo();
  ed.undo();
  require(ed.snapshot().mesh.cells == oct.cells, "rollback");
  std::swap(m.cells[0][1], m.cells[0][2]);
  try {
    analyze(m);
    return 1;
  } catch (const std::invalid_argument &) {
  }
}
