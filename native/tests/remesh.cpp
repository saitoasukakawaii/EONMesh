#include "eonmesh/remesh.hpp"
#ifdef EONMESH_CDT
#include "eonmesh/delaunay.hpp"
#endif
using namespace eonmesh;

int main() {
  Mesh m{{{0, 0, -1}, {0, 0, 1}, {1, 0, 0}, {-.5, .866, 0}, {-.5, -.866, 0}},
         {{0, 1, 2, 3}, {0, 1, 3, 4}, {0, 1, 4, 2}},
         {10, 10, 10}};
  auto a = analyze(m);
  auto locked = remesh(m, {1, 0, 0}, 10, 2, 1);
  require(locked.mesh.cells == m.cells, "crossed locked cell");
  auto result = remesh(m, {0, 0, 0}, 10, 2, 1);
  auto b = analyze(result.mesh);
  require(result.flips32 == 1 && result.mesh.cells.size() == 2,
          "did not remove central edge");
  require(*std::min_element(a.ratios.begin(), a.ratios.end()) <
              *std::min_element(b.ratios.begin(), b.ratios.end()),
          "minimum failed");
  m.regions[1] = 20;
  require(remesh(m, {0, 0, 0}, 10, 2, 1).mesh.cells == m.cells,
          "changed material face");
#ifdef EONMESH_CDT
  std::vector<Vec> x{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  std::vector<Face> f{{0, 1, 2}, {0, 2, 3}, {1, 2, 3}, {0, 1, 3}};
  auto v = delaunay(x, f, 20, 2, 1, 100);
  require(v.points == x && v.cells.size() == 1 && v.regions[0] == 20,
          "single PLC tet");
  bool rejected = false;
  f.back() = f[0];
  try {
    delaunay(x, f, 20, 2, 1, 100);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected, "accepted duplicate face");
#endif
}
