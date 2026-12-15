#include "eonmesh/core.hpp"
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
  std::swap(m.cells[0][1], m.cells[0][2]);
  try {
    analyze(m);
    return 1;
  } catch (const std::invalid_argument &) {
  }
}
