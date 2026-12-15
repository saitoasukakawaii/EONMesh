#include "eonmesh/adapt.hpp"
#include "eonmesh/mixed.hpp"
#include "eonmesh/transfer.hpp"

using namespace eonmesh;
int main() {
  auto layer = extrude({{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}, {{0, 1, 2}},
                       Points(3, Vec{0, 0, -1}), 3, 2);
  auto a = mixed(layer.points, {}, layer.wedges, {});
  require(a.volumes.size() == 3 &&
              std::abs(a.volumes[2] / a.volumes[0] - 4) < 1e-13,
          "layer growth");
  Mesh m{{{0, 0, -3}, {0, 0, 3}, {-1, 0, 0}, {0, -2, 0}, {1, 0, 0}, {0, 2, 0}},
         {{0, 1, 2, 3}, {0, 1, 3, 4}, {0, 1, 4, 5}, {0, 1, 5, 2}},
         {10, 10, 20, 20}};
  auto q = elevate(m);
  require(q.cells.size() == 4 && q.points.size() == 19, "shared midsides");
  std::vector<Tensor> field(m.points.size(), Tensor{1, 0, 0, 0, 1, 0, 0, 0, 1});
  auto b = adapt(m, field, {0}, 1, 1, .01, "interface");
  require(b.mesh.cells.size() == 8 && b.edges.size() == 1,
          "conforming bisection");
  auto stencil = nested(m, b.mesh, b.parent);
  auto values = interpolate(stencil, {0, 2, 4, 6, 8, 10}, 1);
  require(values.size() == 7 && values.back() == 1, "linear field");
  Simplex s{{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
  auto t = s;
  for (auto &p : t)
    p[0] += .5;
  require(std::abs(intersection_volume(s, t) - 1. / 48) < 1e-15,
          "intersection");
  Trace fluid{{s[0], s[1], s[2]}, {{0, 1, 2}}},
      solid{fluid.points, {{0, 2, 1}}};
  auto loads = transfer_load(fluid, solid, {{0, 0, 6}}, 1e-10);
  require(loads.solid[0][2] == -1 && loads.fluid[0][2] == 1, "reaction");
}
