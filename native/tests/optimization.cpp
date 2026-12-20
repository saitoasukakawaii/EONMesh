#include "eonmesh/interface.hpp"
#include <iostream>

using namespace eonmesh;
namespace {
void smoothing() {
  Mesh mesh;
  mesh.points = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {.06, .21, .34}};
  for (int i = 0; i < 4; ++i) {
    auto f = outward({0, 1, 2, 3}, i);
    mesh.cells.push_back({4, f[0], f[1], f[2]});
  }
  mesh.regions.assign(4, 10);
  std::vector<Id> fixed(5), locked(4);
  std::vector<Tensor> field(5, Tensor{2, 0, 0, 0, 3, 0, 0, 0, 1});
  OptimizationOptions p;
  p.reconnect = false;
  p.spr.target = 1;
  p.passes = 3;
  const auto result = optimize_tets(mesh, field, locked, fixed, p);
  require(result.sweeps[0].moves == 1 && result.mesh.cells == mesh.cells,
          "interior relocation");
  require(std::equal(mesh.points.begin(), mesh.points.begin() + 4,
                     result.mesh.points.begin()),
          "moved exterior");
  auto before = analyze(mesh), after = analyze(result.mesh);
  require(*std::min_element(before.ratios.begin(), before.ratios.end()) <
              *std::min_element(after.ratios.begin(), after.ratios.end()),
          "smoothing quality");
  locked[0] = 1;
  require(optimize_tets(mesh, field, locked, fixed, p).mesh.points ==
              mesh.points,
          "moved locked point");
}

void columns() {
  // Irregular, closed octahedron with two inward levels and a solid sleeve.
  Mesh mesh;
  mesh.points = {{1.2, .11, 0}, {-1.12, 0, .12}, {.15, .92, .08},
                 {.07, -1, 0},  {.03, 0, 1.27},  {.05, .1, -.9}};
  const auto wall = mesh.points;
  for (double d : {.18, .08})
    for (auto p : wall)
      mesh.points.push_back(p - p * (d / std::sqrt(norm2(p))));
  for (auto p : wall)
    mesh.points.push_back(p * 1.32);
  mesh.points.push_back({});
  ColumnLayout layout;
  for (Id j = 0; j < 25; ++j) {
    layout.root.push_back(j < 18 ? j % 6 : -1);
    layout.station.push_back(j < 6 ? 0 : j < 12 ? 2 : j < 18 ? 1 : -1);
  }
  layout.work = {0, 1, 2, 3, 4, 5};
  auto add = [&](Tet t, Id layer) {
    auto &p = mesh.points;
    Vec v = p[t[0]];
    if (dot(p[t[1]] - v, cross(p[t[2]] - v, p[t[3]] - v)) < 0)
      std::swap(t[0], t[1]);
    mesh.cells.push_back(t);
    mesh.regions.push_back(layer < 0 ? 20 : 10);
    layout.layer.push_back(layer);
  };
  for (Id i : {0, 1})
    for (Id j : {2, 3})
      for (Id k : {4, 5}) {
        auto band = [&](Id start, Id end, Id level) {
          add({i + end, j + end, k + end, k + start}, level);
          add({i + end, j + start, j + end, k + start}, level);
          add({i + end, i + start, j + start, k + start}, level);
        };
        band(18, 0, -1);
        band(0, 12, 1);
        band(12, 6, 2);
        add({24, i + 6, j + 6, k + 6}, 0);
      }
  std::vector<Tensor> field(25, Tensor{1.1, 0, 0, 0, 1.25, 0, 0, 0, 1});
  auto out = optimize_columns(mesh, field, layout, {3, 6., .2, true});
  require(out.mesh.cells.size() == mesh.cells.size() &&
              out.mesh.cells != mesh.cells,
          "no reconnection");
  require(out.mesh.points != mesh.points, "no column motion");
  for (int i = 0; i < 6; ++i) {
    auto &p = out.mesh.points;
    require(p[i] == wall[i] &&
                std::abs(std::sqrt(norm2(p[i + 12] - p[i])) - .08) < 1e-13 &&
                std::abs(std::sqrt(norm2(p[i + 6] - p[i + 12])) - .10) < 1e-13,
            "height mismatch");
  }
  auto same = optimize_columns(mesh, field, layout, {3, 0., .2, true});
  require(same.mesh.points == mesh.points, "zero tilt moved nodes");
  // Constrained alternatives use actual samples rather than interpolation.
  std::vector<Id> ids;
  std::vector<Vec> samples;
  for (Id i : layout.work)
    for (double d : {0.03, -0.03})
      for (int j = 0; j < 3; ++j) {
        ids.push_back(i);
        samples.push_back(wall[i]);
        samples.back()[j] += d;
      }
  for (bool joint : {false, true}) {
    auto refined =
        refine_interface(mesh, field, layout, layout.work, ids, samples,
                         {.3, .04, joint ? 0. : .9, 4, joint});
    require(refined.slides > 0 && refined.mesh.cells != mesh.cells,
            "missing CAD slide or filling");
    require(joint ? refined.cavities > 0 && !refined.exudations
                  : !refined.cavities && refined.exudations > 0,
            "incorrect interface operator");
    auto &p = refined.mesh.points;
    for (Id i : layout.work) {
      auto delta = p[i] - wall[i];
      for (Id v : {i + 6, i + 12})
        require(norm2((p[v] - mesh.points[v]) - delta) < 1.e-26,
                "layer translation changed");
    }
  }
  bool rejected = false;
  try {
    refine_interface(mesh, field, layout, layout.work, ids, samples,
                     {.3, .01, 0., 1, true});
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected, "excessive slide accepted");
  layout.station[12] = std::numeric_limits<Id>::max();
  try {
    optimize_columns(mesh, field, layout);
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("invalid station accepted");
}
} // namespace
int main() {
  smoothing();
  columns();
  std::cout << "Native smoothing and layer optimization passed\n";
}
