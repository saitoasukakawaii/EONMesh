#include "eonmesh/spr.hpp"
#include <iostream>

using namespace eonmesh;

namespace {
template <class Func> void rejects(Func test) {
  try {
    test();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("accepted invalid SPR input");
}
} // namespace

int main() {
  Mesh m;
  m.points = {{-.54, .53, -.15}, {.86, 2.68, -.35}, {.83, -.49, .81},
              {.41, .24, .72},   {.35, .54, .4},    {.06, -.09, .4},
              {-1.2, .97, .73},  {1.9, -.46, 2.43}};
  m.cells = {{1, 3, 7, 6}, {3, 2, 7, 6}, {4, 2, 1, 7}, {3, 4, 1, 7},
             {4, 3, 2, 7}, {0, 4, 2, 1}, {0, 4, 1, 6}, {4, 3, 1, 6},
             {4, 5, 0, 2}, {5, 4, 3, 2}, {3, 5, 2, 6}, {5, 4, 0, 6},
             {4, 5, 3, 6}};
  m.regions.assign(m.cells.size(), 10);
  std::vector<Tensor> metric(m.points.size(),
                             Tensor{1, 0, 0, 0, 1, 0, 0, 0, 1});
  std::vector<Id> locked(m.cells.size(), 0);
  SprOptions p{1, 8, 256, 1};
  const auto before = analyze(m);
  auto result = spr_pass(m, metric, locked, p);
  require(result.stats.cavities == 1 && result.stats.replaced == 5 &&
              result.stats.over_four == 1 && result.stats.seeds == 1,
          "five-cell search failed");
  const auto after = analyze({m.points, result.cells, m.regions});
  require(*std::min_element(after.ratios.begin(), after.ratios.end()) >
              *std::min_element(before.ratios.begin(), before.ratios.end()),
          "no gain");
  require(spr_pass(m, metric, locked, p).cells == result.cells,
          "non-deterministic");
  p.max_states = 1;
  require(spr_pass(m, metric, locked, p).cells == m.cells,
          "ignored state limit");
  p.max_states = 256;
  rejects([&] { spr_pass(m, metric, {}, p); });
  std::fill(locked.begin(), locked.end(), 1);
  require(spr_pass(m, metric, locked, p).cells == m.cells,
          "changed locked cell");
  locked[0] = 2;
  rejects([&] { spr_pass(m, metric, locked, p); });
  locked[0] = 0;
  metric[0][4] = -1;
  rejects([&] { spr_pass(m, metric, locked, p); });
  metric[0][4] = 1;
  p.max_vertices = 11;
  rejects([&] { spr_pass(m, metric, locked, p); });
  p.max_vertices = 10;
  m.cells[0][0] = -1;
  rejects([&] { spr_pass(m, metric, locked, p); });
  std::cout << "Growing SPR validation passed\n";
}
