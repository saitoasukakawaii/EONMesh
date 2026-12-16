#include "eonmesh/parallel.hpp"
#include "eonmesh/geometry.hpp"
#include <iostream>
using namespace eonmesh;
int main() {
  Mesh m;
  for (int i = 0; i < 4096; i++) {
    double x = 2 * i;
    Id n = m.points.size();
    for (auto v :
         std::array<Vec, 4>{{{x, 0, 0}, {x + 1, 0, 0}, {x, 1, 0}, {x, 0, 1}}})
      m.points.push_back(v);
    m.cells.push_back({n, n + 1, n + 2, n + 3});
    m.regions.push_back(10);
  }
  Surface plane({{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}, {{0, 1, 2}});
  std::vector<Vec> queries(4096, {.125, .25, 1});
#ifdef _OPENMP
  omp_set_dynamic(0);
  omp_set_num_threads(1);
#endif
  auto a = analyze(m, true);
  auto x = plane.project(queries);
#ifdef _OPENMP
  omp_set_num_threads(4);
  int used = 0;
#pragma omp parallel reduction(+ : used)
  {
    used += 1;
  }
  require(used == 4, "four OpenMP workers required");
#endif
  auto b = analyze(m, true);
  require(a.faces == b.faces && a.owners == b.owners && a.ratios == b.ratios &&
              a.volumes == b.volumes && a.adjacent == b.adjacent &&
              x == plane.project(queries),
          "thread results differ");
  queries.back()[2] = std::numeric_limits<double>::quiet_NaN();
  try {
    plane.project(queries);
    return 1;
  } catch (const std::invalid_argument &) {
  }
  std::swap(m.cells.back()[0], m.cells.back()[1]);
  try {
    analyze(m);
    return 1;
  } catch (const std::invalid_argument &) {
  }
  std::cout << "OpenMP threads=" << max_threads()
            << " identical output and worker rejection\n";
}
