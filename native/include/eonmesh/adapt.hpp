#pragma once
#include "core.hpp"
#include <string>
namespace eonmesh {
using Tensor = std::array<double, 9>;
using EdgeId = std::array<Id, 2>;
struct Graded {
  std::vector<Tensor> logs;
  std::vector<double> peaks;
};
Graded gradation(std::vector<Tensor>, const std::vector<EdgeId> &,
                 const std::vector<Id> &fixed, double limit, int passes);
std::vector<double> lengths(const std::vector<Vec> &,
                            const std::vector<Tensor> &,
                            const std::vector<EdgeId> &);
struct Refinement {
  Mesh mesh;
  std::vector<Id> parent;
  std::vector<EdgeId> edges;
  std::vector<double> lengths;
  size_t conflicts = 0, invalid = 0;
};
Refinement adapt(const Mesh &, const std::vector<Tensor> &,
                 const std::vector<Id> &marked, double threshold, Id budget,
                 double floor, const std::string &policy);
struct Repair {
  std::vector<Vec> points;
  Id visited = 0, accepted = 0, passes = 0;
};
Repair optimize(const Mesh &, const std::vector<Id> &fixed, double target,
                Id passes, Id max_moves, double volume_floor, double angle = 0);
} // namespace eonmesh
