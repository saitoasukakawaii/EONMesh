#pragma once
#include "core.hpp"
namespace eonmesh {
using Wedge = std::array<Id, 6>;
using Pyramid = std::array<Id, 5>;
using Quadratic = std::array<Id, 10>;
using Points = std::vector<Vec>;
struct LayerMesh {
  Points points;
  std::vector<Wedge> wedges;
};
struct MixedFace {
  std::vector<Id> nodes;
  Id owner, neighbor = -1;
};
struct MixedAudit {
  std::vector<double> volumes;
  std::vector<MixedFace> faces;
  double tet = 1, wedge = std::numeric_limits<double>::infinity(),
         pyramid = std::numeric_limits<double>::infinity();
};
struct QuadraticMesh {
  Points points;
  std::vector<Quadratic> cells;
};
struct Bounds {
  double lower, upper, sampled;
  int status;
};
LayerMesh extrude(const Points &, const std::vector<Face> &,
                  const Points &displacement, int layers, double growth);
MixedAudit mixed(const Points &, const std::vector<Tet> &,
                 const std::vector<Wedge> &, const std::vector<Pyramid> &);
QuadraticMesh elevate(const Mesh &);
std::vector<Bounds> tet10(const Points &, const std::vector<Quadratic> &,
                          double floor);
} // namespace eonmesh
