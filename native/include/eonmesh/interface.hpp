#pragma once
#include "optimization.hpp"

namespace eonmesh {
// Coordinates and displacement limits share the unit of mesh.points. CAD
// ownership and projection are supplied by the caller. Never move a node to
// an interpolated position between two samples.
struct InterfaceOptions {
  double target = .2, max_slide = 0, weight_limit = 0;
  Id passes = 1;
  bool joint = true;
};
struct InterfaceResult {
  Mesh mesh;
  std::vector<Id> order;
  std::vector<double> weights;
  Id slides = 0, cavities = 0, exudations = 0;
};
InterfaceResult refine_interface(Mesh input, const std::vector<Tensor> &field,
                                 const ColumnLayout &layout,
                                 std::vector<Id> order,
                                 const std::vector<Id> &roots,
                                 const std::vector<Vec> &proposals,
                                 InterfaceOptions options);
} // namespace eonmesh
