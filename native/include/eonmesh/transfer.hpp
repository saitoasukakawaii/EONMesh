#pragma once
#include "core.hpp"
namespace eonmesh {
using Field = std::vector<double>;
using Simplex = std::array<Vec, 4>;
using Pair = std::array<Id, 2>;
struct Interpolation {
  std::vector<Tet> nodes;
  std::vector<std::array<double, 4>> weights;
};
Interpolation nested(const Mesh &, const Mesh &, const std::vector<Id> &);
Field interpolate(const Interpolation &, const Field &, size_t components);
Field remap(const std::vector<Id> &source, const std::vector<Id> &target,
            const Field &overlap, const Field &source_volume,
            const Field &target_volume, const std::vector<Id> &source_region,
            const std::vector<Id> &target_region, const Field &values,
            size_t components, double tolerance);
double intersection_volume(Simplex, Simplex);
struct Trace {
  std::vector<Vec> points;
  std::vector<Face> faces;
};
std::vector<Pair> match(const Trace &, const Trace &, double tolerance);
struct Exchange {
  std::vector<Vec> fluid, solid;
  std::vector<Pair> pairs;
};
Exchange transfer_load(const Trace &, const Trace &,
                       const std::vector<Vec> &traction, double tolerance);
} // namespace eonmesh
