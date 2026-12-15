#pragma once
#include "core.hpp"

namespace eonmesh {
// Exact signs for finite binary64 inputs. Positive insphere means inside
// regardless of tetrahedron orientation. Touching triangles intersect.
int orient3d(Vec a, Vec b, Vec c, Vec d);
int insphere(Vec a, Vec b, Vec c, Vec d, Vec query);
bool intersects(Triangle a, Triangle b);

class Surface {
  struct Box {
    Vec lo, hi;
    double distance2(Vec) const;
    bool overlaps(Box) const;
  };
  struct Node {
    Box box;
    Id begin, end, left = -1, right = -1;
  };
  std::vector<Triangle> xyz;
  std::vector<Face> faces;
  std::vector<Id> order;
  std::vector<Node> nodes;
  Id build(Id, Id);
  void search(Id, Vec, double &, Id &, Vec &) const;
  void collide(Id, Id, const Box &, std::vector<std::array<Id, 2>> &,
               size_t) const;

public:
  Surface(const std::vector<Vec> &, std::vector<Face>);
  Vec nearest(Vec) const;
  std::vector<Vec> project(const std::vector<Vec> &) const;
  // Only pairs with disjoint vertex IDs.
  std::vector<std::array<Id, 2>> collisions(size_t limit) const;
};
} // namespace eonmesh
