#include "eonmesh/delaunay.hpp"
#include <climits>
#include <map>
#include <mutex>
#include <set>
#include <tetgen.h>

namespace eonmesh {
Mesh delaunay(const std::vector<Vec> &points, const std::vector<Face> &facets,
              Id region, double radius_edge, double max_volume,
              Id steiner_limit) {
  require(region > 0 && radius_edge >= 1 && radius_edge <= 5 &&
              max_volume > 0 && std::isfinite(max_volume) &&
              steiner_limit >= 0 && steiner_limit <= INT_MAX,
          "invalid Delaunay controls");
  require(points.size() >= 4 && points.size() <= INT_MAX / 3 &&
              facets.size() >= 4 && facets.size() <= INT_MAX / 3,
          "invalid PLC size");
  std::set<Vec> unique;
  for (auto x : points)
    require(finite(x) && unique.insert(x).second,
            "invalid or repeated PLC point");
  std::map<std::array<Id, 2>, int> edges;
  std::set<Face> boundary;
  std::vector<bool> used(points.size());
  for (auto f : facets) {
    for (auto i : f) {
      require(i >= 0 && size_t(i) < points.size(), "invalid PLC node");
      used[i] = true;
    }
    auto n = cross(points[f[1]] - points[f[0]], points[f[2]] - points[f[0]]);
    require(norm2(n) > 0 && std::isfinite(norm2(n)) &&
                boundary.insert(sorted(f)).second,
            "invalid PLC triangle");
    for (int j = 0; j < 3; ++j)
      ++edges[sorted(std::array<Id, 2>{f[j], f[(j + 1) % 3]})];
  }
  for (auto &e : edges)
    require(e.second == 2, "PLC must be closed and manifold");
  require(std::find(used.begin(), used.end(), false) == used.end(),
          "unused PLC point");

  tetgenio in, out;
  in.firstnumber = 0;
  in.numberofpoints = int(points.size());
  in.pointlist = new double[points.size() * 3];
  for (size_t i = 0; i < points.size(); ++i)
    std::copy(points[i].begin(), points[i].end(), in.pointlist + i * 3);
  in.numberoffacets = int(facets.size());
  in.facetlist = new tetgenio::facet[facets.size()]();
  for (size_t i = 0; i < facets.size(); ++i) {
    auto &face = in.facetlist[i];
    face.numberofpolygons = 1;
    face.polygonlist = new tetgenio::polygon[1]();
    auto &polygon = face.polygonlist[0];
    polygon.numberofvertices = 3;
    auto t = facets[i];
    polygon.vertexlist = new int[3]{int(t[0]), int(t[1]), int(t[2])};
  }
  // The predicate library initializes process-wide state. Serialize PLC
  // construction, but release the lock before the topology checks.
  static std::mutex guard;
  try {
    const std::lock_guard<std::mutex> lock(guard);
    tetgenbehavior opts;
    char flags[] = "pYMQzq";
    require(opts.parse_commandline(flags), "invalid TetGen settings");
    opts.minratio = radius_edge;
    opts.fixedvolume = 1;
    opts.maxvolume = max_volume;
    opts.steinerleft = int(steiner_limit);
    tetrahedralize(&opts, &in, &out);
  } catch (int) {
    throw std::invalid_argument(
        "Delaunay failed to recover constrained facets");
  }
  require(out.numberofpoints >= in.numberofpoints &&
              out.numberoftetrahedra > 0 && out.numberofcorners == 4 &&
              out.firstnumber == 0 && out.pointlist && out.tetrahedronlist,
          "invalid Delaunay result");
  Mesh m;
  for (int i = 0; i < out.numberofpoints; ++i) {
    auto p = out.pointlist + 3 * size_t(i);
    m.points.push_back({p[0], p[1], p[2]});
  }
  require(std::equal(points.begin(), points.end(), m.points.begin()),
          "Delaunay changed a locked vertex");
  for (int i = 0; i < out.numberoftetrahedra; ++i) {
    auto t = out.tetrahedronlist + 4 * size_t(i);
    m.cells.push_back({t[0], t[1], t[2], t[3]});
  }
  m.regions.assign(m.cells.size(), region);
  auto audit = analyze(m);
  for (auto f : audit.faces)
    require(boundary.erase(sorted(f)) == 1, "Delaunay introduced a facet");
  require(boundary.empty(), "missing Delaunay boundary facet");
  return m;
}
} // namespace eonmesh
