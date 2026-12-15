#include "eonmesh/transfer.hpp"
#include <map>
#include <numeric>
#include <set>
namespace eonmesh {
Interpolation nested(const Mesh &a, const Mesh &b,
                     const std::vector<Id> &parent) {
  auto from = analyze(a), to = analyze(b);
  require(parent.size() == b.cells.size(), "wrong parent count");
  Interpolation out;
  out.nodes.resize(b.points.size());
  out.weights.resize(b.points.size());
  std::vector<bool> seen(b.points.size());
  std::vector<std::array<long double, 4>> moments(a.cells.size());
  for (size_t i = 0; i < b.cells.size(); ++i) {
    auto id = parent[i];
    require(id >= 0 && size_t(id) < a.cells.size() &&
                a.regions[id] == b.regions[i],
            "invalid parent or material");
    auto t = a.cells[id];
    auto origin = a.points[t[0]];
    Vec u = a.points[t[1]] - origin, v = a.points[t[2]] - origin,
        w = a.points[t[3]] - origin;
    auto inv = 1. / dot(u, cross(v, w));
    for (auto j : b.cells[i]) {
      auto x = b.points[j] - origin;
      std::array<double, 4> q{0, dot(x, cross(v, w)) * inv,
                              dot(x, cross(w, u)) * inv,
                              dot(x, cross(u, v)) * inv};
      q[0] = 1 - q[1] - q[2] - q[3];
      for (int k = 0; k < 4; k++) {
        require(q[k] >= -1e-10 && q[k] <= 1 + 1e-10,
                "child outside source parent");
        moments[id][k] += static_cast<long double>(q[k]) * to.volumes[i];
        if (seen[j]) {
          double prev = 0;
          for (int l = 0; l < 4; l++)
            if (out.nodes[j][l] == t[k])
              prev = out.weights[j][l];
          require(std::abs(prev - q[k]) <= 1e-10,
                  "inconsistent shared interpolation");
        }
      }
      if (!seen[j]) {
        out.nodes[j] = t;
        out.weights[j] = q;
        seen[j] = true;
      }
    }
  }
  // The integral of each parent barycentric function is V/4. Cancel 1/4
  // against the linear quadrature factor on every child.
  for (size_t i = 0; i < a.cells.size(); i++)
    for (auto moment : moments[i])
      require(std::abs(moment / from.volumes[i] - 1) <= 2e-10L,
              "parent linear moment mismatch");
  return out;
}
Field interpolate(const Interpolation &map, const Field &values, size_t width) {
  require(width && values.size() % width == 0 &&
              map.nodes.size() == map.weights.size() &&
              map.nodes.size() <= SIZE_MAX / width,
          "invalid P1 shape");
  Field out(map.nodes.size() * width);
  for (auto x : values)
    require(std::isfinite(x), "invalid P1 values");
  for (size_t i = 0; i < map.nodes.size(); i++) {
    double sum = 0;
    for (int j = 0; j < 4; j++) {
      Id id = map.nodes[i][j];
      double w = map.weights[i][j];
      require(id >= 0 && size_t(id) < values.size() / width && w >= -1e-10 &&
                  w <= 1 + 1e-10,
              "invalid P1 stencil");
      sum += w;
      for (size_t k = 0; k < width; k++)
        out[i * width + k] += w * values[id * width + k];
    }
    require(std::abs(sum - 1) < 1e-10, "invalid P1 sum");
  }
  for (auto x : out)
    require(std::isfinite(x), "P1 overflow");
  return out;
}
Field remap(const std::vector<Id> &source, const std::vector<Id> &target,
            const Field &overlap, const Field &av, const Field &bv,
            const std::vector<Id> &ar, const std::vector<Id> &br,
            const Field &values, size_t width, double tol) {
  require(!av.empty() && !bv.empty() && av.size() == ar.size() &&
              bv.size() == br.size() && !source.empty() &&
              source.size() == target.size() &&
              target.size() == overlap.size() && width &&
              values.size() % width == 0 &&
              values.size() / width == av.size() &&
              bv.size() <= SIZE_MAX / width && tol > 0 && tol <= 1e-8,
          "invalid P0 shape");
  std::vector<long double> sum(bv.size() * width), left(av.size()),
      right(bv.size());
  std::set<Pair> seen;
  for (size_t k = 0; k < source.size(); k++) {
    Id i = source[k], j = target[k];
    double v = overlap[k];
    require(i >= 0 && size_t(i) < av.size() && j >= 0 &&
                size_t(j) < bv.size() && ar[i] > 0 && ar[i] == br[j] && v > 0 &&
                std::isfinite(v) && seen.insert({i, j}).second,
            "invalid P0 overlap record");
    left[i] += v;
    right[j] += v;
    for (size_t c = 0; c < width; c++)
      sum[j * width + c] += static_cast<long double>(v) * values[i * width + c];
  }
  for (size_t i = 0; i < av.size(); i++)
    require(av[i] > 0 && std::abs(left[i] / av[i] - 1) <= tol,
            "source volume mismatch");
  Field out(sum.size());
  for (size_t i = 0; i < bv.size(); i++) {
    require(bv[i] > 0 && std::abs(right[i] / bv[i] - 1) <= tol,
            "target volume mismatch");
    for (size_t c = 0; c < width; c++) {
      double value = double(sum[i * width + c] / bv[i]);
      require(std::isfinite(value), "invalid P0 result");
      out[i * width + c] = value;
    }
  }
  return out;
}
namespace {
using Key = std::array<Id, 3>;
std::set<Id> vertices(const Trace &side) {
  std::set<Face> unique;
  std::set<Id> ids;
  for (auto f : side.faces) {
    for (auto i : f) {
      require(i >= 0 && size_t(i) < side.points.size() &&
                  finite(side.points[i]),
              "invalid interface coordinates");
      ids.insert(i);
    }
    auto x = side.points[f[0]];
    auto a = norm2(cross(side.points[f[1]] - x, side.points[f[2]] - x));
    require(a > 0 && std::isfinite(a) && unique.insert(sorted(f)).second,
            "degenerate or duplicate interface face");
  }
  require(!ids.empty(), "empty FSI trace");
  return ids;
}
Face canonical(Face f) {
  std::rotate(f.begin(), std::min_element(f.begin(), f.end()), f.end());
  return f;
}
} // namespace
std::vector<Pair> match(const Trace &a, const Trace &b, double tol) {
  require(tol > 0 && std::isfinite(tol), "invalid search tolerance");
  auto left = vertices(a), right = vertices(b);
  require(left.size() == right.size(), "interface counts differ");
  std::map<Key, Vec> bins;
  std::map<Vec, Id> ids;
  for (Id i : left) {
    auto x = a.points[i];
    Key key;
    for (int k = 0; k < 3; k++) {
      double value = std::floor(x[k] / tol);
      require(std::abs(value) < 0x1p62, "interface range exceeded");
      key[k] = Id(value);
    }
    for (int u = -1; u <= 1; u++)
      for (int v = -1; v <= 1; v++)
        for (int w = -1; w <= 1; w++) {
          auto found = bins.find({key[0] + u, key[1] + v, key[2] + w});
          if (found != bins.end()) {
            auto d = x - found->second;
            require(std::max({std::abs(d[0]), std::abs(d[1]), std::abs(d[2])}) >
                        tol,
                    "ambiguous FSI match");
          }
        }
    bins[key] = x;
    ids[x] = i;
  }
  std::vector<Id> remap(b.points.size(), -1);
  std::vector<Pair> result;
  for (Id i : right) {
    auto it = ids.find(b.points[i]);
    require(it != ids.end(), "unmatched or duplicate FSI node");
    remap[i] = it->second;
    result.push_back({it->second + 1, i + 1});
    ids.erase(it);
  }
  std::set<Face> faces;
  for (auto f : a.faces)
    faces.insert(canonical(f));
  for (auto f : b.faces)
    require(faces.erase(canonical({remap[f[2]], remap[f[1]], remap[f[0]]})) ==
                1,
            "FSI orientation or connectivity mismatch");
  require(faces.empty(), "missing interface face");
  std::sort(result.begin(), result.end());
  return result;
}
Exchange transfer_load(const Trace &a, const Trace &b,
                       const std::vector<Vec> &traction, double tol) {
  require(traction.size() == a.faces.size(),
          "expected one vector per fluid triangle");
  Exchange out;
  out.pairs = match(a, b, tol);
  out.fluid.resize(a.points.size());
  out.solid.resize(b.points.size());
  // Integrate constant face tractions against linear trace shape functions.
  for (size_t i = 0; i < a.faces.size(); i++) {
    auto f = a.faces[i];
    auto x = a.points[f[0]];
    auto normal = cross(a.points[f[1]] - x, a.points[f[2]] - x);
    auto load = traction[i] * (std::sqrt(norm2(normal)) / 6);
    for (auto v : f) {
      out.fluid[v] = out.fluid[v] + load;
      require(finite(out.fluid[v]), "invalid interface load");
    }
  }
  for (auto [u, v] : out.pairs)
    out.solid[v - 1] = out.fluid[u - 1] * (-1.);
  return out;
}
} // namespace eonmesh
