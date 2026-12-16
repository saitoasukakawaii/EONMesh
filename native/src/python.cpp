#include "eonmesh/adapt.hpp"
#include "eonmesh/construction.hpp"
#include "eonmesh/core.hpp"
#include "eonmesh/editor.hpp"
#include "eonmesh/geometry.hpp"
#include "eonmesh/medical.hpp"
#include "eonmesh/mixed.hpp"
#include "eonmesh/parallel.hpp"
#include "eonmesh/transfer.hpp"
#include <cstring>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;
using namespace eonmesh;
using namespace pybind11::literals;

template <class T, size_t N = 1> auto read(py::array a) {
  using Row = std::conditional_t<N == 1, T, std::array<T, N>>;
  static_assert(sizeof(Row) == sizeof(T) * N);
  require(a.ndim() == (N == 1 ? 1 : 2) && (N == 1 || a.shape(1) == N),
          "invalid array shape");
  auto kind = a.dtype().kind();
  require(kind == 'i' || kind == 'u' ||
              (kind == 'f' && std::is_same_v<T, double>),
          "invalid array dtype");
  auto buf =
      py::array_t<T, py::array::c_style | py::array::forcecast>::ensure(a);
  require(bool(buf), "cannot convert input");
  std::vector<Row> out(a.shape(0));
  if (!out.empty())
    std::memcpy(out.data(), buf.data(), out.size() * sizeof(Row));
  return out;
}
Mesh mesh(py::array p, py::array t, py::array r) {
  return {read<double, 3>(p), read<Id, 4>(t), read<Id>(r)};
}
template <class T> auto array(const std::vector<T> &v) {
  py::array_t<T> a(v.size());
  std::copy(v.begin(), v.end(), a.mutable_data());
  return a;
}
template <class T, size_t N>
auto array(const std::vector<std::array<T, N>> &v) {
  py::array_t<T> a({py::ssize_t(v.size()), py::ssize_t(N)});
  if (!v.empty())
    std::memcpy(a.mutable_data(), v.data(), v.size() * N * sizeof(T));
  return a;
}
PYBIND11_MODULE(_eonmesh, m) {
  m.def("cad_mesh", [](py::array ids, py::array p, py::array t, py::array r,
                       py::array f, py::array tags, double scale) {
    auto nodes = read<Id>(ids);
    auto points = read<double, 3>(p);
    auto cells = read<Id, 4>(t);
    auto labels = read<Id>(r);
    auto faces = read<Id, 3>(f);
    auto patches = read<Id>(tags);
    CadMesh out;
    {
      py::gil_scoped_release release;
      out = cad_mesh(nodes, points, std::move(cells), std::move(labels), faces,
                     patches, scale);
    }
    py::dict boundary;
    for (auto [key, value] : out.patches)
      boundary[py::make_tuple(key[0], key[1], key[2])] = value;
    return py::make_tuple(array(out.mesh.points), array(out.mesh.cells),
                          array(out.mesh.regions), boundary);
  });
  m.def("orient_surface", [](py::array f, size_t n) {
    auto faces = read<Id, 3>(f);
    std::map<Id, Id> rim;
    {
      py::gil_scoped_release release;
      rim = orient_surface(faces, n);
    }
    return py::make_tuple(array(faces), rim);
  });
  m.def("cap", [](py::array nodes, py::array uv) {
    auto loop = read<Id>(nodes);
    auto p = read<double, 2>(uv);
    std::vector<Face> out;
    {
      py::gil_scoped_release release;
      out = triangulate(loop, p);
    }
    return array(out);
  });
  m.def("wall_normals", [](py::array p, py::array f, py::array ids,
                           py::array rim, py::array normal, int smoothing) {
    auto points = read<double, 3>(p);
    auto faces = read<Id, 3>(f);
    auto nodes = read<Id>(ids), constraints = read<Id>(rim);
    auto planes = read<double, 3>(normal);
    Points out;
    {
      py::gil_scoped_release release;
      out = wall_normals(points, faces, nodes, constraints, planes, smoothing);
    }
    return array(out);
  });
  m.def("split_layer", [](py::array f, py::array lo, py::array hi) {
    auto faces = read<Id, 3>(f);
    auto lower = read<Id>(lo), upper = read<Id>(hi);
    LayerStep step;
    {
      py::gil_scoped_release release;
      step = split_layer(faces, lower, upper);
    }
    return py::make_tuple(array(step.wedges), array(step.cells));
  });
  m.def("from_medimage", [](py::array p, py::array c, py::array a, py::array f,
                            py::array t, double scale) {
    auto points = read<double, 3>(p);
    auto cells = read<Id, 4>(c);
    auto anatomy = read<Id>(a);
    auto faces = read<Id, 3>(f);
    auto tags = read<Id>(t);
    LabelledTet result;
    {
      py::gil_scoped_release release;
      result = from_medimage(std::move(points), std::move(cells),
                             std::move(anatomy), faces, tags, scale);
    }
    py::dict patches;
    for (const auto &[face, tag] : result.patches)
      patches[py::make_tuple(face[0], face[1], face[2])] = tag;
    return py::make_tuple(array(result.mesh.points), array(result.mesh.cells),
                          array(result.mesh.regions), patches,
                          array(result.anatomy));
  });
  m.def("max_threads", &max_threads);
  m.def("intersection_volume", &intersection_volume);
  m.def("nested", [](py::array p, py::array t, py::array r, py::array q,
                     py::array c, py::array s, py::array parent) {
    auto old = mesh(p, t, r), next = mesh(q, c, s);
    auto ids = read<Id>(parent);
    Interpolation result;
    {
      py::gil_scoped_release release;
      result = nested(old, next, ids);
    }
    return py::make_tuple(array(result.nodes), array(result.weights));
  });
  m.def("interpolate", [](py::array t, py::array w, py::array a, size_t width) {
    Interpolation map{read<Id, 4>(t), read<double, 4>(w)};
    auto v = read<double>(a);
    Field b;
    {
      py::gil_scoped_release release;
      b = interpolate(map, v, width);
    }
    return array(b);
  });
  m.def("remap", [](py::array i, py::array j, py::array overlap, py::array av,
                    py::array bv, py::array ar, py::array br, py::array a,
                    size_t width, double tol) {
    auto x = read<Id>(i), y = read<Id>(j), r = read<Id>(ar), s = read<Id>(br);
    auto w = read<double>(overlap), v = read<double>(av), u = read<double>(bv),
         values = read<double>(a);
    Field b;
    {
      py::gil_scoped_release release;
      b = remap(x, y, w, v, u, r, s, values, width, tol);
    }
    return array(b);
  });
  m.def("match",
        [](py::array p, py::array f, py::array q, py::array g, double tol) {
          Trace a{read<double, 3>(p), read<Id, 3>(f)},
              b{read<double, 3>(q), read<Id, 3>(g)};
          std::vector<Pair> pairs;
          {
            py::gil_scoped_release release;
            pairs = match(a, b, tol);
          }
          return array(pairs);
        });
  m.def("transfer_load", [](py::array p, py::array f, py::array q, py::array g,
                            py::array load, double tol) {
    Trace a{read<double, 3>(p), read<Id, 3>(f)},
        b{read<double, 3>(q), read<Id, 3>(g)};
    auto values = read<double, 3>(load);
    Exchange out;
    {
      py::gil_scoped_release release;
      out = transfer_load(a, b, values, tol);
    }
    return py::make_tuple(array(out.fluid), array(out.solid), array(out.pairs));
  });
  m.def("lengths", [](py::array p, py::array m, py::array e) {
    auto xyz = read<double, 3>(p);
    auto field = read<double, 9>(m);
    auto edges = read<Id, 2>(e);
    std::vector<double> v;
    {
      py::gil_scoped_release release;
      v = lengths(xyz, field, edges);
    }
    return array(v);
  });
  m.def("gradation", [](py::array m, py::array e, py::array fixed, double limit,
                        int passes) {
    auto field = read<double, 9>(m);
    auto edges = read<Id, 2>(e);
    auto locks = read<Id>(fixed);
    Graded g;
    {
      py::gil_scoped_release release;
      g = gradation(std::move(field), edges, locks, limit, passes);
    }
    return py::make_tuple(array(g.logs), g.peaks);
  });
  m.def("adapt", [](py::array p, py::array t, py::array r, py::array m,
                    py::array marked, double threshold, Id budget, double floor,
                    std::string policy) {
    auto data = mesh(p, t, r);
    auto field = read<double, 9>(m);
    auto ids = read<Id>(marked);
    Refinement q;
    {
      py::gil_scoped_release release;
      q = adapt(data, field, ids, threshold, budget, floor, policy);
    }
    return py::dict(
        "points"_a = array(q.mesh.points), "cells"_a = array(q.mesh.cells),
        "regions"_a = array(q.mesh.regions), "parent"_a = array(q.parent),
        "edges"_a = array(q.edges), "lengths"_a = array(q.lengths),
        "conflicts"_a = q.conflicts, "rejected"_a = q.invalid);
  });
  m.def("optimize", [](py::array p, py::array t, py::array r, py::array fixed,
                       double target, Id passes, Id visits, double floor,
                       double angle) {
    auto data = mesh(p, t, r);
    auto locks = read<Id>(fixed);
    Repair q;
    {
      py::gil_scoped_release release;
      q = optimize(data, locks, target, passes, visits, floor, angle);
    }
    return py::make_tuple(array(q.points), q.visited, q.accepted, q.passes);
  });
  m.def("extrude",
        [](py::array p, py::array f, py::array d, int n, double growth) {
          auto x = read<double, 3>(p);
          auto faces = read<Id, 3>(f);
          auto lift = read<double, 3>(d);
          LayerMesh mesh;
          {
            py::gil_scoped_release release;
            mesh = extrude(x, faces, lift, n, growth);
          }
          return py::make_tuple(array(mesh.points), array(mesh.wedges));
        });
  m.def("mixed", [](py::array p, py::array t, py::array w, py::array y) {
    auto x = read<double, 3>(p);
    auto tet = read<Id, 4>(t);
    auto wedge = read<Id, 6>(w);
    auto pyramid = read<Id, 5>(y);
    MixedAudit a;
    {
      py::gil_scoped_release release;
      a = mixed(x, tet, wedge, pyramid);
    }
    py::dict minima;
    if (!tet.empty())
      minima["tet4_mean_ratio"] = a.tet;
    if (!wedge.empty())
      minima["wedge6_jacobian"] = a.wedge;
    if (!pyramid.empty())
      minima["pyramid5_reduced_scaled_jacobian"] = a.pyramid;
    py::tuple rows(a.faces.size());
    size_t j = 0;
    for (auto &f : a.faces)
      rows[j++] =
          py::make_tuple(py::tuple(py::cast(f.nodes)), f.owner, f.neighbor);
    return py::dict("volumes"_a = array(a.volumes), "minima"_a = minima,
                    "faces"_a = rows);
  });
  m.def("elevate", [](py::array p, py::array t, py::array r) {
    auto data = mesh(p, t, r);
    QuadraticMesh q;
    {
      py::gil_scoped_release release;
      q = elevate(data);
    }
    return py::make_tuple(array(q.points), array(q.cells));
  });
  m.def("tet10", [](py::array p, py::array c, double floor) {
    auto x = read<double, 3>(p);
    auto cells = read<Id, 10>(c);
    std::vector<Bounds> bounds;
    {
      py::gil_scoped_release release;
      bounds = tet10(x, cells, floor);
    }
    std::vector<double> lo, hi, sample;
    std::vector<int8_t> status;
    for (auto b : bounds) {
      lo.push_back(b.lower);
      hi.push_back(b.upper);
      sample.push_back(b.sampled);
      status.push_back(b.status);
    }
    return py::make_tuple(array(lo), array(hi), array(sample), array(status));
  });
  py::class_<Editor>(m, "Editor")
      .def(py::init([](py::array p, py::array t, py::array r, py::array locks,
                       py::array tags, size_t budget) {
        auto data = mesh(p, t, r);
        auto protected_ids = read<Id>(locks), labels = read<Id>(tags);
        py::gil_scoped_release release;
        return Editor(std::move(data), std::move(protected_ids),
                      std::move(labels), budget);
      }))
      .def("split", &Editor::split, py::arg("u"), py::arg("v"),
           py::arg("floor") = .01)
      .def("collapse", &Editor::collapse, py::arg("keep"), py::arg("remove"),
           py::arg("floor") = .05)
      .def("flip23", &Editor::flip23, py::arg("face"), py::arg("floor") = .01,
           py::arg("improve") = true)
      .def("flip32", &Editor::flip32, py::arg("u"), py::arg("v"),
           py::arg("floor") = .01, py::arg("improve") = true)
      .def("flip44", &Editor::flip44, py::arg("u"), py::arg("v"), py::arg("a"),
           py::arg("b"), py::arg("floor") = .01)
      .def("undo", &Editor::undo)
      .def_property_readonly("depth", &Editor::depth)
      .def("snapshot", [](const Editor &e) {
        auto s = e.snapshot();
        return py::dict(
            "points"_a = array(s.mesh.points), "cells"_a = array(s.mesh.cells),
            "regions"_a = array(s.mesh.regions),
            "point_ids"_a = array(s.point_ids),
            "cell_ids"_a = array(s.cell_ids), "tags"_a = array(s.tags));
      });
  m.def("orient3d", &orient3d);
  m.def("insphere", &insphere);
  m.def("intersects", &intersects);
  py::class_<Surface>(m, "Surface")
      .def(py::init([](py::array p, py::array f) {
        auto xyz = read<double, 3>(p);
        auto faces = read<Id, 3>(f);
        py::gil_scoped_release release;
        return Surface(xyz, std::move(faces));
      }))
      .def("project",
           [](const Surface &s, py::array p) {
             auto xyz = read<double, 3>(p);
             std::vector<Vec> y;
             {
               py::gil_scoped_release release;
               y = s.project(xyz);
             }
             return array(y);
           })
      .def(
          "collisions",
          [](const Surface &s, size_t limit) {
            std::vector<std::array<Id, 2>> pairs;
            {
              py::gil_scoped_release release;
              pairs = s.collisions(limit);
            }
            return array(pairs);
          },
          py::arg("limit") = 100000);
  m.def("analyze", [](py::array p, py::array t, py::array r, bool topology,
                      double floor) {
    auto data = mesh(p, t, r);
    Audit a;
    {
      py::gil_scoped_release release;
      a = analyze(data, topology, floor);
    }
    return py::make_tuple(array(a.volumes), array(a.ratios), array(a.faces),
                          array(a.owners), array(a.neighbors), array(a.offsets),
                          array(a.incident), array(a.adjacent));
  });
}
