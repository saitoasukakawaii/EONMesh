#include "eonmesh/core.hpp"
#include "eonmesh/editor.hpp"
#include "eonmesh/geometry.hpp"
#include "eonmesh/mixed.hpp"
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
