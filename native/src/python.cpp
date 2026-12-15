#include "eonmesh/core.hpp"
#include "eonmesh/geometry.hpp"
#include <cstring>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;
using namespace eonmesh;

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
