#pragma once
#include "eonmesh/core.hpp"
#include <cstring>
#include <pybind11/numpy.h>

namespace eonmesh::binding {
namespace py = pybind11;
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
inline Mesh mesh(py::array p, py::array t, py::array r) {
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

} // namespace eonmesh::binding
