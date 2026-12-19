#include "eonmesh/spr.hpp"
#include "python_arrays.hpp"

namespace py = pybind11;
using namespace eonmesh;
using namespace eonmesh::binding;

PYBIND11_MODULE(_eonmesh_spr, m) {
  m.def(
      "reconnect",
      [](py::array p, py::array t, py::array r, py::array metric,
         py::array locked, Id seeds, Id vertices, Id states, double target) {
        auto input = mesh(p, t, r);
        auto tensors = read<double, 9>(metric);
        auto skip = read<Id>(locked);
        SprResult out;
        {
          py::gil_scoped_release unlock;
          out =
              spr_pass(input, tensors, skip, {seeds, vertices, states, target});
        }
        const auto &s = out.stats;
        py::dict report;
        report["seeds"] = s.seeds;
        report["searches"] = s.searches;
        report["states"] = s.states;
        report["limited"] = s.limited;
        report["cavities"] = s.cavities;
        report["replaced"] = s.replaced;
        report["over_four"] = s.over_four;
        return py::make_tuple(array(out.cells), report);
      },
      py::arg("points"), py::arg("cells"), py::arg("regions"),
      py::arg("metric"), py::arg("locked"), py::arg("max_seeds"),
      py::arg("max_vertices"), py::arg("max_states"), py::arg("target"));
}
