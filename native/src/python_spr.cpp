#include "eonmesh/optimization.hpp"
#include "python_arrays.hpp"

namespace py = pybind11;
using namespace eonmesh;
using namespace eonmesh::binding;

static py::dict summary(const SprStats &s) {
  py::dict report;
  report["seeds"] = s.seeds;
  report["searches"] = s.searches;
  report["states"] = s.states;
  report["limited"] = s.limited;
  report["cavities"] = s.cavities;
  report["replaced"] = s.replaced;
  report["over_four"] = s.over_four;

  return report;
}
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
        return py::make_tuple(array(out.cells), summary(s));
      },
      py::arg("points"), py::arg("cells"), py::arg("regions"),
      py::arg("metric"), py::arg("locked"), py::arg("max_seeds"),
      py::arg("max_vertices"), py::arg("max_states"), py::arg("target"));

  m.def(
      "optimize",
      [](py::array p, py::array t, py::array r, py::array metric,
         py::array locked, py::array fixed, Id seeds, Id vertices, Id states,
         double target, Id passes, bool reconnect, bool smooth) {
        auto input = mesh(p, t, r);
        auto tensors = read<double, 9>(metric);
        auto skip = read<Id>(locked);
        auto pins = read<Id>(fixed);
        OptimizedMesh result;
        {
          py::gil_scoped_release unlock;
          result = optimize_tets(
              std::move(input), tensors, skip, pins,
              {{seeds, vertices, states, target}, passes, reconnect, smooth});
        }
        py::list reports;
        for (const auto &item : result.sweeps) {
          auto counts = summary(item.search);
          counts["moves"] = item.moves;
          reports.append(counts);
        }
        return py::make_tuple(array(result.mesh.points),
                              array(result.mesh.cells), reports);
      },
      py::arg("points"), py::arg("cells"), py::arg("regions"),
      py::arg("metric"), py::arg("locked"), py::arg("fixed"),
      py::arg("max_seeds"), py::arg("max_vertices"), py::arg("max_states"),
      py::arg("target"), py::arg("passes"), py::arg("reconnect"),
      py::arg("smooth"));

  m.def(
      "columns",
      [](py::array p, py::array t, py::array r, py::array field,
         py::array layer, py::array root, py::array station, py::array work,
         Id passes, double tilt, double target, bool reconnect) {
        auto input = mesh(p, t, r);
        auto metric = read<double, 9>(field);
        ColumnLayout layout{read<Id>(layer), read<Id>(root), read<Id>(station),
                            read<Id>(work)};
        ColumnResult result;
        {
          py::gil_scoped_release release;
          result = optimize_columns(std::move(input), metric, layout,
                                    {passes, tilt, target, reconnect});
        }
        py::list sweeps;
        for (auto &entry : result.sweeps) {
          py::dict data;
          data["insertions"] = entry.insertions;
          data["moves"] = entry.moves;
          sweeps.append(data);
        }
        return py::make_tuple(array(result.mesh.points),
                              array(result.mesh.cells), array(result.order),
                              sweeps);
      },
      py::arg("points"), py::arg("cells"), py::arg("regions"),
      py::arg("metric"), py::arg("layer"), py::arg("root"), py::arg("station"),
      py::arg("work"), py::arg("passes"), py::arg("max_tilt_deg"),
      py::arg("target"), py::arg("reconnect"));
}
