#include "eonmesh/interface.hpp"
#include "eonmesh/optimization.hpp"
#include "eonmesh/remesh.hpp"
#include "python_arrays.hpp"
#ifdef EONMESH_CDT
#include "eonmesh/delaunay.hpp"
#endif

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
      "refine_interface",
      [](py::array p, py::array t, py::array r, py::array f, py::array layer,
         py::array root, py::array level, py::array work, py::array initial,
         py::array ids, py::array proposals, double target, double max_slide,
         double weight_limit, Id passes, bool joint) {
        auto input = mesh(p, t, r);
        auto metric = read<double, 9>(f);
        ColumnLayout layout{read<Id>(layer), read<Id>(root), read<Id>(level),
                            read<Id>(work)};
        auto order = read<Id>(initial);
        auto cand = read<Id>(ids);
        auto xyz = read<double, 3>(proposals);
        InterfaceResult out;
        {
          py::gil_scoped_release release;
          out = refine_interface(
              std::move(input), metric, layout, std::move(order), cand, xyz,
              {target, max_slide, weight_limit, passes, joint});
        }
        return py::make_tuple(array(out.mesh.points), array(out.mesh.cells),
                              array(out.order), array(out.weights), out.slides,
                              out.cavities, out.exudations);
      },
      py::arg("points"), py::arg("cells"), py::arg("regions"),
      py::arg("metric"), py::arg("layer"), py::arg("root"), py::arg("station"),
      py::arg("work"), py::arg("order"), py::arg("candidates"),
      py::arg("positions"), py::arg("target"), py::arg("max_slide"),
      py::arg("weight_limit"), py::arg("passes"), py::arg("joint"));
#ifdef EONMESH_CDT
  m.def(
      "delaunay",
      [](py::array p, py::array f, Id region, double ratio, double volume,
         Id budget) {
        auto points = read<double, 3>(p);
        auto faces = read<Id, 3>(f);
        Mesh result;
        {
          py::gil_scoped_release unlock;
          result = delaunay(points, faces, region, ratio, volume, budget);
        }
        return py::make_tuple(array(result.points), array(result.cells));
      },
      py::arg("points"), py::arg("facets"), py::arg("region"),
      py::arg("radius_edge"), py::arg("max_volume"), py::arg("steiner_limit"));
#endif
  m.def(
      "remesh",
      [](py::array p, py::array t, py::array r, py::array locked, Id region,
         Id passes, double threshold, Id max_points, Id relax_passes) {
        auto input = mesh(p, t, r);
        auto locks = read<Id>(locked);
        RemeshResult result;
        {
          py::gil_scoped_release unlock;
          result = remesh(std::move(input), std::move(locks), region, passes,
                          threshold, max_points, relax_passes);
        }
        return py::make_tuple(
            array(result.mesh.cells), array(result.mesh.regions),
            result.flips32, result.flips44, result.expansions,
            array(result.mesh.points), result.insertions, result.cone_delta);
      },
      py::arg("points"), py::arg("cells"), py::arg("regions"),
      py::arg("locked"), py::arg("region"), py::arg("passes"),
      py::arg("threshold"), py::arg("max_points") = 0,
      py::arg("relax_passes") = 0);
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
         Id passes, double tilt, double target, bool reconnect,
         Id sliver_passes) {
        auto input = mesh(p, t, r);
        auto metric = read<double, 9>(field);
        ColumnLayout layout{read<Id>(layer), read<Id>(root), read<Id>(station),
                            read<Id>(work)};
        ColumnResult result;
        {
          py::gil_scoped_release release;
          result = optimize_columns(
              std::move(input), metric, layout,
              {passes, tilt, target, reconnect, sliver_passes});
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
      py::arg("target"), py::arg("reconnect"), py::arg("sliver_passes") = 0);
}
