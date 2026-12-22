#include "eonmesh/gmsh.hpp"
#include <iostream>
using namespace eonmesh;
int main(int argc, char **argv) {
  require(argc == 2, "expected a two-solid BREP");
  gmsh::initialize(0, nullptr, false);
  constexpr bool parallel = GMSH_API_VERSION_MAJOR >= 5;
  constexpr int threads = parallel ? 2 : 1;
  gmsh::option::setNumber("General.Terminal", 0);
  gmsh::option::setNumber("General.NumThreads", threads);
  gmsh::option::setNumber("Mesh.MaxNumThreads3D", threads);
  gmsh::option::setNumber("Mesh.Algorithm3D", parallel ? 11 : 1);
  gmsh::option::setNumber("Mesh.MeshSizeMax", .6);
  gmsh::model::add("solids");
  import_solids(argv[1]);
  gmsh::logger::start();
  auto model = mesh_solids({{1, 10}, {2, 20}},
                           {{3, 1}, {2, 2}, {6, 11}, {5, 12}, {4, 14}}, .001);
  std::vector<std::string> messages;
  gmsh::logger::get(messages);
  gmsh::logger::stop();
  if (parallel) {
    // A fallback to del3d leaves the requested algorithm option unchanged.
    require(!messages.empty(), "empty Gmsh log");
    for (const auto &message : messages)
      require(message.find("back to Delaunay (del3d)") == std::string::npos,
              "pdel3d fell back to serial Delaunay");
  }
  auto a = analyze(model.mesh);
  require(a.faces.size() > model.patches.size(), "missing FSI interface");
  std::cout << "Gmsh " << GMSH_API_VERSION << (parallel ? " pdel3d" : " del3d")
            << " OCC Tet4 " << model.mesh.cells.size() << " interface "
            << a.faces.size() - model.patches.size() << "\n";
  gmsh::finalize();
}
