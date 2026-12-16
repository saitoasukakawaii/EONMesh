#include "eonmesh/gmsh.hpp"
#include <iostream>
using namespace eonmesh;
int main(int argc, char **argv) {
  require(argc == 2, "expected a two-solid BREP");
  gmsh::initialize();
  gmsh::option::setNumber("General.Terminal", 0);
  gmsh::option::setNumber("General.NumThreads", 1);
  gmsh::option::setNumber("Mesh.MeshSizeMax", .6);
  gmsh::model::add("solids");
  import_solids(argv[1]);
  auto model = mesh_solids({{1, 10}, {2, 20}},
                           {{3, 1}, {2, 2}, {6, 11}, {5, 12}, {4, 14}}, .001);
  auto a = analyze(model.mesh);
  require(a.faces.size() > model.patches.size(), "missing FSI interface");
  std::cout << "OCC Tet4 " << model.mesh.cells.size() << " interface "
            << a.faces.size() - model.patches.size() << "\n";
  gmsh::finalize();
}
