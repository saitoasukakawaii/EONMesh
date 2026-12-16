#include <eonmesh/core.hpp>
#ifdef CHECK_MPI
#include <eonmesh/distributed.hpp>
#endif
int main(int argc, char **argv) {
  using namespace eonmesh;
  Mesh m{{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, {{0, 1, 2, 3}}, {10}};
  if (analyze(m).faces.size() != 4)
    return 1;
#ifdef CHECK_MPI
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  distributed::Shard local;
  if (!rank)
    local.push_back({0,
                     10,
                     m.cells[0],
                     {m.points[0], m.points[1], m.points[2], m.points[3]},
                     {1, 1, 1, 1}});
  auto audit = distributed::topology(MPI_COMM_WORLD, local);
  MPI_Finalize();
  if (audit.cells != 1 || audit.exterior != 4)
    return 2;
#endif
}
