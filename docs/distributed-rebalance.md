# MESH-39: distributed weighted Morton rebalance

Run with the same communicator size as a published distributed refinement:
```bash
mpiexec -n 4 python -m eonmesh.distributed_rebalance refined balanced --settings weights.json
```
Settings: {"region_weights":{"10":4,"20":1}}. Optional --costs file is
HDF5 with source_hdf5_sha256 attribute equal to refined/mesh.h5 digest,
and int64 cell_ids and cell_cost datasets in the refined rank layout.
Costs must be positive integers <=1e6. They may be supplied from
measurement, but the current qualification uses synthetic costs.

Owned node coordinates are fetched from distributed hash directories;
original face/ghost incidence is independently reconstructed. Quantize
cell centers in the global bounding box to 21-bit axes and form 63-bit
Morton keys. Sample-sort distributes key and cost records, then weighted
prefix sums determine new owners. Each rank sends its cells and needed
coordinates, and existing physical face records follow their owner cells.
Rebuild exact node ownership, face adjacency and ghost IDs; migrate
parent cell and midpoint-edge lineage. Preserve all global IDs and
geometry. Collective HDF5 readback and independent serial test compare
arrays exactly after global ID sorting.

No global mesh gather in the algorithm; only up to 64 key samples per
rank and scalar metadata are collected. Existing RCB input preparation
remains serial; rank count cannot change yet. Morton sorting is a
spatial candidate, not graph partition or guaranteed improvement in cut
faces. Report cost balance and cut changes, keep original artifact.
No automatic migration of native EONSim PETSc state or dynamic in-solve
partitioning. Rebalance outputs an independent candidate, not an
automatic overwrite of accepted state.
