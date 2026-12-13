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

## MESH-45: joint computation/communication selection

Optional selection object (default absent retains single Morton behavior):
```json
{"region_weights":{"10":1,"20":1},"selection":{"max_cut_growth":0.1,
 "max_migration_fraction":0.75,"min_peak_reduction":0.05,
 "communication_weight":0.25,"migration_weight":0.05}}
```
Evaluate six axis permutations of the existing weighted Morton sort.
Distributed cell-ID directories predict exact adjacent-cell assignments
and count each cut face once. Before moving any coordinates, require
nonempty ranks, sufficient peak integer cost improvement, bounded cut
and migration growth, and a strictly lower normalized joint score
(peak/old peak + communication_weight * cuts/max(old cuts,1) +
migration_weight * moved/total cells). Select the minimum eligible score
with deterministic tie-breaking; if none passes, retain original owners.
After migration, independently compare actual loads, cuts and migrated
cell counts to the prediction. Report every candidate and rejection reason.
This is an explicit heuristic using cut faces as a communication proxy;
not a measured MPI runtime model or graph-partition optimality guarantee.
