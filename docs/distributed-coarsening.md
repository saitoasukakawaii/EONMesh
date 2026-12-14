# MESH-44: reversible distributed edge-star coarsening

Initial scope: one verified disjoint-edge-star refinement pass, original
RCB shards and same communicator. Restore complete selected stars; never
collapse an arbitrary edge or remove just a child of a star. The original
refinement is replayed with its recorded settings and marking file and
all mesh/lineage HDF5 hyperslabs checked. The new output is independent;
original shards and refined artifact are immutable.

Example settings:
```json
{"source_refinement_sha256":"<sha256 of refinement.json>",
 "remove_midpoint_ids":[1234,1237]}
```
Use remove_all=true instead for the full inverse. IDs refer to original
inserted midpoint IDs (not a cell ID). Directory queries recover original
endpoints and compact surviving midpoint IDs without a global mesh
gather. Original parent IDs are retained; surviving child IDs are
reassigned densely. Exact parent bisection, regional volumes, physical
face subdivisions, ownership, adjacency and ghost consistency are
reconstructed. A full inverse checks every original array exactly.
```bash
mpiexec -n 4 python -m eonmesh.distributed_coarsen export shards refined coarse --settings inverse.json
mpiexec -n 4 python -m eonmesh.distributed_coarsen check shards refined coarse --settings inverse.json
```
If the original refinement used marks, supply the same --marking file.
The output is geometry-only mesh.h5, lineage.h5, coarsening.json;
arbitrary coarsening, rebalanced original lineage, multigeneration
hierarchies, field restriction/conservation of a newly evolved solution
and native solver restart on a coarsened mesh are not implemented.
