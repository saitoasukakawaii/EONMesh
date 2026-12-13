# MESH-38: distributed complete edge-star bisection

Input is the existing checked RCB VTU shard set, not a serial global mesh.
Each process reads its own shard. The distributed face directory first
reconstructs original exact adjacency. Every owned cell sends all six
edge incidences, including unmarked cells, to a hash-routed directory.
The directory rejects exterior edges and invalid material/quality
candidates; the complete star is known even if it spans ranks. Each
cell votes for a single candidate under a common total priority. The
edge directory accepts a star only on unanimous incidence votes.
A rank-prefix cap limits the number of accepted stars. Existing cell
owners remain unchanged; new IDs are assigned by distributed prefix sums.
No global mesh or accepted-edge gather. The optional source-linked
marking JSON is replicated on every rank; omit it to consider all cells.

The mutation phase checks positive child geometry and exact parent
volume sums; then rebuilds node ownership, face adjacency, ghost
requests, material interfaces and all protected boundary faces.
Interface face subdivisions inherit physical tags and opposite
orientation. Duplicate coordinates and nonunique global IDs are
rejected. New midpoint identities are global, and exterior edges
(including interface rims) remain locked. One-pass disjoint stars,
no coarsening, no vertex movement or dynamic repartition. The output
is an EONMesh distributed-tet4 HDF5 plus collective lineage.h5 containing
parent cell IDs (one per owned output cell) and midpoint edge rows
(midpoint ID, original endpoint IDs). IDs are one-based.

```bash
mpiexec -n 4 python -m eonmesh.distributed_refine export shards refined --settings refine.json
mpiexec -n 4 python -m eonmesh.distributed_refine check shards refined --settings refine.json
```
Example settings: {"edge_policy":"both","max_edges":1000,"min_quality":0.01}.
Native MPI h5py required. The ordinary distributed export is unchanged.
Reopening output compares every local array; check repeats the topology
algorithm, not a PDE solve. Rank-prefix capping and ID allocation are
deterministic for a fixed partition, not guaranteed invariant under
rank-count changes. No native EONSim partition or restart support from
this schema yet. The global source partitioning remains a serial step.

## MESH-43: multi-round conflict resolution

Set `"max_rounds": 16` (default 1, maximum 256). Each round elects
complete disjoint edge stars using the same global priority. The owners
of newly reserved cells send conflict notifications back to the edge
directories. Every conflicting star is removed at all incident cells,
including remote ranks; surviving stars vote again. Cells reserved in
earlier rounds cannot participate again. A nonempty active conflict
 graph must make progress under a strict total order, otherwise abort.
Stop at the global edge budget, round budget or an exhausted graph.
The receipt records each round's active, accepted and removed counts.
All elections use original connectivity: this is a larger independent
set for a single conforming bisection pass, not repeated refinement of
newly created children. The original parent/midpoint lineage and
collective output contract are unchanged. Capped choices remain
rank-layout dependent, as in the original algorithm.
