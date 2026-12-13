# MESH-32/33 — distributed topology and collective HDF5

This optional module consumes existing verified RCB rank shards
(`eonmesh partition SOURCE --parts P -o shards`). Launch exactly P MPI
processes. Every process reads only its own volume/boundary shards and
the small common receipt. The serial source partitioning step is unchanged.

```bash
mpiexec -n 4 python -m eonmesh.parallel_hdf5 export shards distributed
mpiexec -n 4 python -m eonmesh.parallel_hdf5 check shards distributed
```

Requires mpi4py and h5py built against parallel HDF5, matching the MPI
runtime. A serial h5py build is explicitly rejected; there is no silent
fallback. Use a shared filesystem for shard input and output.

Canonical global face tuples are hash-routed using typed int64 Alltoallv,
then compared by full tuple and opposite orientation. Return each
incident cell's neighbor identity, owner rank and region. Check
one-layer ghost cells against their owning ranks and reconstruct the
expected ghost set. A distributed node directory checks coordinates and
minimum incident owner rank. Global cell, node and physical-face IDs are
checked for unique dense ownership. No global cell/point/face gather.

The collective HDF5 schema is **EONMesh distributed-tet4 v1**, not
the EONSim native mesh/checkpoint format. Each group is rank concatenated,
with offsets in /rank_offsets/{nodes,cells,ghosts,faces}. All global IDs
are one-based, rank and face slots zero-based. /cells/adjacency is
[N,4,3] (neighbor global cell ID, rank, region), exterior sentinel
(0,-1,0). /faces/physical_faces columns are global face ID, three
oriented node IDs, BoundaryID, OtherSideID, OwnerCellID, NeighborCellID
(0 exterior), OwnerRegion. Nodes are stored only on their owner;
cell connectivity uses global IDs. AnatomyID is zero if absent. The
receipt identifies whether it is present.

Each rank writes only its own hyperslab with the MPI collective transfer
property. Ranks with no local records participate using empty selections for globally nonempty datasets. A globally zero-row dataset has no HDF5 storage address, so every rank skips its data transfer consistently while retaining the dataset and offsets.
The file is reopened collectively and every local array compared
exactly before atomic directory publication. Check reconstructs from
the source shards again. Hashing the entire published file is a
serial rank-zero streaming pass, not an in-memory gather. Receipts
are not signatures. The exchange rejects MPI count overflow; it does
not chunk >2^31-1 elements per process. This is distributed topology
construction and storage, not fully distributed mesh generation,
dynamic repartition, remeshing, or native EONSim solver I/O.
