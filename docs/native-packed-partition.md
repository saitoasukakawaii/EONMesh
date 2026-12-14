# MESH-40: collective native partition packaging

Requires a published EONMesh distributed Tet4 HDF5 mesh with the same MPI
communicator size; supports original, refined or rebalanced layout
receipts. No anatomical or mixed-element metadata. The input is verified
by digest, reconstructed ownership/face incidence, physical faces and
ghost adjacency.

```bash
mpiexec -n 4 python -m eonmesh.native_partition export refined native
mpiexec -n 4 python -m eonmesh.native_partition check refined native
mpiexec -n 4 eonsim -case target.json -partition native
```

The last command requires the new EONSim native packed reader. Node
coordinates and global algebra IDs are fetched by distributed directories.
Every vertex receives the complete cell region and exterior boundary tag
sets, including contributions from remote cells. All cell-induced pairs
are routed to row owners to reconstruct native CSR; interface triangles
are not exterior faces. The native local ordering is owned nodes then
ghost nodes, sorted by global ID within each group.

partition.h5 uses schema=[1,ranks], /data and /offsets groups with
rank-concatenated native v2 field arrays. MPI HDF5 collective writes and
readback occur on the same communicator. A separately defined layout
fingerprint binds source mesh identity and exact rank arrays. The solver
reader uses independent rank hyperslab I/O, not collective read. It
must not reuse legacy native checkpoint signatures. The old native
rank-file storage is unchanged; packed checkpoint export/import
integration and arbitrary-rank migration are future contracts.
