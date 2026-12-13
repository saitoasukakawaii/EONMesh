# MESH-15/16: portable Tet4 partition and topology scaling

```bash
eonmesh partition out/mesh --parts 8 -o out/partition
eonmesh partition-check out/mesh out/partition
```

Recursive coordinate bisection gives deterministic balanced cell counts (the
difference is at most one) using cell centroids. It is not a graph-cut optimizer.
Each partition's volume VTU contains its owned cells and one face-adjacent ghost
layer, with one-based global cell/node IDs, zero-based owner ranks, region,
optional anatomy and VTK duplicate-cell ghost flags. Point ownership is the
minimum incident cell owner. Physical boundary files contain global face IDs,
labels and owner/neighbour cell IDs; neighbour 0 means exterior. A cross-rank
fluid-solid interface is visible on both participating ranks. These files are
portable inspection/preparation artifacts; native EONSim MPI ingestion, load
balance by DOFs and METIS quality remain separate work.

The checker reconstructs the partition and compares every file's coordinates,
topology, ownership and labels to the verified original bundle. The source
manifest and all output hashes are recorded. No data are uploaded.

For domain topology checks with at least 10,000 cells/triangles, SciPy's sparse
graph component solver is used when available, with the original dependency-free
union-find otherwise. This removes a Python traversal for large graphs; actual
wall-time and peak-memory improvement must be measured on large meshes.
