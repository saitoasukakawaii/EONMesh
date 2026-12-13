# MESH-08/14: targeted quality diagnostics and wall normal weighting

```bash
eonmesh hotspots out/mesh --threshold 0.15 --limit 20
eonmesh metric-check out/anisotropic-mesh
eonmesh batch examples/branch-normal-sweep.json -o out/normals --cache local-cache
```

Hotspots reconstructs the Tet4 geometry and returns low-quality counts by
material region, the number of those cells whose four vertices are locked by
the repair policy, and the worst cells with global 1-based cell/node IDs,
SI centroids, dihedral angles, and exterior/interface vertex contacts.
A reported patch tag means a boundary face shares at least one cell vertex;
it need not be a face of that cell. This is a diagnosis, not proof that all
movable cells can be improved. Hybrid bundles use their Tet4 companion.

The existing wall area-weighted normal remains the default. Setting
`wall.normal_weighting: "angle"` uses the corner angle times each incident
unit face normal instead of triangle area. For the same planar face split
through a vertex this removes a triangulation-dependent weighting bias.
Smoothing remains explicitly controlled; the port-plane projection,
requested thickness, collision and Jacobian checks are unchanged. Netgen
and TetGen candidates are evaluated on the same input geometry. Unsafe
candidates must remain rejected. The sweep is not a promise of improvement.

Metric-check independently evaluates each Tet4 with a target tensor frozen
at its centroid, using recipe length units. For a positive metric M,
`q_M = 12 (3 V sqrt(det M))^(2/3) / sum_edges(e^T M e)`. An equilateral
tetrahedron in metric space has q_M=1. Edge lengths are six per element,
including repeated shared edges; the 0.7–1.4 interval is an exploratory
diagnostic, not an MMG or FE acceptance standard. Guarded adaptations retain
before/candidate snapshots, so the rejected candidate can be compared with
the selected output. Without snapshots only the selected mesh is assessed.
No change to the existing Euclidean quality guard or volume limits. This
does not establish a PDE error estimator or solver convergence.
