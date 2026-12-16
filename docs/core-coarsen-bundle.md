# CORE-03B — verified interior coarsening bundle and P0 restriction

Build on the CORE-03 bounded degree-four interior-node coarsener. This
stage publishes an immutable derived Tet4 bundle rather than only returning
arrays. It does not perform arbitrary edge collapse or physical state repair.

    python -m eonmesh.coarsen_bundle export source coarse --settings coarsen.json
    python -m eonmesh.coarsen_bundle check source coarse

Example settings (zero-based original node indices):

    {"nodes": null, "protected_nodes": [], "min_quality": 0.05, "max_operations": 1000}

Use null for all eligible vertices, or a list of explicit candidate nodes.
Original region and exterior interface vertices are protected in addition
to protected_nodes. Source mesh must be a verified pure Tet4 bundle with
no anatomical cell metadata, hybrid or prism sidecar. The existing
500000-cell limit remains in force.

Output:

- mesh/ — verified coarse EONMesh bundle
- mesh.npz and recipe.json — explicit SI Tet4 exchange and build recipe
- lineage.npz — point_ids (coarse to original points), cell_map (fine to
  coarse cells), both zero based
- coarsening.json — source and output manifest hashes, exchange and lineage
  hashes, recorded operations and reconstructed quality/volume summaries

Before publication, reconstruct the recorded complete same-material stars,
check protected vertices, strict simplex subdivision, nonoverlap,
orientation, quality gains, exact physical triangles and tags, regional
volume/quality, domain topology and interface pairing. Verify the original
fine cells are nested children of the resulting coarse cells using
barycentric containment and per-parent volume coverage. The replay uses
the selected operation list; it does not rerun the optimizer. Re-read the
published mesh and compare every lineage ID. Hash checks are not a
substitute for independent geometric checks. No existing destination is
overwritten.

For cell-average data in original fine-cell order:

    from eonmesh.coarsen_bundle import restrict_cell_averages
    coarse_values = restrict_cell_averages("source", "coarse", fine_values)

The API re-verifies the source and derived bundles, then uses the existing
nested P0 restriction and checks every coarse-cell integral. It supports
scalar and component arrays; no nodal interpolation, ALE history,
arbitrary nonnested projection, or native FSI restart is implied.

Five regression tests cover actual bundle publication and readback,
constant/component P0 conservation, protected no-op, independent replay
without rerunning candidate search, forged lineage even with updated hash,
forged star/protected-node receipts, and refusal to overwrite. All new
tests require CI execution before qualification.
