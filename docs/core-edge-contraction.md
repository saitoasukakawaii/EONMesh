# CORE-03C — conservative interior edge contraction

The new array API extends the degree-four interior vertex coarsener to
a directed general interior edge contraction. It does not require a
previous refinement history or a four-cell star.

    from eonmesh.edge_contraction import audit_link, contract_edge

    topology = audit_link(cells, (keep_node, remove_node))
    result = contract_edge(points, cells, regions,
                           (keep_node, remove_node),
                           tags=boundary_tags, min_quality=0.05)

All IDs are zero based. Boundary tags, when supplied, must follow the
face order returned by quality.analyze for the original mesh.

Acceptance requirements:

- Both endpoints are interior vertices. Exterior and material interface
  vertices and caller-supplied protected_nodes are locked.
- The complete union of incident tetrahedra is within one material.
- Each endpoint link is a triangulated two-sphere (closed manifold
  edge incidence, connectedness, Euler characteristic 2 and a simple
  cyclic link at every link vertex). The edge link is one simple cycle.
- The intersection of the two vertex links equals the edge link as
  full simplicial complexes, including edges and triangles, not only
  sets of neighboring vertices.
- Delete the tetrahedra incident to both endpoints and replace the
  removed endpoint by the surviving endpoint in the rest of its star.
  Keep original connectivity orientation; do not reorder an inverted
  replacement tetrahedron to make its signed volume positive.
- The oriented cavity boundary and integrated volume remain unchanged,
  the cavity minimum quality improves, all replacement cells meet
  min_quality and cavity mean quality does not decrease.
- Revalidate the entire mesh, the merged vertex link, original
  oriented material/exterior boundary triangles and optional tags,
  and each region's volume and minimum/P05/mean quality.

The returned point_ids and cell_ids identify surviving original
points and tetrahedra. Changed tetrahedra retain their input identity
but their support is different, so cell_ids is not a field transfer
map. A general contraction is not necessarily a nested coarsening.
No physical field, restart, or history transfer is certified.

The operation returns new arrays or raises ContractionRejected;
inputs are unchanged. The reference implementation handles one explicit
edge at a time, with a 500000-cell mesh cap and configurable incident
star budget. It is not a parallel, multiround or automatic collapse
optimizer. Anatomical subdivisions not represented by the input region
array must be protected separately. The input must already be embedded
and conforming; this is not a global intersection certificate.

Six regression tests cover a manufactured interior contraction from
seven to four cells, exact original boundary and tags, caller locks,
material and quality rejection, a full-link counterexample, and
invalid input. The manufactured case reverses an edge split at 2% of
the original edge length; the independently calculated minimum mean
ratio is approximately 0.069884 before and 0.577237 after. These are
synthetic geometry values, not performance data on patient meshes.

All new package-level tests require successful CI before qualification.
