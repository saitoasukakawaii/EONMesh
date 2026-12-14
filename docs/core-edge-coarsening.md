# CORE-03D — bounded multiround edge coarsening

This is a serial reference search around the independently checked CORE-03C directed edge contraction. It does not alter any physical solver.

```python
from eonmesh.edge_coarsening import coarsen_edges

result = coarsen_edges(
    points, cells, regions,
    max_edge_length=0.03,
    target_quality=0.4,
    min_quality=0.05,
    max_operations=10,
    max_attempts=100,
    tags=boundary_tags,
    protected_nodes=[],
)
```

The length limit uses the units of the input coordinates. Only edges of cells below the target mean ratio are considered. The exterior, material interfaces and caller-specified original vertices remain locked. Candidate edges are sorted by physical length and original vertex identities. The algorithm tries both directed contractions if necessary, commits at most one successful candidate per round, and rebuilds adjacency and quality before subsequent trials.

Every accepted directed operation must satisfy CORE-03C link, orientation, cavity-volume and quality constraints on the current mesh. The cumulative result also preserves original oriented boundary/interface identities and labels, and every region's original volume and minimum/P05/mean quality within the declared numerical tolerance. Failed candidates do not mutate the active mesh.

The operation report records original node IDs, changed/deleted original cell IDs, accepted operations, attempted directions, rejection reasons and termination status. These surviving IDs are not a conservative overlap map for transferred fields. The reference search is limited to 50,000 tetrahedra and 200 directed trials/operations. This is not distributed coarsening or a field-transfer qualification.

Five small regression methods cover two successful rounds, original-ID composition, determinism, unchanged source arrays, operation and attempt budgets, rejected candidates, protected nodes, and invalid controls. The manufactured two-star example reduces 14 tetrahedra to 8, with minimum mean ratio 0.069884 to 0.577237. Local tests use a small geometry-only harness, not an installed full repository checkout; full CI qualification is pending after CORE-03C.
