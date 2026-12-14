# CORE-02–04: angle-aware Tet4 repair, local coarsening and metric gradation

These are geometry-only increments. They do not solve or change the
discrete fluid/solid equations.

## CORE-02 and CORE-10 — angular quality

The bounded-memory dihedral kernel normalizes each Tet4 locally before
calculating face normals. The six interior angles use atan2 rather than
arccos. It rejects nonpositive or unresolved geometry. The angle margin
is min(min(dihedral), 180 - max(dihedral)) in degrees. Hotspot diagnostics
use this kernel; no output angle convention changes.

An optional recipe field enables angular marking and guarded relocation:

    "repair": {"target": 0.45, "angle_target_deg": 15, "passes": 3}

The geometric relocation evaluates both mean ratio and angular margin
on the incident star. Neither sorted lower-tail cumulative distribution
may degrade; the worst normalized quality target must improve. Global
verification reconstructs both material distributions and relative volume
limits. Physical-region and anatomy interfaces are locked together, even
if the supplied anatomy labels do not refine the physical region labels.
This is a conservative fixed-topology repair, not a guarantee of removing
every sliver or untangling invalid input. The original policy remains the
default when no angle target is supplied.

## CORE-03 — interior degree-four vertex coarsening

    from eonmesh.interior_coarsen import coarsen
    result = coarsen(points, cells, regions, protected_nodes=[...])

Only a complete four-Tet4 star that subdivides a single tetrahedron can
be replaced by its original four outer vertices. A strict barycentric
interior test, same material, protected node exclusions, exact oriented
cavity boundary, relative volume and improved local quality are required.
Nonoverlapping candidates are selected deterministically and the entire
batch is rolled back on regional minimum/P05/mean degradation.
Original boundary and interface triangles are independently checked
using the old point IDs. The zero-based point_ids and cell_map arrays
describe compaction and old-to-new cell lineage. Input arrays are not
modified. This serial reference path is limited to 500000 cells. It
does not implement general edge contraction, anatomy label transport,
bundle publication, solution restriction or MPI coarsening.

## CORE-04 — graph-based anisotropic gradation

    from eonmesh.metric_gradation import smooth
    candidate, receipt = smooth(metrics, edges, factor=1.3, fixed_nodes=[...])

Input tensors must obey the existing symmetric positive-definite
contract. Unique undirected graph edges have an explicit Frobenius
log-metric jump limit 2 log(factor). Simultaneous edge projections
preserve fixed vertices and reject a candidate that does not converge
or exceeds the total per-node log-change budget. The exp/log round-trip
is re-audited. The result may refine or coarsen a metric; this is a
log-Euclidean regularization, not the MMG gradation implementation or
a Loewner-order guarantee for arbitrary noncommuting tensors. This is
a standalone array API, not yet integrated into the MMG recipe.

Ten geometry tests cover scale/angle resolution, chunk invariance,
relocation, material locking, coarsening lineage, operation budgets,
metric anchors and failure gates. Full CI qualification is required.
