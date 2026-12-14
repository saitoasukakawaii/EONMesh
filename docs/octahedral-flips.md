# MESH-CORE-01: conservative octahedral 4-to-4 flips

The existing Tet4 cavity improvement supports 2-to-3 and 3-to-2
bipyramid operations. An additional opt-in 4-to-4 operation changes
the internal diagonal of a strictly convex octahedron, without moving
points or changing the number of tetrahedra.

Use the existing flips transform with configuration:

    {"target": 0.45, "min_quality": 0.01, "enable_44": true}

The array API is eonmesh.cavity.improve(points, cells, regions, config).
The default remains the original 2-to-3 / 3-to-2 search.

Eligibility and acceptance:

- Exactly four positive Tet4 cells incident to one edge, with six
  distinct vertices and a simple four-cycle in the edge link.
- All four cells have the same region; the complete edge star is
  replaced. No physical/material interface is retriangulated.
- Eight outward triangles strictly support the convex hull of the six
  vertices. Local plane distances are scaled and must be negative for
  all nonface vertices; uncertain, coplanar and nonconvex cases are
  rejected. This is a conservative floating-point gate, not an exact
  predicate for arbitrary cavities.
- Evaluate both alternate diagonals, rejecting a diagonal already
  present elsewhere. Require the same oriented cavity boundary,
  regional volume conservation, positive cell volumes, a strictly
  higher minimum mean ratio, and no reduction in cavity mean ratio.
- Existing disjoint vertex selection, pass and operation budgets, and
  regional minimum/P05/mean quality gates remain unchanged.
- The transform receipt rechecks the ring, convexity, complete edge
  star, outside incidence and recorded quality gain without rerunning
  the global optimization. Existing source hashes, protected triangle
  labels, geometry and domain topology verification still apply.

A manufactured elongated octahedron with semiaxes 1, 2, 3 has four
equal initial mean ratios of approximately 0.45544 for the long
diagonal. The shorter alternate diagonal has ratios approximately
0.84305 at the same volume and cell count. Both values follow directly
from the mean-ratio formula on these coordinates; no production mesh
performance or general quality improvement is inferred.

Run python -m unittest -v tests.test_cavity44 tests.test_pareto_cavity.
The new tests cover deterministic diagonal selection, boundary and
volume preservation, default compatibility, material protection,
concave and malformed rings, and forged replay/edge conflicts.

The existing transform API remains limited to pure Tet4 bundles without
anatomical cell labels; no claim is made about mixed elements,
general nonconvex swaps, CAD motion, or arbitrary invalid input.
