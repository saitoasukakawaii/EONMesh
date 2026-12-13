# MESH-19/20: Pareto screening and local Tet4 flips

A ranked batch with a common reference and strict topology may include
`"pareto":{"min_quality":0.07,"min_p05":0.25,"max_cells":20000}`.
Only successfully checked, geometrically comparable candidates enter
the frontier. Objectives are minimum, fifth percentile and mean
Euclidean mean ratio (maximize) and Tet4 count (minimize). Cost-first
and quality-first selections are explicit, with no hidden weight.
Cell count is not solver time. Failed or over-budget cases are retained.

The cavity module implements same-material 2-to-3 and inverse 3-to-2
bipyramid flips. The alternative diagonal must pierce the triangular
face strictly; the oriented cavity boundary and integrated volume
must agree. Every candidate must improve its minimum mean ratio and
not reduce its mean. Disjoint vertex sets are selected per pass,
and the regional minimum/P05/mean are checked before committing a pass.
No movement of vertices or protected material interfaces, no arbitrary
edge collapse, no general proof of global nonintersection of invalid input.
