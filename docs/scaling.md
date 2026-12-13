# MESH-16: exact packed face keys and controlled large-grid benchmark

A Tet4 has four oriented faces. When node indices fit in 21 bits, its
canonical triangular face (a,b,c), a<=b<=c, is packed losslessly into
(a<<42)|(b<<21)|c in uint64. Stable sorting preserves the old lexicographic
order including ties. Pair comparisons cross chunk boundaries; orientation
is checked independently from the original node order in bounded blocks.
Indices outside the supported range use the existing lexicographic path.

Quality, volume-domain topology and diagnostic partition adjacency reuse
this common face grouping. No approximate hash, geometric tolerance or
relaxation of nonmanifold/positive-volume checks. Ownership accumulation
also uses bounded chunks. This is still an in-memory, serial preparation
algorithm; it does not provide distributed mesh generation.

The benchmark uses deterministic Freudenthal cubes, explicit int32 cell
connectivity, exact total volume, analytic exterior face count, strict
topology and equal eight-way cell counts. A controlled comparison runs the
same driver and dependency environment in separate Python processes against
the pinned old source and new source. The 119^3 grid contains 10,110,954 Tet4.
Measure wall time and process peak RSS; no claim about I/O, actual vascular
geometry, solver runtime or patient data. See the actual CI logs before
claiming a speedup or 10M-cell qualification.
