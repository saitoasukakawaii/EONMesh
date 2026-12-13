# Reference PLC wall normals (MESH-08/10/12)

Set wall.normal_source to "reference" (default remains "mesher").
The requested wall thickness is unchanged. Nodal normals are calculated
on the original prepared lumen surface, with the selected area/angle
weighting, smoothing and port-plane projection. The continuous piecewise
linear vector field is transferred to the mesher's wall vertices using
closest reference triangle and barycentric interpolation, then projected
at actual port rims and normalized. The interpolation is identical on
a shared reference edge regardless of which incident triangle is chosen.
Off-surface vertices are rejected; their positions are not silently changed.

This decouples the normal field from backend surface refinement. The
original collision and oriented Tet4 gates still apply. It does not
guarantee a feasible offset for sharp or concave anatomy, and does not
infer a measured patient wall. No automatic thickness reduction or
backend fallback. Example branch-reference-sweep.json explores six
Netgen parameter combinations against the reference TetGen recipe.
