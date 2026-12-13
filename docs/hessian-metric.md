# MESH-30: topology-local Hessian recovery

`recover-metric SOURCE FIELD --settings CONFIG --field-name u -o OUTPUT`
fits a nine-coefficient quadratic polynomial on each vertex patch, using
scaled coordinate differences and distance weights. Neighbor expansion is
limited by graph rings and patch size; rank-deficient or ill-conditioned
patches fail explicitly. Use an explicit fluid or solid domain for FSI;
the recovery never joins independent material fields. In SI coordinates,
diagonalize the symmetric recovered Hessian, convert each magnitude to
1/h^2 using the one-dimensional midpoint interpolation heuristic
|lambda| h^2/8 <= interpolation_tolerance, and enforce minimum/maximum
size and anisotropy bounds. Output metric.vtu contains the original Tet4
topology, nodal Hessian and SPD tensor in inverse squared metres and
maximum metric edge length squared. metric.json records source/field
hashes and source-linked cell marks ordered by metric edge length.

This is a scalar interpolation indicator; it is not a residual-based
FSI estimator, an optimal complexity metric, a tensor intersection or
an automatic MMG remesh. Exact quadratic/affine manufactured-field
tests qualify the recovery algebra. The current bisection uses geometric
longest eligible edges of marked cells, not metric-aligned directions.
