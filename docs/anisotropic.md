# MESH-14: anisotropic MMG3D target metrics

```json
{"mode":"anisotropic","metric":[[1,0.05,0],[0.05,1.5,0],[0,0,1.5]],
 "preserve_surface":true}
```

Supply the symmetric positive-definite matrix in inverse squared recipe
length units: if units=mm, M is mm^-2. The dimensionless squared metric
length of displacement dx in recipe units is dx^T M dx. Eigenvalues must
be positive with condition number no larger than 10^6. MMG receives the
Medit type-3 symmetric tensor order M11 M21 M22 M31 M32 M33, not the
C API parameter order. See MMG metric docs
(https://www.mmgtools.org/documentation/mmg3d/documentation_mmg3d_metric.html)
and Medit solution format
(https://loumalouomega.github.io/meshioplusplus/formats/medit_sol.html).

`mode: "anisotropic-centerline", axial_ratio: 2` requires an existing
centerline configuration. Uses the tangent and mean target size of the
nearest edge midpoint; transverse size h and axial size ratio*h define
M = [I + (ratio^-2 - 1) t t^T] / h^2. This is a piecewise field, not a
smoothed tensor intersection at bifurcations or a recovered solution Hessian.
Ratio must be in [0.1,10].

The input metric snapshot records all 9 matrix components and SI point
coordinates. Recheck rederives the metric, and if the quality guard is enabled,
also matches the pre-adaptation points exactly. MMG output still needs the
existing volume, label, surface, collision and quality gates. Euclidean
mean ratio can fall for intended anisotropic elements, so set quality guard
tolerances explicitly; the requested metric does not guarantee realized edge
lengths or solution-error control.
