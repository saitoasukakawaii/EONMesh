# MESH-10/12: surface-conforming candidate prismatic fluid layers and wall fields

In a surface recipe using TetGen, add to geometry:

```json
"boundary_layer":{"thickness":0.15,"layers":2,"growth":1.2,"smoothing_iterations":0}
```

All lengths use the recipe units. The first fluid layer at the physical lumen
wall is the thinnest when growth > 1. Offset the wall inward with cap-tangent
normals, constrain the tetrahedral core to the exact inner triangular surface
(TetGen nobisect), then construct outward layers with a consistent prism
diagonal. Reject intersecting shells, folded faces, changed core facets,
nonpositive Tet4 or Wedge6 Jacobians and unmatched faces. This is an opt-in
candidate algorithm for explicit planar ports, not a guaranteed layer
generator for all complex anatomies. No silent change in thickness or mesh
fallback. Cannot combine with MMG or PDE relocation.

The normal bundle remains an EONSim-compatible Tet4 mesh. Extra artifacts
are fluid_prisms.npz (global wedge identities and their three original tet
indices), layered.vtu, layered_boundaries.vtu (Tri3/Quad4 with physical tags)
and prisms.json. The checker reconstructs the exact mixed connectivity,
Jacobian minimum, boundary labels and wedge volumes. Warped Wedge6 sides can
have a different integrated volume from the split straight-sided Tet4 mesh;
the difference is explicitly reported, not hidden. EONSim must read the
standard fluid.msh and solid.msh unless a native mixed-element reader is
qualified. The mixed files are for research and inspection.

For solid wall extrusion, an optional wall.growth defines layer width ratio
from lumen outward. wall.thickness remains a scalar or accepts an explicit
local sample field, e.g.:

```json
{"source":"image_derived_estimate","points":[[0,1,0],[0,2,0]],
 "values":[0.2,0.4],"max_distance":1,"neighbors":4}
```

The points and thickness values are expressed in the same physical frame and
units as the lumen. Every generated wall node must be within max_distance of
a sample. Inverse-distance-squared interpolation uses only in-range samples
and preserves exact matches. The source is the user's declared provenance,
not a validation of measured wall thickness; EONMedImage distance estimates
are resolution-limited. Original collision and Jacobian checks still apply.
The input field is retained in the exact recipe; keep patient data local.
Measured outer surface reconstruction and uncertainty validation are not
completed by this interface.


## CORE-06B: prescribed local fluid boundary-layer thickness

The fluid boundary-layer recipe can also use a sampled thickness field.
For example, for the millimetre octagonal tube in lumen.obj:

```json
"boundary_layer": {
  "thickness": {
    "source": "user_assumption",
    "points": [[0, 0, 0], [5, 0, 0]],
    "values": [0.12, 0.15],
    "max_distance": 6,
    "neighbors": 2
  },
  "layers": 2,
  "growth": 1.2,
  "max_neighbor_ratio": 1.5
}
```

Sample locations, target total fluid-layer thickness and coverage radius
are in the same coordinate frame and recipe units as the lumen. These
are prescribed computational mesh targets, not measured solid wall
thickness or an automatically inferred physical boundary-layer scale.
The existing explicit thickness-field interpolation is reused. All
wall nodes must have sample coverage, and exact sample matches retain
their prescribed value. SciPy is required for sampled fields.

The optional max_neighbor_ratio is the maximum permitted ratio of
total target thicknesses across any source wall triangle edge. It is
in [1,10] and defaults to 1.5 for sampled fields. Exceeding the limit
rejects generation instead of silently clipping or smoothing the field.
A scalar thickness remains supported; an explicit ratio cap also opts
a scalar recipe into the new absolute-thickness readback contract.

Each original wall node has one prescribed inward offset along its
cap-compatible unit direction. TetGen must preserve the constrained
inner core surface. All columns retain the requested layer count and
growth fractions; original wall coordinates and tags are preserved.
Existing shell collision, positive Tet4/Wedge6 Jacobian, fill volume
and mixed connectivity checks are not relaxed. This is not automatic
collision-driven thickness reduction or local layer termination.

For an opt-in recipe the prism report retains prescribed_layer_thickness.
The independent checker rebuilds each column from Wedge6 connectivity,
matches its wall-side node to the final wall triangles and reconstructs
the target from the retained recipe in the correct units. Both straight
growth and each absolute total thickness are checked. Column thickness
values in that receipt are SI metres; the target extrema explicitly
labelled recipe_units are in recipe units. No extra sidecar is required.
Legacy scalar recipes without the new ratio cap retain their existing
report and readback format.

Five NumPy/SciPy geometry-only regression methods passed locally in
an isolated harness: vector targets, invalid controls, sampled coverage,
neighbor ratio, three coordinate scales and tampered column thickness
or identities. The tested layer_columns, layer_thickness, layers and
test_layer_thickness file blobs were checked against the repository.
The harness uses the existing config validation helpers, not a full
installed package. A sixth regression method requires real TetGen and
CGAL; it checks complete FSI bundle build/readback and rejection after
changing the retained thickness prescription and recomputing its
manifest hash. Full CI remains required for acceptance.
