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
