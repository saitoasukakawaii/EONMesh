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


## CORE-06C: opt-in wall-ray clearance caps

An explicit clearance_guard permits bounded automatic reduction of the
prescribed fluid-layer thickness (scalar or sampled):

```json
"boundary_layer": {
  "thickness": 0.2,
  "layers": 2,
  "growth": 1.2,
  "max_neighbor_ratio": 1.5,
  "clearance_guard": {"fraction": 0.035, "min_fraction": 0.5}
}
```

For each source wall vertex, cast a ray along its existing inward unit
normal direction. Find the nearest positive transverse intersection
with a nonincident wall triangle. Cap that node's requested total layer
thickness by fraction times the hit distance. A no-hit ray does not
reduce the target directly. The fraction lies in (0, 0.5] (default
0.45). Coplanar and numerically unresolved near-parallel ray hits are
not certified; the reference search is limited to twenty million
wall-vertex/triangle pairs.

Propagate the caps over wall edges using a deterministic multi-source
minimum-distance search in multiplicative thickness space. The result
cannot increase the original request or a local ray cap. It satisfies
the existing maximum adjacent thickness ratio (default 1.5 when enabled).
Reject generation if any effective thickness is below min_fraction
times that node's original requested value (default 0.25). The original
prescription itself must still meet the CORE-06B coverage and ratio
constraints. No silent fallback, modification of directions, or layer
termination is permitted.

This wall-ray algorithm is a geometric preflight heuristic, not a
global swept-volume clearance certificate. It excludes port triangles
from the ray target set and cannot detect all oblique, tangential or
cross-column contacts. The unchanged CGAL shell intersection, triangle
orientation, constrained TetGen core, Tet4 and Wedge6 positive Jacobian,
fill and mixed topology gates remain mandatory. A failed candidate is
not published or automatically retried with a more aggressive policy.

The retained recipe continues to represent the original request.
The prism report records the effective target range, number of
transverse hits, directly capped and reduced vertices, minimum retained
fraction and actual ratio. For independent readback, recover the
retained inward unit directions from the reconstructed wall-to-core
columns, recompute the ray caps on the final unchanged wall triangles,
and compare every absolute effective thickness and layer spacing.
This verifies the retained-direction policy, not the original OCC or
normal generation history. A changed policy cannot pass merely by
rehashing its recipe. If automatic reduction actually occurred,
prescribed_thickness_verified is false and effective_thickness_verified
is true. Old recipes without clearance_guard preserve their old
behavior and report format.

Five geometry tests exercise slab ray distances, neighboring reduction
propagation, no-hit rays, minimum fraction, scale invariance, invalid
inputs and effective column replay. An extra real TetGen/CGAL test uses
the existing octagonal-tube FSI example and verifies changed-policy
rejection. Full CI qualification is required before merge. Local
termination, collision-driven retries, general adaptive layer count and
flow-driven thickness remain outside this increment.


## CORE-06D: bounded collision-feedback preflight API

This increment provides a standalone inward-core preflight, not a new
automatic-retry setting in the production boundary_layer recipe.
It never calls TetGen or publishes a mesh bundle.

```python
from eonmesh.layer_feedback import repair_core, verify_feedback

policy = {"shrink_factor": 0.7, "min_fraction": 0.25,
          "max_retries": 8, "max_neighbor_ratio": 1.5}
result = repair_core(points, faces, tags, inward, requested, policy,
                     initial=ray_capped_lengths)
receipt = verify_feedback(points, faces, tags, inward, requested, policy,
                          result, initial=ray_capped_lengths)
```

Use the same coordinate units throughout. The supplied inward unit
directions and thickness arrays correspond to sorted unique vertices
of wall triangles (physical tag 3). The optional initial field can
come from CORE-06C; if omitted it equals the requested field. It must
already satisfy the ratio bound, original request cap and minimum
retained fraction. The caller is responsible for supplying directions
compatible with the original planar ports.

The preflight checks the original triangle complex once. For each
candidate offset it checks orientation relative to source triangles,
then calls the existing CGAL contact gate. A structured triangle-contact
exception preserves the existing ValueError compatibility and diagnostic
message while exposing the original pair IDs. The directly implicated
wall vertices are reduced by shrink_factor and the caps are propagated
over the wall graph to enforce the neighboring thickness ratio. An
unrelated disconnected wall component remains unchanged. Every new
field is bounded above by the prior field and below by the original
requested thickness times min_fraction. Exhaustion of the retry or
work budget, an unclassified backend error, missing CGAL, invalid
source geometry, or a contact with no movable wall vertices fails
closed. No geometry is published on failure.

The returned object retains the effective thickness and inward core
coordinates, source wall IDs, and every local reduction record. The
replayer reconstructs those reductions, checks each orientation
witness or exact pair of contact triangles and rechecks the final core,
rather than repeating global contact searches on rejected attempts.
It verifies the supplied record and geometry, not the uniqueness of
the chosen first contact or the original normal generation history.

The scope is only source and final inward core surface checks. The
swept layer shells, volume mesh, Wedge6 Jacobians, port compatibility,
and local layer termination remain separate production gates. To
integrate feedback with a published recipe, a future increment must
retain the source face identities and direction field with the
independent bundle audit. Do not substitute this preflight for the
existing constrained TetGen/CGAL generation checks.

Seven regression methods cover structured exceptions, local reduction,
targeted replay and false witnesses, orientation correction, retry and
minimum-thickness limits, pre-capped fields and invalid controls, and
a real CGAL manufactured contact when the backend is available.
Full CI is required before merging this increment.


## CORE-06E: source-bound feedback in the layer recipe

Enable bounded core feedback explicitly inside geometry.boundary_layer:

```json
"boundary_layer": {
  "thickness": 0.15,
  "layers": 2,
  "growth": 1.2,
  "max_neighbor_ratio": 1.5,
  "feedback_guard": {
    "shrink_factor": 0.7,
    "min_fraction": 0.25,
    "max_retries": 8
  }
}
```

The top-level maximum adjacent thickness ratio is shared by the sampled
field, optional ray clearance guard and feedback guard (default 1.5
when feedback is enabled). When both guards are enabled, apply the ray
caps first and use the stricter of their minimum retained fractions.
The source recipe and source wall coordinates are never changed.

Before constrained TetGen generation, the existing CORE-06D preflight
uses the original cap-compatible inward normals to repair detected
core-surface contacts or reversals within the permitted budget.
Generation must still pass all original inner-surface, swept-shell,
positive Tet4/Wedge6 Jacobian, fill-volume, connectivity and physical
boundary gates. A later failure rejects publication rather than
retrying TetGen or weakening those checks.

Guarded fluid_prisms.npz contains seven additional non-pickle arrays:
source points in recipe units, original oriented triangles, tags,
source-to-core and source-to-outer node mappings, effective thickness,
and the UTF-8 JSON feedback receipt. All are covered by the existing
manifest hash. The independent checker reconstructs the complete
source directions, sampled prescription, initial ray caps (if any)
and reduction policy. It checks the exact published SI coordinates,
actual unlayered fluid core boundary, original outer wall triangles,
port labels and each reconstructed column's paired endpoint IDs.
It replays the retained feedback operations with their contact or
orientation witnesses, checks the final core and absolute column
thickness, and recomputes the mixed mesh and report. It does not
repeat the failed-candidate global search or rerun TetGen.

The guarded check requires CGAL, unlike legacy backend-free geometric
readback. It retains the original source coordinates and operation
ordering to avoid lossy unit conversions during replay; cross-platform
bitwise floating-point replay is not separately qualified. The original
source-file hash is retained by the normal bundle manifest, but this
check does not reopen the original source file. The feedback receipt
does not certify the entire swept shell or volume mesh on its own.
Legacy recipes retain the previous NPZ and report format.

Three small tests cover policy composition, mandatory evidence and
column endpoint identities. Two real TetGen/CGAL integration tests
cover the no-retry feedback path, combination with ray clearance,
no-search readback and forged source mapping rejection after manifest
rehashing. The nonzero feedback operation path is already exercised
at the standalone CORE-06D kernel level; a complex production mesh
requiring nonzero feedback retries, swept-shell retry and local layer
termination remain separate qualification tasks. Full repository CI
is required before merge.


## CORE-06F: full discrete shell and source-fill readback

An additional strict opt-in switch inside feedback_guard checks the
discrete swept shells of an exported layer bundle:

```json
"boundary_layer": {
  "thickness": 0.15,
  "layers": 2,
  "growth": 1.2,
  "feedback_guard": {
    "max_retries": 8,
    "swept_shell_guard": true
  }
}
```

The boolean switch defaults to false for compatibility with previously
published CORE-06E receipts. Generation's original shell contact gate
always remains mandatory. With the switch enabled, publication and
readback also reconstruct all intermediate and core-side wall
triangles from the actual Wedge6 column chains. Each wedge must span
two consecutive column levels, and both of its triangle sets must
agree with the corresponding source wall incidence. The complete
combined internal-shell and fluid-boundary triangle complex is
checked with the existing CGAL gate. Fluid boundary includes the
fluid-solid interface once, not the exterior solid wall. The
reference audit bounds the number of checked triangles and groups
wedges by layer once.

In addition, reconstruct the original lumen volume from its oriented
surface and compare it with the sum of positive fluid Tet4 volumes.
Compare original and published areas separately for each physical
boundary tag using a relative tolerance of 1e-6. These checks are
independent of the volume mesher and use a common coordinate scale.
They do not certify global volume injectivity or all swept-volume
contacts. Reports record swept_shell_audit and original_fill_audit
only when the new switch is explicitly enabled.

The nonzero feedback integration regression uses the existing
octagonal tube with a deliberately excessive 2.2 mm requested
thickness. The manufactured wall orientation calculation gives a
negative minimum source/candidate normal dot product at that offset.
A shrink factor of 0.07 and edge ratio of one reduces the connected
wall to 0.154 mm after a single orientation-feedback operation.
The test requires the real volume-meshing path to fail atomically
when retries are disabled, then complete one successful retry,
pass the complete shell and fill audits, and reject a rehashed
forged operation witness. This is an orientation-feedback case;
it is not evidence of a genuine nonzero CGAL collision retry in
a production bifurcation.

Four geometry-only tests passed in a local isolated NumPy harness
with exact Git blob matches for layer_shell_audit.py,
layer_columns.py and test_layer_shell_audit.py. The collision query
was mocked in the orchestration test; unused helper imports were
isolated. The real CGAL shell-contact test was skipped locally.
The real TetGen/CGAL nonzero-retry bundle regression and the full
repository suite remain CI gates. No new local layer termination,
swept-shell feedback retry or physical solver is introduced.

### CORE-06G — closed surfaces and tagged centroids

With `swept_shell_guard` enabled, the fill audit now checks that every
edge on each of the source and fluid surfaces occurs exactly twice in
opposite directions. It also rejects zero-area triangles and compares
area-weighted centroids per physical tag. Each coordinate may differ by
at most 1e-6 times the maximum absolute source coordinate offset from
the first source triangle's first vertex. Unused points do not set this
scale. Planar port subdivisions may have different triangle counts and
areas. Swapping equal-area tags at different locations fails this check.
The receipt format is unchanged. These integral checks cannot distinguish
all shapes with identical areas and centroids or prove volume injectivity.
