# MOPT-27: CAD-constrained Tet4 surface sliding

This opt-in EONMesh stage is a conservative geometric precursor to
boundary-constrained elliptic PDE optimization. It does not replace the
EONSim PETSc solver or change its fixed-boundary default.

Use `eonmesh inspect model.brep --units mm` to obtain the actual
post-fragmentation CAD surface IDs. Add the following object to an existing
CAD recipe's `geometry` object (replace 5 with an eligible exterior face ID):

    "surface_slip": {
      "surfaces": [5],
      "passes": 2,
      "max_moves": 2000,
      "step_fraction": 0.25,
      "min_relative_volume": 0.05,
      "volume_tolerance": 0.005,
      "cad_tolerance": 0.000001
    }

`cad_tolerance` is in the source CAD units, not metres. The volume
tolerance is the maximum fractional change in each region's discrete
Tet4 volume; curved linear surface meshes can change discrete volume
even while their vertices remain on the exact CAD surface.

Only actual Gmsh nodes classified strictly inside the selected exterior
CAD faces are candidates. Physical tags are not CAD face identities.
Curve and corner nodes, unselected surfaces, interior nodes, and all
material interfaces and junctions are fixed. The local Laplacian direction
is projected into the OCC tangent plane. Bounded backtracking trials use
closest-point projection, trimmed-face membership, parametric readback,
feature-curve distance and the CAD normal. A failed CAD query rejects the
trial rather than permitting unconstrained motion.

Every accepted move improves the worst incident Tet4 mean ratio, preserves
the lower-tail cumulative quality distribution, enforces positive Jacobians,
a relative cell volume floor, the region volume budget and the original
exterior triangle orientation. Connectivity and labels are never changed.
Moved points are reprojected after completion to check the CAD residual.

`cad_slip_before.vtu` stores the source geometry, cell regions and exact
candidate CAD face classification. `cad_slip.json` stores settings, motion
counts and quality reports. Both enter the normal immutable manifest.
`eonmesh check` independently reconstructs the quality, volume, fixed-node
and triangle orientation guards using these snapshots; it does not reopen
the OCC model or certify its trimmed-face classification from the original
CAD file. The original geometry hash is recorded in the manifest.

Do not combine this stage with MMG or PDE mesh optimization. Fixed-topology
`repair` may follow surface sliding. The verifier checks the surface result
against the repair input snapshot and then checks the interior moves against
the final coordinates. The CAD path supports selected exterior
Tet4 faces only, not sliding material interfaces, edges, high-order
geometry, global self-intersection certification, or constrained PETSc
assembly. A projection that cannot be certified may leave a node fixed.
Production curved-anatomy quality and scalability remain separate gates.

Tests include an analytic nonzero planar move, locked material junction,
trim rejection, corrupted snapshot and invalid configuration; the CAD
extra adds a real OCC trimmed-plane projection, feature rejection and
normal bundle build/check. Full CAD CI is required before merge.


## CORE-05B: optional discrete feature guard

Add the following object inside surface_slip to protect the discrete
surface feature graph in addition to the original OCC constraints:

```json
"feature_guard": {
  "sharp_angle_deg": 30,
  "corner_angle_deg": 30
}
```

The guard is opt-in; omitting it keeps legacy recipes, snapshots and
acceptance behavior unchanged. It reconstructs the complete exterior
triangle surface and its physical tags before relocation. Every vertex
on an open edge, a physical-tag seam or a sharp normal-change edge is
locked, including any candidate otherwise classified as an OCC face
interior node. Discrete corners are reported separately. Material
interfaces and exact CAD curve/corner classifications remain locked by
the original rules.

After relocation, recompute the exterior feature graph and require all
source feature coordinates to be exactly unchanged. Reject the entire
candidate if a new sharp edge appears outside the original feature
graph; no partial or unverified mesh is published. Thresholds refer to
the discrete triangulation, not CAD curvature or a physical contact
angle. This strict optional policy may reject benign motions on coarse
curved surfaces.

For a guarded recipe, cad_slip_before.vtu retains the original oriented
triangles (including material interfaces) and their physical tags
alongside Tet4 cells and CADSurfaceID. The offline checker compares
these tags and triangles with the published mesh, reconstructs source
locks, recomputes the feature receipt and checks the original quality
and volume constraints. It does not reopen OCC or certify global
self-intersection freedom or a Hausdorff-distance bound.

The array API requires physical_tags aligned to the complete
quality.analyze(...).faces array when the guard is enabled. CAD recipe
generation supplies this automatically from the original mesher
physical labels. A guarded snapshot writer also requires feature_tags
in the evidence dictionary.

Five synthetic test methods exercise planar improvement, physical
seam locks, new-fold rejection, altered source labels and receipts,
and strict opt-in controls. An additional actual OCC box recipe
test checks guarded bundle publication and independent readback.
The normal full CI gates remain unchanged.
