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

Do not combine this stage with MMG, PDE mesh optimization, or geometric
repair in one recipe yet. This first version supports selected exterior
Tet4 faces only, not sliding material interfaces, edges, high-order
geometry, global self-intersection certification, or constrained PETSc
assembly. A projection that cannot be certified may leave a node fixed.
Production curved-anatomy quality and scalability remain separate gates.

Tests include an analytic nonzero planar move, locked material junction,
trim rejection, corrupted snapshot and invalid configuration; the CAD
extra adds a real OCC trimmed-plane projection, feature rejection and
normal bundle build/check. Full CAD CI is required before merge.
