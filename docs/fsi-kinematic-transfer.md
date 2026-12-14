# MESH-53: neutral FSI kinematic transfer adapter

This stage integrates the MESH-52 current velocity projector with an
upstream, independently accepted reference FSI state candidate. It is
intentionally separate from the reference candidate generator in PR #35.

The Python API consumes the source and target tuples from
`eonmesh.partition._load`, their neutral nodal field dictionaries, and the
time scheme. It supports backward Euler and BDF2 (both endpoint and previous
accepted time). Each pure two-material conforming Tet4 mesh is rechecked;
material-side oriented boundary faces and physical tags must be unchanged.
All inactive slots must be exactly zero. Source and target proposal must
have exactly equal fluid/solid interface velocities and fluid mesh/solid
displacements on the shared nodes; no averaging or snapping is used.

The reference proposal must preserve each retained field's reference
integral: pressure, mesh displacement, solid velocity and solid displacement.
These fields are left bitwise unchanged (float64 neutral contract).
The fluid velocity is recomputed in the actual current configuration with
fixed trace, current momentum and weak P1 or cellwise P0 divergence.
The solid reference momentum (constant reference density), mass and kinetic
energy diagnostics and the solid current coverage are independently audited.
Both material current geometries must be positively oriented and meet the
minimum deformation Jacobian.

```python
from eonmesh.fsi_kinematic_transfer import project, verify
from eonmesh.partition import _load

old, new = _load(source_mesh), _load(target_mesh)
# source_fields and proposed_fields: independently audited neutral arrays.
settings = {"fluid": {"density": 1060.0, "divergence_mode": "weak_p1"},
            "solid_density": 1120.0}
result, multipliers, receipt = project(
    old, new, source_fields, proposed_fields, "bdf2", settings)
audit = verify(
    old, new, source_fields, proposed_fields, "bdf2",
    result, multipliers, settings)
```

The verifier recomputes both material overlaps, retained integrals,
prescribed trace and fluid KKT constraints without refactorizing a velocity
system. It shares the established overlap geometry kernel. It does not
re-establish optimality of the unchanged reference candidate, which must
be independently accepted before calling this adapter.

Only the BE/BDF2 neutral spatial field dictionaries are handled here;
generalized-alpha rate/acceleration histories are explicitly rejected.
Neither time-discrete geometric conservation nor moving interface
reconstruction, pressure stabilization, traction balance, nonlinear
strain-energy preservation, global RCR state, solver physics signature,
or native checkpoint import is certified. The caller must retain the
original clock and physics identity and verify the complete state archive
before native import. MESH-52's bounded serial reference limits apply.
