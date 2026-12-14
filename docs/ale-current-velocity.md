# MESH-51: current-configuration conservative velocity projection

The reference FSI history projection transfers fields on reference geometry.
Its reference velocity integral does not in general equal current fluid
momentum when the ALE deformation Jacobian varies. MESH-51 adds a separate
constant-density, continuous P1 fluid velocity transfer at one accepted time.

Both Tet4 meshes must cover the same reference volume and the same current
fluid volume. Reference exterior triangulation and mapped current trace
coordinates must be identical, allowing independent node numbering.
Every exterior velocity node is fixed to its source value, including any
fluid-solid interface if the caller supplied the extracted fluid domain.
Current signed cell volumes and reference-to-current Jacobians must be positive
and pass the minimum Jacobian gate. Each material domain must be extracted
by the caller; the NPZ interface is intentionally single-fluid-domain.

The existing P1 cross-mass kernel now works on the actual deformed coordinates:
M_current_target u_target = C_current u_source, subject to the prescribed
trace and the three current momentum integral constraints. The system
normalizes velocity components separately before solving. It retains the
normalized Lagrange multipliers, checks physical mass and momentum at
constant density, and records exact P1 kinetic energy before and after.
Energy need not be conserved under prescribed-trace constraints.

## Standalone neutral interface

Source NPZ: scalar integer format=1, reference_points (N,3), current_points
(N,3), cells (M,4) zero-based, velocity (N,3). Target NPZ: the same geometry
schema without velocity. Coordinates must be in metres, velocity in m/s,
density in kg/m^3. Input node identities within each mesh must be aligned.
The caller establishes both fields correspond to the same physical time.

Example settings: {"density":1060,"coverage_tolerance":2e-9,
"max_pairs":1000000,"min_jacobian":1e-8}.

```bash
python -m eonmesh.ale_velocity project source.npz target.npz result --settings ale.json
python -m eonmesh.ale_velocity verify source.npz target.npz result --settings ale.json
```

The result contains velocity.npz and ale-velocity.json. Verification accepts
the caller's expected settings, verifies input and output hashes, rebuilds
both overlap maps and current KKT residual without repeating the sparse
solve, and checks physical integrals. It shares the geometric intersection
and cross-mass implementation, so this is not an independent geometry proof.
Work is bounded by the candidate-pair cap in each configuration.

No divergence constraint, pressure projection, time-history migration, moving
boundary remap, variable density, global self-intersection proof, or native
restart qualification is claimed. The output is a neutral candidate only;
FSI coupling and native solver import must separately validate all fields,
time histories, physical identity, boundary tags and reduced constraints.
