# MOPT-33: nonnested FSI reference-state candidate

The constrained P1 transfer is available separately from the nested
midpoint prolongation and native checkpoint bridge. It consumes an
existing verified neutral state (eonmesh.neutral-fsi-state), tied
to the source Tet4 bundle and carrying the original solver-exported
transfer_physics_signature and accepted time history. The solver
identity is preserved, never invented or regenerated.

    python -m eonmesh.fsi_reference_projection SOURCE TARGET NEUTRAL -o PROJECTED
    python -m eonmesh.fsi_reference_projection SOURCE TARGET NEUTRAL -o PROJECTED --check

The initial scope is conforming pure elastic Tet4 fluid/solid meshes
with the *same exact tagged exterior and material-interface triangles*
in reference coordinates. Interior nodes and cells may be nonnested.
Both meshes must be valid nonoverlapping partitions of the same
material domains. No RCR, anatomical labels, moving boundary
triangulations or reset time histories are supported.

For each material, concatenate all active physical and scheme history
components. Use the existing P1 cross-mass overlap map, solve the
constrained consistent-mass problem, and preserve each reference
material's integral. Every material-boundary nodal value is copied
exactly from the matching source node. This preserves the supplied
conforming velocity/displacement traces and unchanged boundary data.
Inactive components are zero; a noncanonical source inactive value
above tolerance or inconsistent source trace is rejected.

Supports backward Euler, ordinary BDF2, and ready generalized-alpha.
The archived source/target cross-mass blocks and multipliers permit
independent geometry and KKT checks without re-solving. Endpoint
and BDF2 previous deformed Tet4 orientation and material volume
must be valid. The current fluid and reference solid velocity
integrals (momentum per unit density), kinetic energy per unit
density, and their changes are reported separately. An optional
momentum_relative_tolerance gate rejects excessive differences
using absolute contribution scale. The exact piecewise-P1 velocity
divergence is also reconstructed in the deformed fluid coordinates:
for each Tet4, solve the edge-row system for the velocity gradient and
report the volume-weighted mean, RMS, and maximum absolute divergence
in inverse time units. Endpoint and BDF2 previous states are audited
separately. An optional positive fluid_divergence_rms_limit rejects a
target state exceeding that absolute RMS threshold; it does not
modify the projection or impose a divergence constraint. Default settings:

    {"coverage_tolerance": 2e-9, "max_pairs": 1000000,
     "current_volume_tolerance": 1e-8,
     "momentum_relative_tolerance": null, "fluid_divergence_rms_limit": null,
     "enforce_cellwise_incompressibility": false}

Opt-in cellwise correction is a bounded serial reference implementation
(512 fluid cells, 256 free nodes). After the ordinary P1 projection,
minimize the correction in the reference consistent mass norm, with
zero correction on every tagged trace, all three reference material
velocity averages unchanged, and zero divergence on every current
Tet4. Solve the rank-deficient equality system using an SVD of the
mass-whitened constraints; incompatible fixed traces or conservation
constraints are rejected, not relaxed. Endpoint and BDF2 previous
velocities are treated separately. The baseline velocities and correction
multipliers are archived; independent readback checks both original
projection and correction stationarity, feasibility and final divergence
without another solve. This is not a pressure correction, mixed FE
incompressibility proof, or a production-scale remapper.

Output uses the neutral archive/receipt names accepted by the
solver-mediated restart bridge, plus cross-mass.npz. The bridge
from MESH-35/36/37 is a separate dependency; the native solver
must validate the physics signature, its prescribed slots and
rebuild the reduced state before any continuation. There is no
native restart signature or reduced algebra in this result.
An actual continuation across a remeshed reference state is a
further independent acceptance gate.

Reference integral conservation alone does not imply discrete
incompressibility, conservation of current fluid momentum,
solid strain energy, physical equilibrium, or time-integrator
compatibility after projection. The method is serial and bounded,
not a distributed production remapper. The manufactured tests
cover affine and nonaffine histories, unchanged traces, source
identity and rehashed target tampering, not actual physical FSI.
