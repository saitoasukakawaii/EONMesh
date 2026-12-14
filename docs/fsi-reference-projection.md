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
     "enforce_cellwise_incompressibility": false,
     "velocity_correction_backend": "dense-svd",
     "enforce_pressure_space_incompressibility": false,
     "enforce_current_momentum": false,
     "pressure_space_divergence_rms_limit": null}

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

MOPT-33C adds explicit `scipy-minres` and `petsc-minres` choices for
`velocity_correction_backend`. Both assemble CSR mass and constraint
operators and solve the symmetric KKT system with a positive block
diagonal congruence scaling (mass diagonal and scaled constraint row
norms). No multiplier regularization or automatic dense fallback is
used. Singular consistent systems are accepted only after the same
unscaled feasibility and stationarity checks. For sparse correction
the safety limits are 100,000 cells and 50,000 free nodes, not
demonstrated production performance. PETSc uses a real double
petsc4py installation and COMM_SELF, with MINRES and PCNONE on the
explicitly scaled operator; no MPI implementation or native C++
EONSim integration yet. The optional PETSc workflow checks actual
algebraic parity; the standard tests exercise the SciPy path through
the FSI reference projection. The default dense-SVD path is retained.
Offline audit uses sparse reconstruction and does not initialize
a Krylov solver or PETSc.

MOPT-33D/E add the full continuous P1 pressure-test moment
\(\int_{\Omega_t} N_i\,\nabla_x\cdot u\,dx\), including boundary
nodes, normalized by the current lumped pressure mass. Every report
contains weighted RMS and maximum absolute normalized moments.
The optional pressure-space RMS gate is independent of cellwise
divergence. Select either cellwise or pressure-P1 correction, not
both; the latter is a weaker condition and does not establish native
stabilized mixed-FE continuity or adjust the pressure field itself.
The current-momentum option adds three equality rows targeting the
actual source current fluid integral per unit density, evaluated in
the source deformed geometry, while retaining the reference velocity
integral and fixed boundary values. It can be combined with either
divergence mode or used on its own. Endpoint and BDF2 history are
handled separately. Final source/target momentum is independently
integrated again. An incompatible constraint system is rejected.
No density variation, pressure gauge adjustment, generalized-alpha
rate correction, or physical restart claim is made.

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
