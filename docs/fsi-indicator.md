# Exploratory FSI endpoint spatial indicator

For a common-node reference Tet4 mesh and EONSim endpoint fluid/solid
VTU snapshots, reconstruct the deformation gradients independently.
Fluid Newtonian Cauchy stress is pulled back by J_f sigma_f F_f^{-T}.
Solid logarithmic compressible Neo-Hookean first Piola stress is
mu F_s + (lambda log J_s - mu) F_s^{-T}. Both use the same reference
interface normal, so equilibrium compares their difference, not the
sum in inconsistent coordinate systems.

Integrate squared P1 traction jumps exactly on each reference triangle,
including spatial pressure interpolation. Add a scaled fluid divergence
term. The squared indicators are nondimensionalized by total reference
volume, explicit traction, velocity and length scales. Mark separately
within each region using Dörfler selection. Displacement and velocity
continuity are reported independently. No silent material inference.

Requires SciPy for source matching. Reject mixed/anatomy data, incomplete
snapshots, ambiguous reference mapping, mismatched Tet4 connectivity
and inverted current cells. Snapshots must correspond to the same
accepted state; the caller supplies material and characteristic scales.
This does not include inertial/convective/temporal, stabilization or
external boundary residuals, or certify the stabilized ALE-FSI error.
It cannot infer clinical error or qualify a remesh transfer of state.

```bash
eonmesh estimate-fsi mesh fsi.vtu fsi_solid.vtu --settings examples/fsi-indicator.json -o fsi-marks.json
eonmesh transform mesh --method refine --marking fsi-marks.json -o fsi-derived
eonmesh transform-check mesh fsi-derived
```

The example scales match the synthetic pinned-solver fixture, not patient
values. The targeted CI performs an actual nonzero five-step FSI solve,
marks both domains from exported endpoint fields, bisects eligible
interior edge stars without changing the interface, and re-solves from
initial conditions. Indicator before/after and physical conservation are
reported; a reduction is not assumed. No transient state transfer.
