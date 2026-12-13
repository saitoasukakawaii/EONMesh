# MESH-35/36/37: solver-mediated native history import

The EONSim-new opt-in source option -fsi_transfer_export adds a
mesh-independent physics identity to its real accepted checkpoint.
The EONMesh audit accepts that optional field and verifies exact agreement
across ranks. Existing v3 checkpoints without this identity remain valid
for read-only audit and neutral transfer, but cannot be packed for import.

Prepare the target native partition using the actual EONSim executable
and target case; export the independently verified nested neutral state:
```bash
eonmesh transfer-native-fsi source derived source-part checkpoint --settings native.json -o neutral
eonmesh pack-fsi-import derived/mesh neutral target-part -o import-state
mpiexec -n 2 eonsim -case target.json -partition target-part -fsi_import_state import-state -checkpoint continued
```
The import manifest and rank HDF5 files contain exact target partition
IDs/coordinates/connectivity/tags/ownership, endpoint and time-history
fields and the original solver-exported physics identity. EONSim
validates all target identities and reconstructs reduced unknowns itself.
This is not a forged v3 checkpoint. Initial scope is conforming elastic
Tet4 without RCR or event-reset histories; the import must precede the
requested final time. No general nonnested remap.

state_conservation independently integrates affine current fluid
Jacobians, constant-density mass, P1 momentum and exact P1 kinetic
energy in the current fluid domain; solid mass, momentum and kinetic
energy in the reference domain and compressible Neo-Hookean strain
energy. Nested bisection preserves the represented affine fields; tests
compare the integrated quantities, not a transient discrete energy law.

For newly introduced material-only midpoints, zero inactive slots of the
other material in physical and time-history arrays. This preserves the
active P1 finite-element functions, all original nodes and all shared
trace values. The transfer receipt records the nonzero inactive extension
components removed; active-domain conservation checks remain unchanged.
The solver still rejects violations of actual prescribed slots.
