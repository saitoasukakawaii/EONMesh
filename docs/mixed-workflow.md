# MOPT-29 mixed Tet4/Wedge6 relocation workflow

Consume a previously checked original (format-1) hybrid bundle:

    eonmesh optimize-mixed existing-hybrid --settings mixed.json -o optimized
    eonmesh check optimized
    eonmesh check optimized/tet4

Example settings (all optional):

    {"passes": 2, "max_moves": 1000, "relative_volume": 0.05,
     "layer_change": 0.2, "require_motion": true}

The optimizer does not change the original bundle or solve a flow problem.
It first generates a mixed-cell relocation proposal. The full proposal or
one of six bounded damping fractions must pass both the mixed Tet4/Wedge6
guards and the complete companion Tet4 guards. All exterior and material
interface nodes remain fixed; each region retains its volume and lower-tail
quality. The companion must agree with the mixed geometry, topology and
regional volume. If no admissible motion exists, the default records a
stationary or companion_stalled diagnostic. With require_motion, that
case fails without publishing a directory.

The output retains optimized native hybrid.msh, volume.vtu and boundaries.vtu,
a solver-ready Tet4 companion in tet4/, the explicit Tet4 NPZ input, and
the original source companion snapshots, original manifests and mixed
quality report. The format-2 hybrid manifest binds those files and the raw
proposal. The independent checker reconstructs the admissible damping
choice and both sets of geometry and compares the actual published files.
It does not rerun the optimizer or any simulation.

This first workflow supports the existing structured radial hybrid format,
not arbitrary imported hybrid meshes or a mixed finite-element PDE solver.
The retained snapshots and whole-mesh verification have a storage and
memory cost. Performance and production FSI certification are separate.

For the optional native finite-element PDE backend, see [native mixed workflow](mixed-native-workflow.md). The default local algorithm is unchanged.
