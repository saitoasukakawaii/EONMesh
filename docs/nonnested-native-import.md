# MESH-54: source-bound nonnested native FSI import

This pipeline connects existing native v3 read-only audit, nonnested P1
reference projection, optional MESH-53 current kinematics, and the native
import bridge. It never writes a native checkpoint signature or reduced
vector. Inputs are source and target Tet4 bundles, actual source native
partition and accepted checkpoint, and the actual target native partition.

Use explicit settings:
```json
{"native":{"scheme":"bdf2","rcr_count":0},"mode":"reference"}
```
`reference` supports the existing reference BE/BDF2/generalized-alpha
history contract. It does not certify current momentum or divergence.
`strict_current` is BE/BDF2 only, with optional `current` settings from
MESH-53; it enforces current momentum and selected discrete divergence.
It rejects an infeasible candidate; it never silently falls back to
reference mode. RCR and event-reset histories remain unsupported.

```bash
python -m eonmesh.nonnested_restart export source target source-part checkpoint target-part archive --settings transfer.json
python -m eonmesh.nonnested_restart verify source target source-part checkpoint target-part archive --settings transfer.json
mpiexec -n 2 eonsim -case target.json -partition target-part -fsi_import_state archive/import -checkpoint continued
```

The archive retains the audited source neutral snapshot, the reference
candidate and raw cross-mass evidence, optional corrected candidate and
multipliers, exact target rank HDF5 and hashes of every retained file.
Verification reopens the original native checkpoint, checks its actual
fields and solver-exported physics identity, replays reference and
optional current KKT constraints without another solve, and reconstructs
each import rank dataset and manifest without repacking. Rehashed
incorrect HDF5 fields are rejected. Publication is atomic.

The archive receipt explicitly sets physical_continuation_verified=false.
Only the actual solver, after checking its physics signature, prescribed
slots, reduced layout and advancing accepted steps, can qualify
continuation. The separate real-solver CI performs nonzero BDF2 on a
tube with interior nodes relocated independently in both domains,
preserving tagged material/exterior faces. It compares the resulting
one- and two-rank accepted histories. This is reference-mode
qualification, not strict current-mode physical continuation, nonlinear
strain-energy conservation, or arbitrary moving-interface remeshing.
