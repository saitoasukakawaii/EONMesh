# Native EONSim v3 checkpoint audit and neutral FSI history transfer

Read-only importer for conforming, elastic Tet4 FSI. Audited against
EONSim-new main 04eaf9c7c67f3779a50cffded95d22808c7bb5ac
and the previously pinned solver 9b871e446e9a9c592b371c6e89871a089b44dcd4.
A v3 checkpoint binds a local native mesh/partition/physics signature and
reduced algebra state. It is NOT safe to edit metadata or forge a new
signature after remeshing.

```bash
eonmesh audit-native-fsi mesh native-partition checkpoint --settings native.json -o audit.json
eonmesh transfer-native-fsi mesh derived native-partition checkpoint --settings native.json -o state
```

Example native.json: {"scheme":"generalized_alpha","rcr_count":0}.
Also supports explicitly selected backward_euler and bdf2 layouts.
Use matching native partition, not EONMesh rank VTUs. The checkpoint
current pointer selects one complete generation only. Validate clock
and per-rank metadata, exact dataset schema and finite data, source
coordinates, owned cell/region tuples, complete exterior triangle/physical-tag
multisets, global node and algebra ownership,
and ghost physical/history values. Record the source native signature
and reduced size, but do not claim signature/physics or reduced-layout
consistency has been independently reconstructed.

MESH-55 checks exterior faces in source bundle coordinates for both legacy
rank files and packed partition input. Reordering face vertices is allowed;
missing, duplicate, interior-substituted or relabelled physical faces are
rejected. This does not certify orientation, solver signature, reduced state
or RCR circuit physics. The existing real v3 checkpoint qualification adds
a copied-partition negative test which changes only one physical tag; the
original solver output remains untouched.

The neutral transfer requires an independently checked nested refinement.
It prolongs physical (10 components), solid_displacement, and the selected
scheme's nodal histories. The global rigid/RCR/time metadata is preserved
in state.json; active fluid/solid fields are audited for reference-volume
integrals separately. reference-state.npz contains target reference
geometry, region labels and nodal fields. It has no new reduced vector,
native signature, generation pointer, or native solver-compatible
checkpoint. EONSim must construct these from its new reduced layout,
enforce constraints and prove actual restart equivalence. The importer
uses a serial global reference check and a one-million-cell input cap.
No clinical, nonnested ALE conservative transfer, or native restart claim.

## Candidate gate
assess-fsi-candidate takes the original source, a verified derived
mesh, and the before/after two-domain VTUs. It recomputes the indicators
under identical settings, checks relative total, per-region and
interface improvement limits, cell growth, interface kinematics and
positive deformation Jacobians. An unsuitable candidate selects the
original manifest (nonzero CLI exit) and retains evidence. The caller
must establish that the two solutions correspond to identical physical
parameters and accepted time; VTU coordinates alone do not prove this.
