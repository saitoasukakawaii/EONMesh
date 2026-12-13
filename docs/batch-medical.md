# Local parameter sweeps and EONMedImage import

## MESH-08 and MESH-17

```bash
eonmesh batch examples/branch-sweep.json -o out/branch-sweep
```

The batch stores the exact resolved recipes, individual verified bundles and
`batch.json`. A failed case is recorded and does not prevent other cases from
running; a nonzero exit status means at least one failure or failed comparison.
Failed topology/comparison cases may have a valid mesh bundle for diagnosis,
but are not ranked. No result directories are overwritten.

Ranked sweeps require one common geometry recipe and a named reference. Surface mesher sizing/backend, wall normal weighting/smoothing, fixed-topology repair and explicit adaptation options may vary. An adapt object replaces the base adaptation, and null disables it. Geometry dimensions and port labels are not changed by these overrides. Regional volume,
patch identity/area and optional strict topology are checked before ranking
by minimum, P05 and mean mean ratio, then element count. Ranking is a
candidate search, not a guarantee of mesh quality or a convergence test.
The command is serial to avoid memory oversubscription and shared backend
state. All paths and data stay local.

## MESH-11

```bash
eonmesh medical-check local/medical-bundle
eonmesh medical-build local/medical-bundle -o local/mesh
```

Consumes EONMedImage MedicalGeometryBundle v1 as defined at commit
84457699fd8b0c696c92a920d90c61e33b0e21eb. No EONMedImage dependency is needed
for import. Validates allowed file set, checksums, symlinks, LPS/mm metadata,
recipe, explicit port tags and actual opening centers/areas. Build stages and
rechecks the source before publication; SI conversion occurs only in meshing.
Dissection research bundles are deliberately rejected here; they are not a
conforming patient FSI geometry contract. Assumed wall thickness is not
measured thickness. Keep patient geometry and derived artifacts off GitHub.
