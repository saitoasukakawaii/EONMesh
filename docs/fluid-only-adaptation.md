# MESH-09/14: independent fluid adaptation without remeshing the wall

For a conforming FSI Tet4 recipe:
```json
"adapt":{"mode":"anisotropic","metric":[[0.5,0,0],[0,1.5,0],[0,0,1.5]],
 "domain":"fluid","preserve_surface":true,
 "quality_guard":{"on_degradation":"rollback"}}
```

The original default is domain=all. Fluid-only mode requires an existing
two-domain conforming mesh, a fixed complete surface and an enabled
quality guard. MMG sees only the fluid domain. The adapter matches all
locked fluid surface vertices bijectively, snaps their coordinates to
the original, then joins the unchanged solid mesh using the exact FSI
interface map. It independently reconstructs the combined orientation,
tags, interface, volume and collision checks. The solid coordinates,
canonical Tet4 connectivity and boundary labels must match exactly in
both the original/candidate snapshots, even if global numbering differs.
Rollback remains available when the fluid quality declines. No solid
material or structural field is remapped. Centerline and tensor
controls use the original spatial reference; the metric snapshot covers
the full input and the fluid-only backend receives its fluid restriction.

This mode cannot guarantee that MMG improves the fluid quality. It
prevents the known failure mode of damaging a good wall mesh while
trying to adapt the lumen. Without an enabled guard, fluid-only mode
is rejected rather than publishing an unverifiable selection.
