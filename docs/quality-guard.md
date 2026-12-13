# MMG quality guard (MESH-09)

Add `quality_guard` to the existing `adapt` recipe, for example:

```json
{"mode":"uniform","size":0.9,"preserve_surface":true,
 "quality_guard":{"on_degradation":"rollback","max_min_drop":0,
                  "max_p05_drop":0,"max_mean_drop":0}}
```

Drops are absolute dimensionless mean-ratio differences in [0,1], tested
separately for minimum, fifth percentile and mean in every material region.
The default action when the opt-in guard is present is reject. Rollback retains
the original valid mesh only for quality degradation; malformed results,
geometry/volume violations and backend execution failures still fail closed.
The final global quality threshold still applies. Without the guard, existing
recipes retain their previous behavior.

Guarded bundles store both input and candidate geometry/labels as VTU. The
checker recomputes their statistics, selected geometry, regional volume limits
and locked surfaces independently of the backend. A later PDE optimization
is checked separately; its input must agree with the guard selection.
Extra snapshots cost disk space and are opt-in.
