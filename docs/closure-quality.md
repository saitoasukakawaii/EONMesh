# MESH-07/08/13 — anatomical acceptance and geometric quality repair

`eonmesh anatomy-check MESH --strict --collision` reconstructs each of the
five anatomical material surfaces from the common-node Tet4 mesh. It tests
face-connected lumina, each distinct tear component's two lumen contact
areas, unexpected direct TL/FL or exterior tear contacts, material oriented
edge closure and physical exterior patch ownership. Optional CGAL checks
the union of all material facets exactly once. Missing CGAL cannot be
reported as a pass. The strict check is a research policy for explicitly
separated five-label anatomy, not a clinical diagnosis; existing imports
retain their original behavior. A valid domain mesh alone does not prove a
valid tear annotation. Multiple flap/wall components are reported.

Add to the top level of a recipe:
```json
"repair":{"target":0.45,"passes":3,"max_moves":2000,"min_relative_volume":0.01}
```

Repair is a bounded local geometry operation, not a replacement for the
EONSim PDE optimizer. All exterior and region/anatomy interface vertices
are exactly fixed. For each low-quality cell star it tries neighbor and
quality-weighted face centroids with backtracking. An accepted move must
improve the worst incident mean ratio, not reduce the cumulative sum of the k worst incident qualities for any k, and keep positive volumes above a relative input-cell floor.
No relabeling, reconnection or silent geometry changes. The input snapshot
and receipt are hashed; check rederives the before/after material lower-tail cumulative quality distributions, volume, locked nodes and connectivity. A stationary result
is valid but is not claimed to improve quality. This intentionally
conservative fixed-topology method may not repair bad cells with all nodes
locked. It cannot be combined with MMG, PDE, or mixed prism stages yet.
