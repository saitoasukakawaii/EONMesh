# Tet4 topology audit

Run the independent topology diagnostic on an existing mesh bundle:

```bash
eonmesh topology out/branch
eonmesh topology out/dissection --strict
eonmesh topology out/hybrid/tet4 --strict
```

The command first runs the existing bundle verifier, then reconstructs each
fluid/solid domain and emits JSON without modifying the bundle. Tetrahedral
components require a shared complete face; boundary/patch components require a
shared complete edge. Reported component sizes are sorted descending.
A domain's entire oriented boundary includes its side of the FSI interface.
Open, non-manifold and inconsistently oriented edges are counted separately.

`--strict` returns a nonzero exit code if any domain has more than one
face-connected component or its complete boundary has open, non-manifold or
orientation-conflicting edges. Individual patch open edges and multiple patch
components are diagnostics, not automatic failures. Multiple closed boundary
components may legitimately bound a connected domain. The JSON is emitted even
on strict topology failure.

This is a connectivity/edge-manifold test, not a global intersection or
vertex-link manifold test. It does not prove physical validity or CFD/FSI
convergence. Wedge6 bundles must be audited through their companion Tet4 bundle.
No optional numerical dependency is added.
