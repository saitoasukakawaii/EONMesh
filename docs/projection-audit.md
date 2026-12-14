# MESH-50: solve-free common-refinement projection audit

MESH-49 writes a reference P0/P1 candidate and source-linked receipt.
The separate audit command reconstructs the weak equations without calling
the production projection or sparse linear solver.

```bash
python -m eonmesh.projection_audit source target source.vtu projected \
  --settings projection.json --domain fluid --field-name u
```

Pass the same expected settings, material domain, field name and optional
`--displacement` as the original projection; the expected identity comes
from the caller, not an untrusted receipt. The audit checks source/target
manifest hashes, source field and output file hashes, bundle readback and
exact target coordinates and connectivity. Original numerical receipt
claims are not used as the audit verdict. Rehashed incorrect output must
still satisfy the reconstructed equations.

P0 independently checks every cell-weighted overlap balance. P1 integrates
affine products at four degree-two exact quadrature points on each overlap
subtetrahedron and computes the target mass action directly elementwise.
The normalized weak residual is checked for each component and each row
against its lumped test-function measure (tolerance 1e-9). Components are
normalized separately, including exactly zero components, so a large
pressure component cannot hide an error in a small displacement component.
The signed reference integral is checked separately using the component's
absolute source nodal integral as the cancellation scale. The output JSON
is fresh audit evidence; the original candidate is never modified.

This is a bounded serial reference audit, sharing the MESH-49 intersection
geometry kernel and mesh validation. It is independent of the projection
linear solve and moment assembly, not an independent proof of geometric
overlap correctness. It does not certify ALE mass/momentum, divergence,
FSI constraints, native restart or distributed performance. Run it for a
new candidate or changed evidence, rather than repeatedly solving a
previously qualified unchanged case.
