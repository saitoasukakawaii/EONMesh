# MESH-58F2E: simultaneous reference/current signed momentum

At each fixed-geometry history layer, let C0 and C1 be the reference
and current volume-normalized P1 mass row sums restricted to the
free velocity nodes. Require both original signed source integrals
while holding the complete trace fixed. Minimize the velocity
correction in the consistent **current** mass norm. The reference
integral is a second constraint, not an alternative objective.

Form the 2-by-n constraint matrix C, not its ill-conditioned squared
Schur matrix. With C=U S V^T, use retained orthonormal rows V^T
and RHS S^-1 U^T h. The numerical rank cutoff is
64*binary64_epsilon*max(C.shape)*largest_singular_value.
Factor the sparse free current mass once, solve the retained
orthonormal-row Schur problem, and re-evaluate both original
integrals and transformed stationarity from the stored velocity.
Dependent compatible rows are allowed; incompatible or no-free-node
cases are rejected unless the original physical constraints meet
their unchanged gates. The original signed momentum error limit is
5e-10 times each source absolute integral plus the shared per-measure
64-epsilon roundoff floor. No row-rank decision relaxes that limit.

The optional reference_required/reference_absolute_scale parameters
on project_three_layers select the two-measure path without changing
the default single-current-measure behavior. Recompute the genuine
BDF2 rates and fixed-tau endpoint pressure afterward.

Four new and four inherited isolated tests passed (NumPy 2.3.5 /
SciPy 1.17.0). Independent local raw-HDF5 archive replay reused the
authenticated original source and independently reconstructed older
reference state, not a physical solver rerun.

| Layer | Reference relative error | Current relative error | S_min | Max velocity correction |
| --- | ---: | ---: | ---: | ---: |
| Endpoint | 1.319e-16 | 8.696e-18 | 6.762e-7 | 2.074e-7 |
| Previous | 1.770e-17 | 3.332e-16 | 3.464e-7 | 1.455e-7 |
| Older | 8.343e-18 | 1.762e-16 | 8.315e-8 | 3.453e-8 |

Largest singular values are about 0.130282; all three ranks are 2.
Independent Gram-Schmidt/dense KKT velocity correction differences
were 5.427e-14, 2.119e-13 and 4.821e-15. All fixed trace and BDF2
trace rates remained exactly equal. Final endpoint pressure maximum
was 2.566e-16. The new integrated archive gate checks the native
reader, reconstructed older layer, both physical measures and
independent dense KKT, plus the natural-traction pure fluid residual.

The near-parallel constraints amplify the correction: endpoint
max velocity change is 2.074e-7 versus 2.251e-12 with the single
current constraint. The independent pure-fluid free momentum max
remains 2.780e-5 (L2 6.687e-5); the best constant pressure shift
leaves L2 6.685e-5. Record this blocker rather than claim momentum
equation balance. These are diagnostic states, not native restart
qualification, global coupled minimizers, solid/ALE residual audits,
or physical FSI continuation.

    python -m tests.verify_joint_history_archive accepted.zip evidence/dual-momentum --dual

Full repository CI is still required. Original archive inputs remain
unchanged; no previously accepted physical case was rerun.
