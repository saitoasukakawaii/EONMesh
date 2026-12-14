# MESH-46: packed native checkpoint state migration

The existing read-only native state audit and neutral import packer now
accept a packed native partition directly. Validate producer receipt,
file and manifest identities, exact per-rank array byte digest, dtype,
rank offsets and fingerprint. Read only the requested rank hyperslab;
never expand it into legacy files. Both source and target can be packed,
with different MPI rank counts. The existing native solver validates
identity and rebuilds reduced unknowns on import. Checkpoint files
remain the solver's normal rank-local v3 files. The reference state
transfer still gathers source nodal arrays in the Python audit process
(up to 1M Tet4); no scalable distributed field transfer claim. Actual
qualification uses a distinct six-step FSI fixture, 2-rank packed source
at step 3 to 4-rank packed refined target, and a native restart control.

## MESH-56: rank-independent full-file integrity reads

For one successful serial source audit, the packed partition's complete
SHA-256 is checked twice (initial snapshot and final verification), not
once per rank. The target pack checks twice while reconstructing the
partition and once before publishing the transfer. Every hyperslab still
checks its exact digest, dtype, offsets and fingerprint against the same
producer receipt. Changes to the packed file, manifest or producer receipt
are rejected at audit completion; final publication also rechecks the
unique native partition files and producer receipt. No persistent digest
cache, no bypass of per-rank checks, no parallel state migration claim.
The real packed FSI qualification counts full-file hash invocations and
retains the original continuation and conservation acceptance limits.
