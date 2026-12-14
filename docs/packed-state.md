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
