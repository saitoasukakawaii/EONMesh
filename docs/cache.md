# MESH-17: verified local batch reuse and restart

```bash
eonmesh batch examples/branch-closure.json -o runs/attempt-1 --cache local-cache
# After interruption or a failed candidate, keep the cache and choose a new output:
eonmesh batch examples/branch-closure.json -o runs/attempt-2 --cache local-cache
```

A completed case is copied into an atomically published local cache entry after
bundle and requested strict topology checks. The full batch still publishes
transactionally. An interrupted batch leaves already accepted case entries;
the next invocation skips meshing for their exact identities. Failed cases are
not cached. Ranking and cross-candidate volume/area checks are always
recomputed; cached individual cases do not imply that all comparison gates pass.
Existing output directories are never overwritten. The cache must be separate
from the output directory. No automatic deletion or upload.

Keys cover the resolved JSON recipe, geometry SHA-256, all EONMesh Python
source bytes, relevant dependency versions, Python/platform, selected execution
environment and external MMG/EONSim executable hashes when used. This is a
conservative local execution identity, not a hermetic build attestation:
unrecorded shared-library changes under the same version require a fresh
cache. Each hit checks the complete file inventory, hashes and current semantic
mesh checker, then copies the verified bundle to a fresh directory (no hardlinks).
A corrupt entry fails the case rather than silently being overwritten. Inspect
the local cache or use a new cache directory. Cache receipts are not signed.
Keep sensitive medical geometry, recipes and their cached copies in controlled
storage, not GitHub. Without --cache, behavior is unchanged.
