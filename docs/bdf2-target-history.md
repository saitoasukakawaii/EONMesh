# MESH-58F2A: authentic third BDF2 reference layer

The pinned MESH-58D archive includes all three accepted source
generations but only the last two projected target layers. Reconstruct
the missing oldest layer from accepted step 1, never by extrapolation.
Require exact previous/current field links for velocity, pressure,
mesh and solid displacement, consecutive accepted clocks, unchanged
physics signature, matching native source geometry and byte-identical
rank-1/rank-2 target snapshot and cross-mass evidence. Preserve the
previously accepted target endpoint and previous layer unchanged.

Reuse the retained reference P1 operator when its actual blocks pass
the current geometry kernel's existing verification tolerance. An
authenticated older operator may differ after MESH-59A3: report the
offending pairs and rebuild only that material's bounded reference
overlap search with the same coverage, material and moment gates.
No general recovery from invalid hashes or invalid map coverage is
allowed. Project only the seven fluid and six solid active components
of the missing oldest layer, preserving exact tagged traces and
signed reference integrals. Reconstruct the endpoint BDF2 rate from
actual accepted dt values. Independently compare the new solution to
a dense mass/mean KKT solve and require exact source-target trace
rates. Store an extra NPZ sidecar, cross-mass blocks and multipliers
plus a digest-bound JSON report; do not change native restart schema.

Four history-contract unit tests passed locally. Independent raw
HDF5 ownership replay, using the pinned ZIP and current isolated
intersection core, found 438 unchanged fluid blocks, three old solid
blocks outside the original entrywise geometry gate, and a rebuilt
solid map with 5094 candidates / 422 positive blocks. The rebuilt
solid first-moment error was 1.442e-11, below 2e-9. Dense independent
reference projection of the actual oldest layer gave:

| Domain | Fixed trace nodes | Reference integral relative error | Min target J |
| --- | ---: | ---: | ---: |
| Fluid | 50 | 1.762e-16 | 0.9999978032 |
| Solid | 80 | 9.452e-17 | 0.9999803602 |

All 32 common fluid-solid interface nodes matched in velocity and
displacement exactly. The endpoint fluid velocity and ALE velocity
derivatives matched the original source at all 50 fluid trace nodes
exactly. These local results are from independent dense projection
and isolated kernels, not the complete native-reader / sparse
production CI. The new archive workflow requires that integrated
gate, including independent dense KKT comparison.

    python -m tests.verify_bdf2_target_history_archive accepted.zip evidence/third-history

This is a reference transfer of the oldest layer only. It does not
claim current-configuration momentum projection of all three layers,
pressure correction, full FSI residual balance, or strict-current
continuation. No previously validated physical solve is repeated.
