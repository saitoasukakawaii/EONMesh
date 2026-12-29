# MOPT-33: nonnested conservative cell-average transfer

Install SciPy using the existing optional dependency:

    python -m pip install ".[dissection]"

The source and target must be independently verified, conforming,
nonoverlapping Tet4 mesh bundles covering the same physical material
domains. The target does not have to be a nested refinement. Supply a
finite NumPy .npy array containing one P0 cell average per source cell
in volume.vtu cell order; additional dimensions are component indices.

    python -m eonmesh.conservative_remap SOURCE TARGET source_field.npy -o REMAP
    python -m eonmesh.conservative_remap SOURCE TARGET source_field.npy -o REMAP --check

The overlap operator uses a deterministic AABB tree to avoid a dense
source-target search matrix. Feasible intersections of the eight
supporting planes generate the convex intersection polytope; SciPy
ConvexHull computes its volume in a normalized local coordinate frame.
For source cell i and target cell j, the physical intersection measure
w_ij must be nonnegative and remain in one material. Both the source
and target volume coverage must close per cell, within the declared
relative tolerance (default 2e-9, maximum 1e-8). No column or row
renormalization hides gaps or excessive overlaps.

The transferred average on target cell j is

    u_j = sum_i w_ij u_i / V_j.

The field integral is checked independently for every material and
component, including signed components using absolute contribution
scale. A cross-material intersection or changed domain is rejected.
A candidate-pair budget prevents uncontrolled search work.

Output: overlap.npz (zero-based source and target cell indices, raw
physical intersection volumes, original cell volumes and regions),
field.npy, remap.json (source/target manifest and field hashes,
coverage and conservation errors, output hashes). The check mode
recomputes retained intersection geometry, both coverage sums and
the output field; it does not repeat the BVH search or run a solver.
All writes publish a fresh directory atomically.

The analytic test changes the location of a split on one edge of a
unit tetrahedron from 0.4 to 0.6: the expected overlap matrix is
[[0.4,0.2],[0,0.4]]/6 (target rows, source columns). Tests also exercise
translated/scaled geometry, signed components, material barriers,
missing coverage and rehashed tampering.

Scope limits: floating-point convex intersection with conditioning
and coverage checks, not exact-predicate geometry certification.
The input meshes must not self-overlap; cell coverage alone cannot
prove this. Near-degenerate intersections may fail closed. No
anatomical sublabels, arbitrary P1 projection, momentum or velocity
constraint reconstruction, native FSI restart, MPI search/migration
or production-scale performance claim. The nested transfer remains
the preferred cheaper path for verified nested refinement.

## Current Python search and integration

The tree still charges each candidate to `max_pairs`. A search-local
cache holds at most 1024 cells per mesh. It puts their supporting planes
on a common dyadic integer lattice. For a well-conditioned pair, a plane
with all opposite vertices on or outside it proves zero volume. Thin
elements and large size ratios still go through the conditioning checks.
Touching cells have zero measure. The filter uses no distance tolerance.

The usual normalized Qhull path remains in use. For ambiguous results the
exact fallback tests eight input corners and at most 48 edge-plane
crossings. At an extreme point of the convex intersection, at least three
independent supporting planes meet. Three planes from one operand give a
corner. Two from one operand and one from the other give an edge crossing.
Coincident planes and endpoint hits are handled by the corner and
active-plane tests. Integer homogeneous coordinates merge duplicate hits.
Clearing their denominators permits exact face orientation and volume
accumulation through the final conversion to binary64.

Reference P1 projection and its independent audit each traverse the tree
once. Each computes its own right-hand side during its own search. A
positive same-material overlap counts toward `max_intersections` before
integration, and both coverage checks must pass before publication.
The constrained [P1 projection](p1-conservative-projection.md) can also
return its P0 map for cell data in the same remeshing event.

### Reproducible moving layer example

Install the surface and dissection extras, then run
`python -m tests.benchmark_layer_overlap --repeat 3` from the repository
root. The benchmark uses the tube and insertion recipes in `examples/`.
It changes three layers to four at 0.15 mm total thickness and four to
three at 0.10 mm. Only the layer stack participates in the search.
Each reported time covers map assembly and validation. The script also
records input sizes, candidate counts, and digests of all map arrays.
Compare digests in the same environment, since linear algebra libraries
and hardware can affect rounding.

On one machine with Python 3.12.16, NumPy 2.5.5 and SciPy 1.18.1, the
median of three runs using the same script on both revisions was

| Map | Candidates | Positive | `aafb844` (s) | Current (s) |
| --- | ---: | ---: | ---: | ---: |
| P0, 216 to 288 cells | 8640 | 2275 | 2.333 | 0.631 |
| P0, 288 to 216 cells | 8628 | 2287 | 2.382 | 0.653 |
| P1, 216 to 288 cells | 8640 | 2275 | 4.288 | 0.775 |

All three digests matched the earlier revision. The timings apply to
these pairs only and exclude mesh generation, the global solve and disk
replay. The milestones below document earlier implementations and their
measurements, including the previous plane-triple fallback.

## MESH-59A1: rational fallback for Qhull precision failures

The fast normalized half-space / Qhull path is retained. If Qhull rejects
its approximate candidate vertices, the bounded fallback reconstructs
the eight supporting half-spaces from the original binary64 tetrahedra
using exact rational arithmetic. It enumerates at most 56 plane triples,
constructs and deduplicates supporting face polygons, triangulates each
face and computes the exact rational tetrahedral piece measures. It
neither joggles vertices nor loosens geometry/coverage tolerances.

P0 consumes the exact-derived total volume; P1 and common-refinement
quadrature consume the exact-derived piece weights. This avoids
reconstructing a thin piece's determinant after its coordinates are
rounded to binary64. Basis evaluation and accumulation remain floating
point, and all existing total-volume, first-moment and material gates
remain in force. Positive but unrepresentable piece weights fail closed.
The shared geometry layer also checks the explicit hull subdivision
against Qhull's total volume after a normal return. A disagreement
beyond the existing 2e-10 relative gate triggers the same rational
fallback before P0, P1 or common-refinement consumers use the measure.
This is not a guarantee of exact classification for all normal returns
or early lower-dimensional exits.

The regression data in `tests/fixtures/mesh59-current-pairs.json` contain
three original near-degenerate current-configuration cell pairs from
the accepted MESH-58A source ZIP, covering both BDF2 histories. The
test forces the Qhull exception for deterministic coverage across
SciPy versions; it also checks analytic volumes and P1 block symmetry.
No physical solver case is rerun. These are local intersection
regressions, not full-mesh current projection qualification.

An additional archived pair (endpoint, fluid cells 4 and 0) exercises
the successful-Qhull subdivision defect. A deterministic test injects
a normal hull return with an inconsistent volume and checks that all
three consumers retry. Isolated offline whole-domain reconstruction
motivated this repair; complete cross-mesh projection and solver
qualification still require their own acceptance evidence.

## MESH-59A2: exact classification of ambiguous early exits

Candidate deduplication and the numerical rank test are not proofs of
zero intersection volume. For overlapping AABBs, both early exits now
retry the original binary64 halfspaces through the bounded rational
fallback. The fallback first checks for exact supporting-face separation:
if every vertex of the opposing tetrahedron is on or outside a face,
there is no positive volume and no triple-plane enumeration is needed.
Other configurations continue to the existing bounded enumeration.

The P0 overlap, P1 cross mass and common-refinement pieces share this
classification. Analytic tests cover a tiny cap and an almost planar
slab, reversal symmetry, exact contact, separation with overlapping
AABBs and the unchanged identical-cell fast path. Existing coverage,
conditioning, conservation and moment tolerances are not relaxed.

This closes only the deduplication and rank early exits, not every
possible false positive or inaccurate successful fast hull. More pairs
may enter the rational path; large-scale overhead must be measured before
claiming production performance. No solver or full-domain transfer
qualification is implied by these pair tests.

## MESH-59A3: underresolved positive-volume hulls

A normal Qhull return can agree with its explicit subdivision while
both integrate the wrong candidate polytope. The dyadic analytic slab
regression has thickness d=2^-36 and physical volume

    d/2 - 3*d*d/4 + 7*d**3/24.

On NumPy 2.3.5 / SciPy 1.17.0, the previous path returned one third
of that volume in both operand orders, with no Qhull exception or
subdivision failure. The geometry screen now sends candidate sets
with smallest singular value at most 64*eps/2e-9 times
max(1, largest singular value) to the original-coordinate rational
fallback before Qhull. This is a conservative heuristic motivated by
the normalized roundoff scale and default coverage gate, not a proven
error estimate or exact certificate for the remaining fast path.
No existing coverage, conservation, conditioning or moment tolerance
is changed.

The regression enforces this dispatch independently of Qhull version,
checks physical volume, P1 transpose symmetry and common-refinement
weights under dyadic translations and scales, and confirms a resolved
slab still uses Qhull. The two new isolated tests passed.

A deterministic diagnostic sample (NumPy seed 5903, 96 uniformly
sampled AABB candidate pairs without replacement from each of the
two fluid histories in target-1 of original artifact 16716964797)
found 9892 and 9912 candidates overall. The old and screened paths
both invoked the rational fallback 95/96 and 94/96 times respectively.
The selected 18 and 12 positive overlaps agreed with the exact
reference to at most 3.43e-13 relative error; neither path produced
a false positive in this sample. This is not full-domain coverage
qualification or a performance claim. The high existing fallback
rate motivates an independent separation-filter and performance
study; no previously verified physical solve was repeated.

## MESH-59C1: exact dyadic separating-axis certificates

Before constructing Fraction halfspaces for the bounded rational
intersection, represent the original binary64 vertices on a single
dyadic integer lattice, translated by an exact common origin. Python
integers avoid fixed-width overflow. Validate both tetrahedra with the
integer supporting planes, then check the eight oriented face normals
and at most 36 edge-cross axes. A nonzero axis whose projection
intervals are disjoint or touch cannot admit positive 3D intersection
volume. Zero cross products are skipped; there is no numerical
separation tolerance. Both strict separation and exact boundary
contact can return zero without triple-plane enumeration. Remaining
pairs use the unchanged Fraction construction and quadrature weights.
The ordinary Qhull path, coverage, material, conditioning and moment
gates are unchanged.

The tests include an overlapping-AABB pair with no supporting-face
certificate (requires an edge-cross axis), dyadic rescaling and
translation, operand reversal, exact contact, a tiny positive cap
and invalid tetrahedra. Three new tests and both MESH-59A3 tests
passed in isolated copies of the relevant kernels.

Replay of the same 192 sampled current-geometry AABB candidates from
the MESH-59A3 diagnostic (seed 5903, pinned source artifact 16716964797,
SHA-256 b568d609d60839b56309a8107aa0558fc15fdab6ae74f2e043996f82497aad94)
compared the preceding exact fallback against the new exact fallback
on every pair. All zero/positive classifications, vertices, faces,
piece weights and volumes were identical. Triple-plane enumeration
calls fell from 19 to 18 (endpoint, 18 positive) and from 13 to 12
(previous history, 12 positive). On the local NumPy 2.3.5 /
SciPy 1.17.0 isolated process, median of three runs was 266.68 to
239.87 ms and 205.67 to 171.47 ms respectively. These small-sample
timings isolate the exact intersection routine, not AABB search,
full-domain transfer, or a production performance guarantee. No
previously validated physical case was rerun.

## MESH-59C2: bounded immutable cell cache and integer feasibility

Cache each tetrahedron's exact dyadic lattice, anchor, oriented
supporting planes and edges using a 512-entry LRU keyed by the twelve
original binary64 coordinates in vertex order. Values are immutable
tuples, not references to mutable mesh arrays or cell IDs. Changes
to ALE coordinates use a different key; eviction only affects
performance. Each pair lifts both lattices to the finer common
lattice and translates to the first cell anchor. Plane offsets are
transformed exactly; normal and edge directions need only their
original positive scaling.

Reuse these integer planes for separating-axis checks and Cramer
triple solves. Normalize a nonzero determinant to positive sign
and check each halfspace by integer numerator cross-multiplication.
Only feasible vertices are converted to Fraction in physical
coordinates. Their exact active-plane masks replace redundant
rational face membership tests. The previous face triangulation,
rational volume calculation, and final floating conversion are
unchanged. No pair result or quadrature output is cached. The
ordinary Qhull path and all coverage/conservation gates are unchanged.

Three new isolated tests and five inherited tests passed. They
cover mixed dyadic scales, tiny caps, reversal, cache hits, mutable
coordinate changes, bounded eviction, exact separation and a
partial-overlap analytic oracle. In addition to all 192 pinned
archive sample pairs (seed 5903), 360 ordered nondegenerate
random/dyadic test pairs (seed 5902, including 258 positive overlaps)
matched MESH-59C1 classifications, vertices, faces, weights and
volumes exactly.

With NumPy 2.3.5 / SciPy 1.17.0, three-run median isolated exact
fallback timings in milliseconds, same 96 AABB candidates per
history as MESH-59C1:

| History | MESH-59C1 | MESH-59C2 cold | MESH-59C2 warm |
| --- | ---: | ---: | ---: |
| Endpoint | 211.227 | 73.449 | 70.049 |
| Previous | 127.194 | 35.118 | 32.498 |

Cold runs clear the cell cache immediately before each sample pass;
warm runs prepopulate the cache. Cold within-pass cache hits were
40/192 and 44/192 respectively. These are local, small-sample
routine timings, not a full-domain speedup, memory qualification
or solver validation. No previously accepted physical case was
rerun. Full repository CI and full-domain benchmarks remain required.

## MESH-59C3/59B: complete archived current fluid geometry

The new archive workflow uses the exact original ZIP from artifact
16716964797, verifies both neutral and projected snapshot digests,
and checks the one- and two-rank target snapshots are byte-identical.
It enumerates every overlapping AABB for each of the two fluid
histories (216 source and 216 target Tet4, 68 nodes per side).
The preceding exact algorithm is loaded from the immutable MESH-59C1
commit and checked against its Git blob digest. Compare all exact
classifications, vertices, face triangles, piece weights and volumes
element by element, then audit the actual P0 and P1 pair kernels
against those measures, including per-cell volume and P1 first-moment
coverage. Candidate and positive counts are pinned to the source data.

Local isolated kernel replay on Python 3.13.5, NumPy 2.3.5 and
SciPy 1.17.0 with single-thread BLAS gave:

| History | Candidates | Positive | Previous exact (s) | Cached exact cold (s) | Max P0 coverage | Max P1 first moment |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Endpoint | 9892 | 1959 | 26.433 | 8.082 | 4.462e-12 | 8.925e-12 |
| Previous | 9912 | 1952 | 25.640 | 8.188 | 3.020e-14 | 6.062e-14 |

All 19804 exact outputs matched element by element. Actual P0/P1
classification agreed on every candidate. Cold within-pass cache
hits were 19376/19784 and 19416/19824 respectively. These are
single-pass timings, not a repeated full-solver performance claim.

The workflow additionally applies the production P0 transfer and
constrained P1 projection to archived signed velocities, keeping all
50 boundary trace velocities exactly fixed, and compares the P1
solution to an independent dense mass/mean KKT solve. The report
records signed momentum conservation, free-row residual, and fixed
trace error, as well as timing, cache counts and Linux process peak RSS.
The full repository-integrated gate is required before acceptance.

This gate is intentionally fluid-only. It does not enforce stabilized
pressure equations, qualify solid current-domain remap, replace
the previously documented strict-current divergence infeasibility
result, or demonstrate physical FSI continuation. No original
physical solver case is repeated.
