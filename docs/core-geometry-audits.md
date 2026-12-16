# CORE-05–12 — mesh geometry foundation and acceptance gaps

This branch extends CORE-02–04, without adding physical equations, material
constitutive solvers, time integrators, or FSI Newton corrections.

| Stage | Delivered in this branch or prerequisite | Still required for full stage qualification |
| --- | --- | --- |
| CORE-05 | Discrete tagged triangular surface seams, sharp edges and corner/feature vertices | Connect feature constraints to OCC surface projection and general surface remeshing; prove CAD/trim fidelity |
| CORE-06 | Complete oriented Wedge6 layer columns; verify straightness, relative growth and generated thickness | Robust layer generation on curved branches, variable thickness, collision-aware local layer termination |
| CORE-07 | Pyramid5 quality and bounded Tet4/Wedge6/Pyramid5 face incidence | Conforming generation, Hex support and solver exchange |
| CORE-08 | Tet10 cubic determinant Bernstein gate with positive/failed/unresolved classification | Curved-node generation/projection, subdivision of unresolved cells, high-order mixed and curved geometry IO |
| CORE-09 | Deterministic cavity conflict coloring on supplied global IDs across owner ranks | MPI proposal exchange, ownership, atomic cavity commit, ghost updates, rollback |
| CORE-10 | Bounded blocks for Tet4 angles, Pyramid5 and Tet10 Jacobians; existing mesh-size guards | Measured million/ten-million-cell wall time, memory and distributed scalability |
| CORE-11 | Angular quality by physical region, anatomy and their intersection | Real patient-derived meshes, complex branch/tear/wall geometry and anatomical qualification |
| CORE-12 | Verified-bundle CLI angular report and on-demand workbench quality report/export | Full interactive editing, robust mixed/high-order viewing, project/session management and release acceptance |

## New array APIs

- `surface_features.classify(points, faces, tags)`: open edges, tag
  seams, sharp normal changes, protected nodes and corners. It checks
  local orientation/incidence; it is not an OCC feature-curve oracle.
- `layer_columns.reconstruct_columns(wedges, npoints, layers)` returns
  wall-to-core point IDs. `audit_columns` checks prescribed straight
  growth and optional thickness. Generation checks absolute thickness
  in recipe units. Native prism readback independently checks relative
  spacing in SI units. Existing Jacobian/collision gates remain in force.
- `pyramid_quality.pyramid5_metrics(points, cells)`: explicit cyclic
  base corners and apex. Factor the collapsed-coordinate (1-t)^2
  singularity. The remaining determinant is bilinear in base coordinates,
  so its extrema occur at the corners. The reduced scaled minimum is
  dimensionless, volume is in coordinate units cubed. This is not a
  conforming hybrid-mesh generator.
- `tet10_quality.jacobian_audit(points, cells)`: explicit four corner
  nodes followed by EDGE_ORDER. The determinant is cubic; positivity of
  every scaled Bernstein coefficient above a numerical floor suffices
  in exact arithmetic. A negative sampled determinant fails, and an
  inconclusive bound is never counted as positive. The floating-point
  gate is not interval arithmetic or a file-format conversion.
- `cavity_schedule.schedule(footprints, priority=..., owners=...)`:
  every footprint uses globally unique vertex IDs and must include all
  read/write geometry. Each round has no shared footprint vertex. This
  is a serial planning API, not an MPI implementation; every operation
  must be revalidated when executed.
- `angular_quality.report`: minimum/maximum angle, minimum and P05
  margin, bad-cell counts and deterministic original zero-based
  cell IDs by region and anatomy. Angle margin measures distance from
  both 0 and 180 degrees. It is not a medical or solver-quality conclusion.

## Workbench and CLI

    eonmesh angle-check out/mesh --threshold 15 --limit 10

The CLI validates the input bundle and uses its pure Tet4 companion for
hybrid bundles, identifying that choice in the receipt. The GUI computes
quality on demand for pure Tet4 results and binds the report to the
current mesh identity and threshold; mixed users are directed to the
companion CLI. Report export is JSON. No edits to the original bundle.

Ten regression tests exercise feature seams/folds, layer chains,
Pyramid5 volume and inverted mapping, Tet10 affine/curved/invalid and
unresolved classification, cross-rank cavity conflicts, anatomy quality
and CLI readback. No test result is claimed before CI completes.

### CORE-07B — audit an existing transition

```python
from eonmesh.mixed_transition import audit_transition

points = [[0,0,0], [1,0,0], [0,1,0], [0,0,1], [1,0,1], [0,1,1],
          [.5,-1,.5], [.5,-.5,-.5]]
result = audit_transition(points, tets=[[0,1,6,7]], wedges=[[0,1,2,3,4,5]],
                          pyramids=[[0,1,4,3,6]])
```

This example joins a wedge side to the pyramid base and a pyramid side
to a tetrahedron. Volumes in block order are 1/8, 1/2 and 1/3. The
Wedge6 minimum determinant has volume units. Tet4 mean ratio and Pyramid5
reduced scaled determinant are dimensionless. Compare each metric only
within its own cell family.

Use zero-based IDs and omit unused blocks. The reference implementation
accepts one face-connected component with at most 50,000 cells. Each
entry of `result["faces"]` gives the outward node cycle, owner ID and
neighbor ID (-1 for exterior), with cells numbered in Tet4, Wedge6,
Pyramid5 order. Interior cycles must be opposite, exterior edges must
pair in opposite directions, and no triangle may use three nodes of
a quadrilateral. This is a node-incidence check. It cannot detect all
geometric intersections, coincident nodes with different IDs, or an
incorrect prescribed exterior. Generation, bundle formats and solver
export are unchanged.

### CORE-07C — build Pyramid5 transitions from split interfaces

Use the CORE-07B points above. The two triangles on the first prism
side belong to tetrahedra 0 and 2. Their common apex is node 6.

```python
from eonmesh.pyramid_transition import build_transitions

mesh = build_transitions(points, wedges=[[0,1,2,3,4,5]],
                         tets=[[0,1,4,6], [0,1,6,7], [0,4,3,6]],
                         tet_regions=[10,20,10])
assert mesh["pyramid_sources"].tolist() == [[0,2]]
assert mesh["retained_tet_ids"].tolist() == [1]
assert mesh["pyramid_regions"].tolist() == [10]
```

Reuse the original coordinates with the returned tets, wedges and
pyramids. Wedge rows are unchanged. Preserve external metadata by node
cycle and source row IDs. Pass tet_regions for material boundaries.
Omitting it treats the tetrahedra as one material. Other cell fields
require a caller-defined transfer rule.

Both diagonals are supported. Each split must contain two oppositely
oriented interface halves relative to the wedge and one common apex.
The four side triangles survive, while the shared internal triangle
and the split base are replaced by a single conforming base. The
perpendicular offset of the fourth base vertex from the first three
must be at most 1e-12 times the largest coordinate span of the base.
Each replacement must conserve volume to relative tolerance 1e-10.
The full output passes the CORE-07B audit before return.

Input requires both cell types and at most 50,000 cells in total.
A conforming input may produce zero pyramids. Any unsupported split
fails the whole call without changing the inputs. This local operation
does not insert points, remesh different-apex cavities, detect all
geometric overlaps or modify existing bundle and solver formats.

### CORE-07D — different-apex cavities and mixed VTU output

Opt in with `rebuild=True` when the split triangles have different
apices. A unique bridge tetrahedron must contain both apices and the
split diagonal. The three tetrahedra must share a material. Their six
vertices define an arithmetic mean. Coning the six outer triangles to
that point produces six Tet4 cells plus a Pyramid5 against the wedge.
Failed visibility (nonpositive cone Jacobian), changed cavity volume,
ambiguous topology or an invalid final mesh rejects the whole call.
The 50,000-cell cap applies before and after conversion.

```python
from eonmesh.pyramid_transition import build_transitions
from eonmesh.transition_vtu import write_transition_vtu

points = [[0,0,0],[1,0,0],[0,1,0],[0,0,1],[1,0,1],[0,1,1],
          [.8,-1,.2],[.2,-1,.8]]
r = build_transitions(points, wedges=[[0,1,2,3,4,5]],
                      tets=[[0,1,4,6],[0,4,3,7],[0,4,7,6]],
                      tet_regions=[10,10,10], rebuild=True)
write_transition_vtu("mixed.vtu", r["points"], tets=r["tets"],
                     wedges=r["wedges"], pyramids=r["pyramids"],
                     regions=[*r["tet_regions"], 20, *r["pyramid_regions"]])
```

Use the returned points. Each rebuilt_pyramid_ids entry corresponds to
one appended point and six consecutive tetrahedra after retained_tet_ids.
For each pyramid, pyramid_sources records its two interface rows and
bridge_ids gives the third source row (-1 for simple coalescence).
Transfer continuous fields separately. No field interpolation is implied.

VTU output is a volume visualization with region and volume arrays in
Tet4, Wedge6, Pyramid5 order. Use an unused path on a filesystem with
hard links. The writer audits connectivity and reads back the staged
VTU before publication. Coordinates retain their input units. Boundary
tags, restart fields and solver bundles are outside this export.

### CORE-07E — labelled Gmsh 2.2 ASCII exchange

Use the CORE-07B example points in metres and the original connectivity.
Supply each exterior face once in either cyclic direction. The example
uses distinct demonstration IDs. Replace these with the physical groups
of the actual problem before configuring a solver.

```python
from eonmesh.transition_msh import write_transition_msh

faces = [(0,1,2), (3,4,5), (1,2,5,4), (0,2,5,3), (1,4,6),
         (3,4,6), (0,3,6), (1,6,7), (0,6,7), (0,1,7)]
counts = write_transition_msh(
    "exchange", points, tets=[[0,1,6,7]], wedges=[[0,1,2,3,4,5]],
    pyramids=[[0,1,4,3,6]], regions=[10,20,10],
    boundary=[(face, 100+i) for i, face in enumerate(faces)])
assert counts == {"fluid.msh": 3, "solid.msh": 3}
```

- `mixed.msh` keeps Tet4, Prism6 and Pyramid5 (types 4, 6, 7), exterior
  triangles and quads, and one fluid-oriented copy of each material
  interface (tag 3). Use a mixed-capable consumer.
- `fluid.msh` (10) and `solid.msh` (20) are written for the regions
  present. They target the EONSim Tet4 ASCII input subset, types 2 and 4.
  Each domain has dense one-based local IDs. Match traces by coordinates.
  With both regions present, reserve fluid tag 3 and solid tag 13 for
  the derived interface. Each side faces out of its own domain.
- Each quad must be planar within the CORE-07C tolerance. Pulling from
  the smallest global node ID makes the diagonal independent of local
  face orientation. Each child must have positive volume. Each parent
  volume must agree with its children within relative tolerance 1e-10.
  Reconstructed oriented faces must exactly match the tagged triangles.
  The output directory must be new. No conversion of units, field
  interpolation, solver case configuration or physical solve is performed.

### CORE-07F — FSI interface IDs and native partition readback

Two-domain exports include `interface.json` version 1. Each row of
`nodes` contains one-based node IDs for mixed.msh, fluid.msh and solid.msh
in that order. The rows are sorted by mixed ID. `mixed_triangles` lists
the triangulated interface in mixed node IDs, outward from the fluid.
Reverse the cycle on the solid side. The IDs describe the exported files,
not solver algebraic indices or rank-local numbering.

The native reader requires disjoint physical boundary tags across the
two domains, including interface IDs 3 and 13. The exporter rejects
collisions and any point shared outside the matched interface before
publishing the directory. Single-domain exports have no interface file.

The PDE backend integration workflow exercises an eight-slab, millimetre
scale box/prism fixture through the pinned EONSim FSI importer. It checks
the joined Tet4 counts (53 nodes, 120 cells, 86 exterior triangles),
regional volumes and patch areas against analytic expectations, then
checks ownership, tags and ordered connectivity on every native METIS/HDF5
partition at 1, 2 and 4 ranks. The reader consumes the two domain MSH
files directly and matches them independently of the JSON mapping.
This test covers import and partition preparation only.

### CORE-07G — single-branch vessel transition generator

Supply lumen coordinates in metres with shape (stations, sectors, 3).
Each station has constant z, increasing along the branch. Use corresponding
counterclockwise points without repeating the first point. The profile
must be star-shaped about the vertex mean and retain its shape up to
uniform scaling and lateral translation. Nonuniform distortion, twist,
bifurcations and oblique stations are outside this generator's scope.

```python
import numpy as np
from eonmesh.vessel_transition import vessel_transition
from eonmesh.transition_msh import write_transition_msh

theta = np.arange(12)*np.pi/6
sections = .001*np.array([
    np.column_stack((r*np.cos(theta), r*np.sin(theta), np.full(12,k)))
    for k,r in enumerate([2,2,1.5,1,1.5,2,2])])
mesh, quality = vessel_transition(sections, core_fraction=.7, wall_fraction=.2)
write_transition_msh("stenosis", **mesh)
```

One Wedge6 band fills the fluid between the scaled core and the supplied
lumen. A positive wall_fraction adds a solid band with thickness measured
along each radial vector. Zero selects fluid only. The input lumen points
are retained exactly. For each slab the generator scores two conforming
core decompositions by their worst Tet4 mean ratio and selects the larger
score. It then detects split wedge faces and coalesces compatible pairs
into Pyramid5 cells. The report records the two candidate scores in
lower/upper order and the selected index per slab. This local objective
does not optimize all wedge or pyramid metrics. The pre-conversion mesh
is bounded at 50,000 cells.

The native integration fixture above uses a synthetic 50% radius stenosis.
Its polygonal frusta give independent expected volumes and patch areas
for joined FSI import and 1/2/4-rank partition readback. No patient-data
qualification or flow solution is implied.

### CORE-07H — curved single-branch Tet4 sweeps

Use registered planar rings in metres directly, or supply a sampled
centerline and local two-dimensional profiles. The frame starts from
the projection of initial_axis onto the first normal plane. Endpoint
tangents use the nearest edge. Interior tangents bisect consecutive
unit edges. Each step applies the minimal rotation between tangents.

```python
import numpy as np
from eonmesh.curved_vessel import sweep_sections, curved_vessel
from eonmesh.transition_msh import write_transition_msh

k = np.arange(6)
centers = .001*np.column_stack((.08*k*k, .2*np.sin(k), k))
t = np.arange(10)*2*np.pi/10
profiles = .001*np.array([np.column_stack(((1+.05*i)*np.cos(t),
                                           (.9-.04*i)*np.sin(t))) for i in k])
rings = sweep_sections(centers, profiles, initial_axis=[1,0,0])
mesh, quality = curved_vessel(rings, centers=centers, wall_fraction=.25)
write_transition_msh("curved", **mesh)
```

Use equal sample counts in corresponding order, counterclockwise when
viewed from downstream. Each polygon must make one star-shaped turn
around its center (default vertex mean). Each section plane must separate
all previous and following rings, including the optional outer wall.
This conservative restriction can reject tight bends. No branch junctions
or global self-intersection certificate are provided.

Warped side faces use a shared triangulation throughout each slab.
The slab_scores entries give the lowest Tet4 mean ratio for radial-first
ordering, its reverse, angular-first ordering and its reverse. Zero denotes
an invalid split. If all four fail, the slab is rejected. Set min_mean_ratio for an additional acceptance threshold.
core_fraction defaults to 0.7. wall_fraction defaults to zero and scales
radial vectors. Output contains only Tet4 cells, capped at 50,000.
CORE-07G remains the mixed-cell option for homothetic parallel rings.

The native test uses an independently specified faceted quarter torus
with a 12 mm bend radius, 2 mm lumen radius and 20% radial wall. It
compares joined volumes and patch areas against polygonal sector and
trapezoid formulas before checking the 1/2/4-rank partitions.

### CORE-07I — three-port surface and junction refinement

Use an existing open, connected Y lumen with three planar openings.
Install the surface extras for TetGen and libigl/CGAL. The inlet hint
and volume/length controls are in source coordinates. The scale converts
lengths to metres. The returned mesh uses SI coordinates.

```python
from eonmesh.bifurcation import bifurcation_mesh
from eonmesh.transition_msh import write_transition_msh

mesh, report = bifurcation_mesh(
    "examples/branch.obj", scale=.001, inlet_hint=[0,0,-3], outlet_axis=[1,0,0],
    max_volume=.05, junction_radius=1.5, max_edges=16,
    wall=dict(thickness=.18, layers=2, smoothing_iterations=5))
write_transition_msh("branch-exchange", **mesh)
```

Tag 1 goes to the opening whose mean vertex position is nearest the hint.
The two remaining centers receive 101 and 102 by increasing projection
on outlet_axis. Ambiguous choices fail. Confirm the returned port IDs
against the source anatomy. These geometric choices cannot infer flow.

For existing conforming Tet4 data use
`refine_junction(points, tets, regions, exterior, radius=.0015)` with
metre coordinates and a dictionary from sorted zero-based exterior
triangles to tags. The junction estimate minimizes the sum of distances
from the three cap cell sets on the fluid face-adjacency graph. Edges
are weighted by centroid distance. The radius is a graph distance.
Only complete interior edge stars whose parent cells lie in that ball
may split. The child mean-ratio floor defaults to 0.01. No eligible
split is an error. The exchange limit is 50,000 cells before and after
refinement. The graph estimate is mesh dependent and does not identify
an anatomical landmark or generate a missing branch from centerlines.

The full surface test uses the synthetic Y fixture with two wall layers.
A separate native CFD import test uses a three-port orthogonal duct
with known volume and patch areas for 1/2/4-rank partition checks.

### CORE-07J — multiple junctions from an explicit outlet tree

Pass `outlet_tree=(101, (102, 103))` to either CORE-07I function for
a first division toward 101 and a downstream division toward 102 and
103. Each pair is a binary junction. Lists work for JSON input. Each
outlet must appear exactly once. The default remains (101, 102).

```python
from eonmesh.bifurcation import refine_junction
from eonmesh.transition_msh import write_transition_msh

mesh, report = refine_junction(points, tets, regions, exterior,
    radius=.003, max_edges=4, outlet_tree=(101, (102, 103)))
write_transition_msh("tree-exchange", **mesh)
```

For an open surface, assign_tree_ports selects the nearest inlet and
numbers all outlets from 101 in increasing order along outlet_axis.
Tied projections require a different axis. For existing meshes use the
actual integer outlet tags (2 or at least 100). Supply the anatomical tree
explicitly. The algorithm does not infer branching from outlet order.

Each junction minimizes the sum of graph distances from the inlet and
the nearest outlet of each daughter subtree. Coincident estimates and
parents that are no closer to the inlet than their children are rejected.
Overlapping graph balls assign cells to the nearest junction. Only
complete edge stars in a single assigned area may split. max_edges is
per junction. Failure to refine any requested junction rejects the call.
Inspect report["junctions"] for downstream tags, estimated positions,
marked counts and accepted split counts. Each split references a
zero-based junction_index. The original junction_m key remains for a
single junction. Depth is limited to 64 and the product of input cell
count and outlet count to four million.

The synthetic two-level test has a 96 cubic millimetre lumen with four
4 square millimetre caps. The surface test caps and tetrahedralizes its
open wall. A separate native test imports the refined structured Tet4
mesh and checks all tags, volumes and areas at 1, 2 and 4 partitions.

### CORE-07K — infer a binary outlet tree from registered paths

```python
import json
from pathlib import Path
from eonmesh.centerline_tree import refine_from_centerlines
from eonmesh.transition_msh import write_transition_msh

paths = json.loads(Path("paths.json").read_text(encoding="utf8"))
mesh, report = refine_from_centerlines(
    points, tets, regions, exterior, paths,
    radius=.003, match_tolerance=.0002, max_edges=4)
write_transition_msh("inferred-tree", **mesh)
print(report["outlet_tree"], report["path_matches"])
```

Use the same tagged SI Tet4 inputs as CORE-07J. Outlet 2 and IDs from
100 through 2147483647 are accepted. Supply either EONMesh Lines (from
`eonmesh.centerline.read` or `extract`) or a decoded EONMedImage paths
document with coordinate_system LPS, units mm and a paths list containing
points and positive radii_mm. Register the mesh to the same LPS frame
before import. Only the millimetre-to-metre conversion is automatic.
The radius samples are validated on medical input but do not set mesh size.

Each inlet and outlet endpoint must be within match_tolerance metres of
exactly one area-weighted cap centroid. Choose the tolerance from the
sampling resolution and port separation. Each cap must be connected.
Existing Lines outlet IDs must agree with the matched labels. Path order
is immaterial. Shared samples must have identical coordinates from the
inlet up to each split. No snapping or interpolation is performed.
Reconvergence, cycles, missing terminals and nonbinary splits fail.
The estimated graph junction must be within radius metres of the
corresponding path split. The report includes the two positions and
their offset. CORE-07M separately checks the full path against the
lumen before refinement. Independently resampled paths may require
an explicit tree through CORE-07J.

The native tree test uses synthetic LPS/mm paths in shuffled order and
compares the inferred refinement against explicit topology before MSH
export. Its artifact includes tree-inference.json. It does not exercise
patient image segmentation or a physical flow solve.

### CORE-07L — independently sampled paths and multifurcations

Exact shared samples and binary branches remain the defaults. For
independently sampled paths, specify a positive prefix_tolerance in
metres. Enable higher-order splits separately when the anatomy supports
them. The example values below describe the synthetic cross fixture.

```python
from eonmesh.centerline_tree import refine_from_centerlines

mesh, report = refine_from_centerlines(
    points, tets, regions, exterior, paths,
    match_tolerance=.0001, prefix_tolerance=.00005,
    allow_multifurcation=True, radius=.003, max_edges=4)
```

The endpoint tolerance still applies to every path at both caps.
The prefix test uses physical distance along each polyline from its own
inlet. Linear interpolation at the union of arc-length knots locates
the first separation beyond the tolerance. Subsequent equal-distance
re-entry and identical downstream samples are rejected. This cannot
exclude arbitrary crossings at unequal distances between samples.

Within each group, separations up to twice the tolerance in arc length
after the earliest separation are treated as one event. Later separations
identify daughter groups. Inconsistent groupings fail. The estimated
split is the mean position at earliest separation. Too large a tolerance
can merge nearby junctions, especially when multifurcations are enabled.
Inspect the inferred outlet_tree and junction offsets. Sampling that
substantially changes arc length can require the explicit tree API.
The tolerant path handles at most 128 outlets and limits total input
samples times (outlets minus one) to four million.

Both refine_junction and bifurcation_mesh accept allow_multifurcation
with explicit nested groups. For example, (101,102,103) denotes a
single three-way split. Each daughter contributes one distance field
to the fluid junction estimate. A synthetic three-outlet cross with
uneven sampling is included in the native partition readback workflow.

### CORE-07M — continuous lumen coverage before refinement

For both prefix modes, refine_from_centerlines checks every segment
against the input fluid Tet4 mesh. A bounding box hierarchy selects
candidate cells. Clipping a segment against four oriented half-spaces
gives an interval per intersected cell. Their union must cover the
whole segment. Integer plane evaluations and rational interval endpoints
use the binary64 coordinates after conversion to metres. Even a small
gap or an isolated contact with the wall or solid interface fails.
Internal fluid faces and edges are traversable.

Only the initial point may touch the inlet and only the final point
may touch its matched outlet. An endpoint just inside the lumen may
still match a cap within match_tolerance. This tolerance never extends
the fluid domain. Boundary and coverage errors identify the outlet
and zero-based segment. The limits are 100,000 segments and 2,000,000
candidate segment-cell pairs across all paths, counting shared trunks
for each path.

The lumen_audit report records checked_segments, segments_by_outlet,
candidate_pairs and continuous_tet4_coverage. The synthetic tree and
trifurcation readback cases check eight and nine segments respectively.
This checks the input polyline only. It makes no guarantee about radius
clearance, curved interpolants, image registration or flow accuracy.

### CORE-07N — optional continuous radius clearance

Pass `radius_tolerance=0.` to `refine_from_centerlines` for a strict
check before refinement. A nonnegative tolerance in metres permits that
much radius excess. The default `None` preserves paths without radius
data and skips this additional check. The CORE-07M path check always
runs. The existing `radius` argument controls junction refinement only.

At every point along each input segment, the linearly interpolated
sample radius must be at most the Euclidean distance to the nearest
fluid wall plus the specified tolerance. EONMedImage radii_mm are
converted to metres. Tagged Lines require one positive finite radius
in metres per point. Fluid-solid interfaces count as wall. Inlet and
outlet cap interiors are open, but their wall rims still count.
Tangency is accepted. This upper bound cannot detect underestimated
radii or certify image registration.

The broad phase uses outward-rounded segment bounds expanded by the
larger endpoint radius, with a limit of two million segment-triangle
candidates. For each triangle, squared distance to a projected face,
edge or vertex minus squared effective radius is quadratic. The test
checks endpoints and interior minima with valid projection and positive
effective radius. At projection boundaries the smaller feature is also
tested. Signs use exact integer arithmetic on converted binary64 data.

On success, `report["lumen_audit"]["radius_clearance"]` records
checked_segments, candidate_pairs, wall_triangles and tolerance_m.
A violation identifies the outlet, zero-based segment and one offending
wall triangle. The native tree test uses zero tolerance. The synthetic
cross uses 11 micrometres for a known 10 micrometre sampling offset.

### CORE-07O — graded centerline sizing for junction refinement

Enable sizing with a dictionary on refine_from_centerlines. All sizes
and the junction search radius are in metres.

```python
mesh, report = refine_from_centerlines(
    points, tets, regions, exterior, paths,
    radius=.003, match_tolerance=.0001, radius_tolerance=0.,
    sizing=dict(min_size=.0002, max_size=.001, samples_per_diameter=4,
                growth=.3, max_turn=.3, junction_factor=.65),
    max_edges=4)
```

The first three sizing keys are required. The other values above are
defaults. Sizing requires sample radii in both input formats. The optional
radius clearance gate remains independent. Omitting sizing preserves the
original longest-edge proposals and junction order.

At each knot, divide the diameter by samples_per_diameter. At interior
knots, cap the result by max_turn (radians, up to pi) divided by the
turning angle per unit dual arc length. The dual length is the mean
length of the two incident segments. Clamp to the size bounds and
interpolate linearly along each segment. Sharp sampling noise can
increase the estimated curvature.

At a query point, minimize interpolated size plus growth times Euclidean
distance over all segment positions. Also take the minimum with a cone
at each inferred split, using junction_factor times the base field there
and the same growth rate. Growth and junction_factor lie in (0,1].
The final field respects the size bounds. Nearby disconnected branches
can influence sizes across walls. Actual splits remain restricted to
complete interior fluid edge stars in one graph-based junction neighborhood.
The field evaluation budget is 20 million query-segment pairs per call.

Rank oversized edges by decreasing length divided by midpoint target,
breaking ties by vertex IDs. Apply the existing disjoint-star, quality
and per-junction count limits. An already satisfied neighborhood may
remain unchanged. A neighborhood with no eligible star or with demand
but no accepted split fails. This is one bounded pass. It does not
guarantee that all output edges meet the target.

Inspect report["sizing"], eligible_edges and oversized_edges per
junction, and target_size_m and length_over_target on each split.
Counts describe the input before star conflicts and quality checks.

### CORE-07P — bounded passes and output convergence

Add an adaptation dictionary alongside sizing in refine_from_centerlines.

```python
mesh, report = refine_from_centerlines(
    points, tets, regions, exterior, paths,
    radius=.003, match_tolerance=.0001, max_edges=4,
    sizing=dict(min_size=.0002, max_size=.001, samples_per_diameter=4),
    adaptation=dict(max_passes=6, max_cells=12000, relative_tolerance=.05))
audit = report["adaptation"]
print(audit["stop_reason"], audit["final"]["max_length_over_target"])
```

max_passes is required (1 to 32). max_cells defaults to 50000 and
must be between the input cell count and 50000 inclusive. Each accepted
star adds one cell per incident tetrahedron. Stars are never partially
split to fit the budget. max_edges applies per junction per pass.
Children inherit their parent's initial junction assignment, so the
audited region stays fixed while eligible edges change. The sizing work
budget covers all passes including the output scan.

relative_tolerance defaults to zero and must lie in [0,1). An eligible
edge exceeds the threshold when its length divided by its midpoint
target is greater than 1 + relative_tolerance. Only complete interior
fluid stars within a single assigned neighborhood count. The final scan
includes newly formed edges, even after exhausting the pass count.
The criterion concerns local edge sizes only. It gives no guarantee
of global mesh accuracy or physical solution convergence.

The passes list records productive rounds with pre-split measurements.
The final object measures the returned mesh. Only zero remaining
oversized edges yields converged. Other stop reasons are cell_limit
(insufficient room for a reserved star), pass_limit (rounds exhausted)
and stalled (no accepted split in the current reservation and quality
checks). A stall does not rule out a different ordering. Inspect
converged before using a partial result. Invalid geometry or a missing
eligible neighborhood still raises an exception.

Each split has a zero-based pass_index and cell indices local to that
pass input. Point IDs persist across passes. Per-junction split counts
are cumulative. Omitting adaptation retains the original one-pass API
and failure behavior.

### CORE-07Q — whole-lumen passes and sampled radius dips

Set `scope="lumen"` in adaptation to include every fluid tetrahedron
in one refinement group. The default `"junctions"` retains the previous
local neighborhoods. Both use the registered outlet tree. The search
radius still bounds the junction registration error.

```python
mesh, report = refine_from_centerlines(
    points, tets, regions, exterior, paths,
    radius=.002, match_tolerance=.0001, radius_tolerance=0.,
    max_edges=16, min_quality=.2,
    sizing=dict(min_size=.0001, max_size=.002, samples_per_diameter=4,
                narrowing=dict(window=.004, min_drop=.3, factor=.5)),
    adaptation=dict(scope="lumen", max_passes=4, max_cells=12000))
```

In lumen mode max_edges applies globally per pass. Complete fluid stars
may cross junction neighborhoods. Exterior and interface edges are
protected. Each candidate must fit the remaining cell budget and pass
child quality and volume checks before it can exclude overlapping stars.
The floor applies to new children. An existing poor cell may remain.
Inspect report["lumen"] for global counts and initial and final minimum
fluid mean ratios. Junction entries describe locations only. Global splits
omit junction_index. The final convergence audit includes all eligible
interior fluid edges. Surface resolution and solid cells stay fixed.

The optional narrowing setting works in either scope. At each path knot,
find the maximum sampled radius on each side within window metres of arc
length, including the knot itself. Use the smaller maximum as reference.
If the relative radius drop reaches min_drop (between zero and one,
exclusive), multiply the local target by factor in (0,1] before clamping.
A factor of one records events without extra reduction. Consecutive
qualifying samples form one event. report["sizing"]["narrowings"] records
the outlet, zero-based first and last sample, peak drop sample and its
arc length, radius, reference and relative drop. Shared trunks appear
once per matching path.

This is a sampling-dependent indicator for mesh sizing. It cannot
identify a dip missing from the input samples or establish an anatomical
diagnosis. A monotone taper receives ordinary diameter sizing. The native
synthetic check uses a 2 mm wide duct reduced from 2 mm to 1.2 mm high
over one millimetre with a linear ramp on either side.

### CORE-07R — conforming wall and fluid-solid interface refinement

Use a separate bounded pass on a labelled linear Tet4 mesh. All lengths
are in metres. The default lumen and junction passes still protect walls.

```python
from eonmesh.wall_refinement import refine_wall

mesh, report = refine_wall(points, tets, regions, exterior,
                           target_size=.0012, max_edges=8, max_cells=50000,
                           min_quality=.5, min_height=.0009)
```

Supply exterior triangle tags as a mapping or a sequence of pairs.
CFD wall children inherit tag 3. With solid region 20, the interface
is derived from shared fluid and solid triangles. Supply only exterior
tags (fluid caps and solid ends and outer wall). The returned mesh
can be passed to write_transition_msh. The two domain views use tags
3 and 13 with opposite normals and a bijective shared node mapping.
All edges incident on other exterior patches stay fixed, including
port rims. A CFD input must use the standard fluid labels.

Oversized wall edges are tried longest first, breaking ties by node IDs.
A split adds one midpoint and one tetrahedron per incident cell. The
whole star must fit the cell budget and all children must satisfy the
mean-ratio floor. Stars sharing a cell wait for a later pass. The
min_height floor applies to both input and output perpendicular
distances from wall triangles to opposite tetrahedron vertices, on
both sides in FSI. Splitting a neighboring edge may halve this distance
even when the wall triangle itself remains intact.

Inspect before and after, splits, skipped and final_oversized. Only
eligible wall edges count toward convergence. Repeat on the returned
points, tets, regions and boundary if needed. The pass preserves planar
facets and regional volumes. It does not project to a curved surface,
create prismatic layers or estimate flow-dependent wall resolution.

### CORE-07S — projected wall nodes and Wedge6 layer selection

For a known cylinder, project only newly inserted wall points. The
default pass still bisects edges without projection. Coordinates,
radius and displacement limits use metres.

```python
from eonmesh.wall_refinement import cylinder_projector, refine_wall

project = cylinder_projector([0,0,0], [0,0,1], .002)
mesh, report = refine_wall(points, tets, regions, exterior,
                           target_size=.0013, max_edges=8, min_height=.0004,
                           project=project, max_displacement=.00012)
```

A custom projector accepts one midpoint and returns one finite 3-vector.
Provide a registered reference surface. Displacements must be within
max_displacement and strictly below half the edge length. In addition
to child quality, the pass checks wall triangle orientation and actual
normal heights on both sides, including adjacent unsplit triangles.
These local checks do not exclude distant surface intersections.

Projected triangles remain piecewise planar. Area and regional volumes
can change. Each incident fluid wall triangle contributes the dot product
of its outward area vector and midpoint displacement divided by three
to swept_volume_m3. The measured fluid gain must equal this signed sum.
FSI solid volume must change by the opposite amount. area_change_m2
records the surface change. Convergence refers to edge lengths only.

For registered, parallel rings, select a single core radius fraction
from up to 16 distinct candidates without moving the lumen or outer wall.

```python
from eonmesh.vessel_transition import optimize_vessel_transition

mixed, trial = optimize_vessel_transition(
    sections, core_fractions=[.55,.65,.7,.8], wall_fraction=.2,
    min_tet_ratio=.01, min_pyramid_jacobian=.01)
```

Each valid mixed mesh must meet the Tet4 mean ratio and Pyramid5 reduced
scaled Jacobian floors. Maximize the worst fluid prism's minimum mapping
Jacobian divided by its cubed vertex diameter. Ties retain the first
candidate. The trials list records scores or rejection reasons. This
dimensionless shape criterion does not measure flow error or wall y+.
The mixed sweep and projected Tet4 pass are separate operations.

### CORE-07T — registered STL projection and graded radial layers

Use a registered, wall-only triangular surface in the same frame as the
Tet4 mesh. STL units are mandatory. In-memory triangles use metres.

```python
from eonmesh.surface_projection import TriangleProjector
from eonmesh.wall_refinement import refine_wall

reference = TriangleProjector.from_stl("lumen-wall.stl", units="mm")
mesh, report = refine_wall(
    points, tets, regions, exterior, target_size=.0013,
    project=reference, max_displacement=.00012, max_surface_error=.00007)
```

A bounding box hierarchy prunes triangles by squared distance. Each
query considers face interiors, edges and vertices. Equal computed
distances favor the first reference triangle. The in-memory constructor
accepts points and zero-based triangles, up to one million faces.
Check registration and remove caps and unrelated surfaces beforehand.
Proximity alone cannot disambiguate adjacent branches.

max_displacement bounds movement of each inserted vertex. The optional
positive max_surface_error in metres rejects the output if the largest
sampled distance exceeds the limit. report["surface_error"] includes the
sample count and separate maxima at wall vertices, unique edge midpoints
and triangle centroids. This one-sided check includes protected rims.
It gives no continuous or symmetric Hausdorff bound. It requires a
nearest-point projector for distances to have their intended meaning.

For parallel, registered rings, both vessel_transition and
optimize_vessel_transition accept multiple radial Wedge6 layers.

```python
mesh, info = optimize_vessel_transition(
    sections, core_fractions=[.55,.65,.7,.8], wall_fraction=.2,
    fluid_layers=3, solid_layers=2, fluid_growth=1.4, solid_growth=1.2)
```

Each progression starts at the lumen. Growth above one makes the first
layer the thinnest. Fluid layers extend inward to the selected core.
Solid layers extend outward to the prescribed outer wall. Defaults are
one layer and unit growth on each active side. Solid spacing requires
positive wall_fraction. fluid_spacing and solid_spacing report layer
widths as fractions of the local lumen radius in wall-first order.
These are radial distances, which can differ from normal distances.
The existing cell budget, Jacobian and topology checks still apply.
