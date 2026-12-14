# MOPT-29 and MOPT-33–35: mixed quality, transfer and qualification

## MOPT-29 mixed-element relocation

`eonmesh.mixed_relocate.relocate(points, tets, wedges, tet_regions, wedge_regions)`
is an opt-in array API for conforming Tet4/Wedge6 geometry. It identifies
exterior triangular/quadrilateral faces and shared material entities from
connectivity, locks all their nodes, and tries bounded interior relocations.
Every trial checks the actual Wedge6 minimum determinant over the entire
reference prism (not just sampled corners), dimensionless wedge quality,
Tet4 mean ratio, regional volume and every original layer edge length.
It returns candidate coordinates and a receipt, never edits a verified
mesh bundle. The new optimize-mixed workflow consumes an original verified
hybrid bundle and publishes a separate candidate with a consistent Tet4
companion; see [mixed workflow](mixed-workflow.md). Mixed PDE assembly
and general hybrid topology remain separate tasks.

## MOPT-33 conservative nested transfer

Use `conservative_transfer.nested_geometry` to verify child parent IDs,
material, barycentric containment and per-parent volume coverage on a
conforming nested Tet4 refinement. `prolong` copies P0 cell averages;
`restrict` computes the volume-weighted parent averages. Both verify
per-parent component integrals. They do not transfer P1 momentum or
pressure fields, intersect arbitrary nonmatching grids, certify global
intersection freedom or create native FSI restart checkpoints.

## MOPT-34 weighted repartition candidates

`weighted_partition.propose` builds a deterministic RCB assignment
from positive measured/estimated cell costs, aligns rank labels by
weighted overlap, and reports load imbalance, face cuts and migrated
cell/work fractions. The candidate is eligible only under explicit
gain, migration and cut budgets. This is a proposal, not a live MPI
migration or a validated replacement for native METIS partitions.

## MOPT-35 independent retained benchmark evidence

On a suitable controlled allocation, use the existing driver with
raw-coordinate retention. Do not rerun already accepted cases solely
to repeat a timing test.

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      python -m eonmesh.pde_benchmark SOURCE --settings settings.json \
      --ranks 1 2 4 8 --repeats 3 --retain-coordinates -o EVIDENCE

    python -m eonmesh.mopt_qualification SOURCE EVIDENCE

Raw coordinate NPY files are kept with hashes in the atomic output.
The offline audit verifies the source manifest, raw coordinates,
independent geometry and per-domain backend receipts, sample matrix,
work counters, and reconstructed timing summary. It never reruns the
optimizer. It requires at least 1,000,000 cells, the specified rank
coverage, three repeats, comparable work and controlled reported
resources for its mesh-scaling eligibility decision. It does not
independently measure recorded wall time or claim production FSI
validation. Real blood-vessel trajectories, native restart/rollback
and physical field conservation still require separately recorded
solver evidence.

The opt-in `elliptic-tensor` recipe method requires an EONSim backend
containing MOPT-28; it is not available in older protocol-1 builds.
Use the existing metric deck producer for source-bound cell metrics.

Tests are small independent mixed-element, nested transfer, partition
and synthetic raw-evidence contracts; their success cannot substitute
for actual production benchmark runs.
