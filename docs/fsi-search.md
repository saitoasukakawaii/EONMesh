# MESH-41: source-linked candidate planning and archived FSI selection

plan-fsi-candidates takes source mesh plus two endpoint VTUs, an
indicator configuration, an acceptance policy and a list of named
strategies (refinement settings, marking scope and Dörfler theta).
It balances priority within the material regions, prepares each
geometry through independent transform verification, rejects no-op
and over-budget candidates, and deduplicates exact ordered point/cell
geometry. It does not invoke a solver.

rank-fsi-candidates takes a trusted evidence root and a spec identifying
the baseline, source-linked derived meshes, candidate run directories,
the original recorded absolute root, solver digest file, indicator and
policy. Initial scope: single-rank cold-start EONSim elastic neo_hookean
runs, every accepted step recorded, flow-driven mass residual available.
It verifies recorded case paths and matching config (excluding only
the two mesh file paths and output), complete identical accepted time
schedules from CSV and log, final VTU identity against the last PVD
snapshot, geometry/field correspondence and mass residual. It recomputes
the indicators and evaluates strict gates. Among accepted candidates,
Pareto minimization uses total indicator, interface indicator and cell
count; lexicographic total/interface/count selects the candidate.
If no valid candidate passes, select the original baseline. No solver
is run by ranking. A trusted archived run, including its solver digest,
is required; file hashes are not cryptographic attestations of execution.

The qualification workflow reuses actual PR #10 artifact 16676760277
with its exact archive SHA-256. It checks both formerly completed
candidates and tests new geometric plans plus duplicate suppression.
The artifact expires; use workflow dispatch with a compatible archive
ID and SHA for future replay. A missing artifact is an explicit failure,
not a numerical pass. Full new-mesh transient continuation/candidate
control is a separate contract under MESH-35/36/42.
