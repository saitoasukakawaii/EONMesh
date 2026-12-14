# MOPT-29: native mixed PDE workflow

The default optimize-mixed command remains the local quality relocation
algorithm. The explicit native switch uses the installed
eonsim-meshopt-mixed executable (EONSim-new #166 or later).

    EONSIM_MESHOPT_MIXED=/path/to/eonsim-meshopt-mixed \
      eonmesh optimize-mixed ORIGINAL --native --settings native.json -o CANDIDATE
    eonmesh check CANDIDATE
    eonmesh check CANDIDATE/tet4

Example native.json:

    {
      "ranks": 2,
      "timeout": 240,
      "weight_power": 0.5,
      "relative_volume": 0.05,
      "layer_change": 0.2,
      "metric": [1,0,0,0,1,0,0,0,1],
      "require_motion": true
    }

The metric is one explicit constant symmetric positive definite tensor
in row-major order, expanded into a source-bound EONMETRIC 2 deck.
The native solver can load spatially variable per-cell decks directly;
this first EONMesh adapter exposes constant tensors and volume-based
weights only. MPI is local to a compatible trusted POSIX installation;
only EONSIM_MPIEXEC and EONSIM_MESHOPT_MIXED may select executables.
Recipes cannot supply a command or PETSc option string.

The adapter assigns deterministic node/cell IDs to the checked original
structured hybrid bundle, exports actual Tet4 and Wedge6 elements,
retains exterior Tri3/Quad4 tags, and omits tagged internal material
triangles from the native input. The native solver infers locked
material junctions from volume labels. The original shared interface
records are reconstructed in the EONMesh output.

The native proposal is independently checked against both original
cell families for stable identity, fixed nodes, positive Jacobian,
per-cell relative volume/Jacobian and lift lengths, per-family minimum
and mean quality, and material volumes. Native energy/work counters
are recorded but are not independently reconstructed. The proposal or
a bounded damping fraction must then pass the stricter existing mixed
and complete Tet4-companion lower-tail quality and volume guards.
An unresolved or rejected motion cannot satisfy require_motion.
A stationary result is legitimate for constant conductivity on the
coordinate field. It is not evidence of resolved optimization.

Format-3 hybrid bundles retain all format-2 source snapshots and
companion files plus native_input.msh, native_metric.eonmetric,
native_output.msh, native_report.json and native_settings.json,
including the backend binary hash. The manifest binds these files.
The check command reconstructs the native source deck, reads the
actual native output, recomputes geometry, and reconstructs the final
damping choice and companion identity without re-running PETSc.
Old format-1 originals and format-2 locally relocated bundles remain
compatible. Publish only a fresh output directory.

The pinned cross-repository CI tests native serial/MPI stationary
coordinate consistency on the FSI hybrid bundle, separate native
nontrivial manufactured CLI movement, and source/receipt tampering.
It does not run a physical FSI simulation, qualify arbitrary imported
mixed topology, solve curved CAD constraints or certify million-cell
performance.
