# MOPT-24: recovered scalar Hessian to PDE cell metric (candidate)

Use the existing Hessian recovery, then export a source-bound deck:

    eonmesh recover-metric source field.vtu --settings metric.json -o recovered
    python -m eonmesh.pde_metric source recovered -o pde-input
    mpiexec -n 2 eonsim-meshopt --input pde-input/mesh.msh \
      --method mmpde --metric-file pde-input/metric.eonmetric \
      --output moved.msh --report moved.json --partition-dir parts

The exporter checks the original manifest, recovered VTU hash, exact
geometry and topology, source MSH IDs and SPD tensors. Each cell metric is
the arithmetic average of its four vertex metrics. The original domain MSH
is copied unchanged. The EONSim solver independently checks identities,
coordinates and tags before distributing owned-cell tensors.

Fixed-topology r-adaptation only; no field or restart transfer, no certified
PDE error, and no dissection anatomy constraints. For FSI, use one explicit
domain at a time. This interface does not publish a coupled replacement
bundle. Real pinned-backend qualification is pending.
