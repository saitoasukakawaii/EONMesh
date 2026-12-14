# MOPT-29 spatial mixed-cell conductivity

A source-bound nodal SPD metric may be recovered separately on the
existing original hybrid bundle's Tet4 companion. For CFD supply
one fluid recovery; for FSI supply both fluid and solid recoveries.
The recovery input must identify the exact companion manifest,
domain coordinates and tetrahedral connectivity.

For a scalar fluid field snapshot in the original reference geometry:

    eonmesh recover-metric ORIGINAL/tet4 fluid.vtu --domain fluid \
      --field-name u --settings hessian.json -o fluid-metric

For FSI also recover on the solid domain (select the appropriate scalar
field/component and units before recovery).

    python -m eonmesh.mixed_metric ORIGINAL --fluid fluid-metric \
      --solid solid-metric -o MIXED_METRIC

Omit --solid for a CFD hybrid. The output archive contains material-local
global node IDs, coordinates and nodal SPD matrices. Its receipt binds the
original hybrid and companion manifests and records the supplied recovery
and scalar field identities. This validates supplied recovered tensors;
it does not independently recompute Hessians from the original scalar field.

    eonmesh optimize-mixed ORIGINAL --native --metric-bundle MIXED_METRIC \
      --settings native.json -o CANDIDATE
    eonmesh check CANDIDATE
    eonmesh check CANDIDATE/tet4

Remove the explicit "metric" entry from native.json when using a metric
bundle. All other native controls (ranks, timeout, weight_power,
relative_volume, layer_change, require_motion) remain available.
For an unweighted recovered conductivity choose weight_power=0.

Every real native cell receives the arithmetic mean of the SPD matrices
on its own four or six vertices and material side. In particular, a
Wedge6 is not assigned the tensor of a single artificial companion
Tet4. Shared interface vertices use the appropriate material's
independent field. The positive vertex average is SPD and is mapped
to deterministic native cell IDs in EONMETRIC 2. No extrapolation across
missing domains or changed geometry is allowed.

Format-4 output adds mixed_metric.json and mixed_metric.npz to the
existing native format-3 evidence. The independent checker reconstructs
the exact native tensor deck from retained source data and tensors and
runs the same mixed/companion guards. A stationary or stalled result is
not a resolved adaptation; require_motion rejects it. Older format
bundles remain readable.

This is frozen conductivity for coordinate diffusion, not a guaranteed
Hessian target-metric equidistribution or an error-certified adaptive
method. The tests exercise distinct material and spatial tensors,
exact cell-ID association, malformed/stale input and rehashed deck
rejection, and real native serial/MPI comparison. Actual large-mesh
scaling, coupled FSI or spatially varying prism quadrature are not
qualified by this workflow.
