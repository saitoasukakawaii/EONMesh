# MOPT-18 · Gmsh curved Hex exchange (candidate)

Install eonmesh[cad] and the matching EONSim-new eonsim-meshopt-hex from
the integrated MOPT candidate (PR #162). Complete conforming Q2/Q3 Hex27/Hex64 and Quad9/Quad16 supported.

    EONSIM_MESHOPT_HEX=/path/to/eonsim-meshopt-hex \
      eonmesh optimize-curved original.msh --degree 3 --matrix-free --ranks 2 -o optimized

Gmsh reads MSH2/4, supplies reference-node ordering and writes MSH4.1.
The adapter extracts validated Hex8 corner topology, maps the native Qp
entities to original node IDs, transfers curved coordinates without
projection and calls the native optimizer. It checks ordered high-order
face modes, locked exterior/material nodes and reimported identity,
connectivity and physical groups. The solver retains responsibility for
closed-cell Jacobian certification. Output: optimized.msh, topology.msh,
geometry.eonhex, input.eonhex and report.json with source, backend and exchange file hashes.

Only uniformly ordered complete Hex geometry, tagged exterior and valid
connected corner maps are supported. Internal tagged faces, mixed cells,
serendipity, CAD sliding and moving parametrized nodes are excluded.
Geometry-only transport. Initialization and final Gmsh publication remain
serial; the PETSc optimization can use local MPI ranks (1–64) with a trusted
EONSIM_MPIEXEC launcher. Rank count cannot exceed the Hex cell count.
The actual returned rank count must match the request. No solution-field,
periodic constraint or restart-history transfer is implied. Cross-repository
CI is pinned to the integrated EONSim candidate and must pass before merge.
