# MOPT-18 · Gmsh curved Hex exchange (candidate)

Install eonmesh[cad] and the matching EONSim-new eonsim-meshopt-hex from
PR #152. Complete conforming Q2/Q3 Hex27/Hex64 and Quad9/Quad16 supported.

    EONSIM_MESHOPT_HEX=/path/to/eonsim-meshopt-hex \
      eonmesh optimize-curved original.msh --degree 3 --matrix-free -o optimized

Gmsh reads MSH2/4, supplies reference-node ordering and writes MSH4.1.
The adapter extracts validated Hex8 corner topology, maps the native Qp
entities to original node IDs, transfers curved coordinates without
projection and calls the native optimizer. It checks ordered high-order
face modes, locked exterior/material nodes and reimported identity,
connectivity and physical groups. The solver retains responsibility for
closed-cell Jacobian certification. Output: optimized.msh, topology.msh,
geometry.eonhex and report.json with backend and source hashes.

Only uniformly ordered complete Hex geometry, tagged exterior and valid
connected corner maps are supported. Internal tagged faces, mixed cells,
serendipity, CAD sliding and moving parametrized nodes are excluded.
Geometry-only serial transport; do not use to transfer solution fields,
periodic constraints or restart histories. Actual pinned cross-repo
qualification remains pending.
