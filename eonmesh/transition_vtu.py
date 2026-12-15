"""Audited mixed volume export for visualization."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .mixed_transition import audit_transition


def write_transition_vtu(path, points, *, tets, wedges, pyramids, regions):
    """Write a new VTU with cell regions in Tet4, Wedge6, Pyramid5 order."""
    import meshio

    target = Path(path)
    if target.suffix != ".vtu":
        raise ValueError("expected a .vtu path")
    audit = audit_transition(points, tets=tets, wedges=wedges, pyramids=pyramids)
    p = np.asarray(points, dtype=float)
    blocks = [(kind, np.asarray(cells, dtype=np.int64))
              for kind, cells in (("tetra", tets), ("wedge", wedges), ("pyramid", pyramids))
              if cells is not None and len(cells)]
    tags = np.asarray(regions)
    if (tags.shape != audit["volumes"].shape or tags.dtype.kind not in "iu"
            or int(tags.max()) > np.iinfo(np.int64).max):
        raise ValueError("expected one signed 64-bit region ID per cell")
    offsets = np.cumsum([len(cells) for _, cells in blocks])[:-1]
    data = {"region": np.split(tags.astype(np.int64), offsets),
            "volume": np.split(audit["volumes"], offsets)}
    with TemporaryDirectory(dir=target.parent) as directory:
        stage = Path(directory) / "volume.vtu"
        meshio.write(stage, meshio.Mesh(p, blocks, cell_data=data))
        check = meshio.read(stage)
        if (not np.array_equal(check.points, p) or len(check.cells) != len(blocks)
                or any(block.type != kind or not np.array_equal(block.data, cells)
                       for block, (kind, cells) in zip(check.cells, blocks))
                or any(key not in check.cell_data or len(check.cell_data[key]) != len(values)
                       or any(not np.array_equal(a, b)
                              for a, b in zip(check.cell_data[key], values))
                       for key, values in data.items())):
            raise ValueError("mixed VTU readback mismatch")
        # Publish only the verified file and never replace an existing result.
        target.hardlink_to(stage)
    return audit
