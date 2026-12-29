"""Synthetic wall displacement/traction history on an existing Tet4 interface."""

import sys
from pathlib import Path

import numpy as np

from eonmesh.partition import _load
from eonmesh.schema import WALL


def make(source, path):
    p, _, _, a, tags, _ = _load(source)
    wall = a.faces[tags == WALL]
    if not len(wall):
        raise ValueError("expected a tagged fluid wall")
    x = p[np.unique(wall)]
    u = np.stack((np.sin(1000 * x) * 1e-5, np.cos(2000 * x) * 1e-5, np.zeros_like(x)))
    i, j, k = p[wall.T]
    normal = np.cross(j - i, k - i)
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    traction = np.stack(
        (
            -12500 * normal,
            7070 * normal + 120 * np.cos(1000 * p[wall].mean(axis=1)),
            np.zeros_like(normal),
        )
    )
    with Path(path).open("xb") as stream:
        np.savez_compressed(stream, wall_displacement_m=u, wall_traction_Pa=traction)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python examples/crease_loads.py SOURCE OUTPUT.npz")
    make(*sys.argv[1:])
