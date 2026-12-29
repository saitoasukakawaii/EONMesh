"""Manufactured SI fields for the image-dual example, with no solver dependency."""

import sys
from pathlib import Path

import numpy as np

from eonmesh.domains import split
from eonmesh.partition import _load
from eonmesh.schema import WALL
from eonmesh.topology import source_components


def history(source):
    domain = split(*_load(source)[:5])[0]
    if source_components(source) != 2:
        raise ValueError("use the image-dual example bundle")
    x, y, z = domain.points.T
    upper = y > 0.0025
    center = np.where(upper, 0.00375, 0.00125)
    # No penetration at the moving wall. Deliberately allow a local divergence
    # error in the interior so the subdivision example has a nonempty marker.
    profile = np.maximum(1 - ((y - center) / 0.001) ** 2, 0)
    profile *= np.maximum(1 - ((z - 0.00125) / 0.001) ** 2, 0)
    profile[np.unique(domain.faces[domain.tags == WALL])] = 0
    profile *= np.where(upper, 0.24, 0.12)
    times = np.array([0.0, 0.003, 0.009, 0.016, 0.024])
    factors = np.array([0.8, 1.25, 0.4, -0.25, 0.8])
    speed = np.array([0.0, 0.0, 0.002])
    v = np.broadcast_to(speed, (len(times), len(x), 3)).copy()
    v[:, :, 0] = factors[:, None] * profile
    d = np.broadcast_to(times[:, None, None] * speed, v.shape)
    drop = np.where(upper, 12.0, 8.0)
    pressure = 100.0 - factors[:, None] * drop * (x - x.min()) / np.ptp(x)
    return dict(
        time_s=times,
        global_ids=domain.global_ids,
        displacement_m=d,
        velocity_m_s=v,
        pressure_pa=pressure,
    )


if __name__ == "__main__":
    fields = history(Path(sys.argv[1]))
    path = Path(sys.argv[2])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as file:
        np.savez_compressed(file, **fields)
