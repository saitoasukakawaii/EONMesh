"""Synthetic opposite histories on two independent channels under affine compression."""

import sys
from pathlib import Path

import numpy as np

from eonmesh import image_samples, image_tet
from eonmesh.derived import staging
from eonmesh.partition import _load
from eonmesh.schema import FLUID, load_json


def image(shape):
    z, y, x = shape
    labels = np.full((z, y, x), 4, dtype=np.uint8)
    mid = y // 2
    labels[1:-1, 1:mid] = 1
    labels[1:-1, mid] = 3
    labels[1:-1, mid + 1 : -1] = 2
    return dict(image_samples.dual_lumen(), labels_zyx=labels)


def make(directory):
    with staging(directory) as root:
        np.savez_compressed(root / "labels.npz", **image((4, 7, 3)))
        cfg = load_json(Path(__file__).with_name("image-dual.json"))
        cfg["iterations"] = 0
        image_tet.export(root / "labels.npz", cfg, root / "initial")
        points, cells, regions, a, _, _ = _load(root / "initial/mesh")
        fluid = regions == FLUID
        ids = np.unique(a.faces)
        free = np.setdiff1d(np.unique(cells[fluid]), ids)
        center = points[:, 1].min() + np.ptp(points[:, 1]) / 2
        # Total P1 integral vanishes. An audit by material alone cannot
        # detect equal and opposite changes in the two channels.
        nodal = np.zeros(len(points))
        nodal[free] = np.where(points[free, 1] < center, 1.0, -1.0)
        density = np.where(fluid, np.where(points[cells, 1].mean(axis=1) < center, 1.0, 3.0), 0.0)
        step = np.zeros((1, len(ids), 3))
        step[0, :, 0] = -0.30 * points[ids, 0] - 0.01 * (points[ids, 1] - center)
        np.savez_compressed(
            root / "motion.npz",
            node_ids=ids,
            displacement_m=step,
            nodal=nodal,
            cell_density=density,
        )


if __name__ == "__main__":
    make(Path(sys.argv[1]))
