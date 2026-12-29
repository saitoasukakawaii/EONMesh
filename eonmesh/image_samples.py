"""Small synthetic multi-label images used by the CLI and the workbench."""

import numpy as np


def tube():
    z, y, _ = np.indices((15, 15, 10))
    radius = np.hypot(z - 7, y - 7)
    labels = np.where(radius < 3.8, 7, np.where(radius < 5.8, 8, 0)).astype(np.uint8)
    return dict(
        labels_zyx=labels,
        spacing_mm=np.array([0.4, 0.25, 0.25]),
        origin_mm=np.array([10.0, -4.0, 2.0]),
        direction=np.array([[0.8, -0.6, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, 1.0]]),
    )


def dissection():
    lab = np.full((7, 11, 12), 4, dtype=np.uint8)
    lab[1:-1, 1:5, :] = 1
    lab[1:-1, 6:10, :] = 2
    lab[1:-1, 5, :] = 3
    lab[2:5, 5, 2:4] = lab[2:5, 5, 8:10] = 5
    return dict(
        labels_zyx=lab, spacing_mm=[0.5, 0.45, 0.45], origin_mm=[0.0, 0.0, 0.0], direction=np.eye(3)
    )


def dual_lumen():
    """Two disjoint perfused regions separated by a continuous septum."""
    lab = np.full((6, 11, 8), 4, dtype=np.uint8)
    lab[1:5, 1:5, :] = 1
    lab[1:5, 6:10, :] = 2
    lab[1:5, 5, :] = 3
    return dict(
        labels_zyx=lab, spacing_mm=[0.6, 0.5, 0.5], origin_mm=[0.0, 0.0, 0.0], direction=np.eye(3)
    )
