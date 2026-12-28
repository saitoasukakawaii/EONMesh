"""Synthetic five-material section with two distinct openings. Dimensions are illustrative."""

import sys
from pathlib import Path

import numpy as np

from eonmesh.image_samples import dissection

if __name__ == "__main__":
    path = Path(sys.argv[1])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as file:
        np.savez_compressed(file, **dissection())
