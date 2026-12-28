"""Write a small, synthetic two-material image with an oblique physical frame."""

import sys
from pathlib import Path

import numpy as np

from eonmesh.image_samples import tube

if __name__ == "__main__":
    dest = Path(sys.argv[1])
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as file:
        np.savez_compressed(file, **tube())
