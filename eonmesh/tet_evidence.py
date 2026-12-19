"""Shared, count-preserving Tet4 stage evidence. No mesher or backend imports."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import meshio
import numpy as np

from .bundle_io import _read
from .quality import analyze


def _oriented(a):
    # analyze sorts by face identity. Normalize the starting vertex only.
    return np.take_along_axis(a.faces, (a.faces.argmin(axis=1)[:, None] + np.arange(3)) % 3, axis=1)


def _digest(tags, patches):
    labels = [tags] if patches is None else [tags, *patches[:2]]
    return hashlib.sha256(np.column_stack(labels).astype("<i8").tobytes()).hexdigest()


def check_quality(mesh, name, values, stage):
    actual = mesh.cell_data.get(name, [None])[0]
    if (
        actual is None
        or values.shape != actual.shape
        or not np.allclose(actual, values, atol=0, rtol=1e-12)
    ):
        raise ValueError(f"inconsistent {stage} quality field {name}")


@dataclass(frozen=True)
class Evidence:
    directory: Path
    cfg: dict
    scale: float
    tags: np.ndarray
    layer: np.ndarray | None
    patches: tuple | None

    def save(self, name, x, t, regions, analysis, metric):
        data = {"RegionID": [regions], "MeanRatio": [analysis.mean_ratio]}
        if metric is not None:
            data["MetricMeanRatio"] = [metric]
        if self.layer is not None:
            data["LayerID"] = [self.layer]
        if self.patches is not None:
            data["LayerPatchID"] = [self.patches[2]]
        meshio.write_points_cells(self.directory / name, x, [("tetra", t)], cell_data=data)

    def load(self, name, output, stage):
        mesh = _read(self.directory / name)
        if [block.type for block in mesh.cells] != ["tetra"]:
            raise ValueError(f"invalid {stage} snapshot")
        t = mesh.cells[0].data
        if mesh.points.shape != output.points.shape or t.shape != output.cells[0].data.shape:
            raise ValueError(f"{stage} changed node or cell counts")
        for key in ("RegionID", "LayerID", "LayerPatchID"):
            if (key in mesh.cell_data) != (key in output.cell_data) or (
                key in mesh.cell_data
                and not np.array_equal(mesh.cell_data[key][0], output.cell_data[key][0])
            ):
                raise ValueError(f"{stage} changed {key}")
        analysis = analyze(mesh.points, t, output.cell_data["RegionID"][0])
        check_quality(mesh, "MeanRatio", analysis.mean_ratio, stage)
        return mesh, analysis
