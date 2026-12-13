"""Radius-weighted paths through a voxelized lumen and an isotropic size field."""

from dataclasses import dataclass
from math import prod

import meshio
import numpy as np

from .config import WALL, is_outlet, keys, number


@dataclass
class Lines:
    points: np.ndarray
    edges: np.ndarray
    outlet: np.ndarray
    radius: np.ndarray
    target: np.ndarray

    def sample(self, points):
        from scipy.spatial import cKDTree

        return self.target[cKDTree(self.points).query(points)[1]]

    def validate(self, tags, config, scale):
        ends = {int(t) for t in np.unique(tags) if is_outlet(t)}
        if ends != set(self.outlet) or len(self.edges) + len(ends) != len(self.points):
            raise ValueError("centerline branches do not cover all outlets")
        if len(np.unique(self.edges)) != len(self.points):
            raise ValueError("unused centerline points")
        for tag in ends:
            edges = self.edges[self.outlet == tag]
            if (
                not np.array_equal(edges[:-1, 1], edges[1:, 0])
                or len(np.unique(edges)) != len(edges) + 1
                or not np.array_equal(self.points[edges[0, 0]], self.points[0])
            ):
                raise ValueError("discontinuous centerline or inconsistent inlet")
        step = scale * config["spacing"]
        lengths = np.linalg.norm(
            self.points[self.edges[:, 0]] - self.points[self.edges[:, 1]], axis=1
        )
        target = np.clip(
            2 * self.radius / config["samples_per_diameter"],
            config["min_size"] * scale,
            config["max_size"] * scale,
        )
        if not np.allclose(lengths, step, rtol=1e-8, atol=0) or not np.allclose(
            self.target, target, rtol=1e-12, atol=0
        ):
            raise ValueError("centerline grid or size field differs from recipe")

    def write(self, path):
        meshio.write_points_cells(
            path,
            self.points,
            [("line", self.edges)],
            point_data={"Radius_m": self.radius, "TargetSize_m": self.target},
            cell_data={"OutletID": [self.outlet]},
        )

    @property
    def stats(self):
        length = np.linalg.norm(
            self.points[self.edges[:, 0]] - self.points[self.edges[:, 1]], axis=1
        )
        return {
            "path_lengths_m": {
                str(k): float(length[self.outlet == k].sum()) for k in np.unique(self.outlet)
            },
            "radius_m": [float(self.radius.min()), float(self.radius.max())],
            "target_m": [float(self.target.min()), float(self.target.max())],
        }


def read(path):
    line = meshio.read(path)
    result = Lines(
        line.points,
        line.get_cells_type("line"),
        line.get_cell_data("OutletID", "line"),
        line.point_data["Radius_m"],
        line.point_data["TargetSize_m"],
    )
    n = len(result.points)
    if (
        not n
        or not len(result.edges)
        or not np.isfinite(result.points).all()
        or (
            result.edges.min() < 0
            or result.edges.max() >= n
            or any(not is_outlet(t) for t in result.outlet)
            or any(
                v.shape != (n,) or not np.isfinite(v).all() or v.min() <= 0
                for v in [result.radius, result.target]
            )
        )
    ):
        raise ValueError("invalid centerline data")
    return result


def _poly(points, triangles):
    from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
    from vtkmodules.vtkCommonCore import vtkIdTypeArray, vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData

    dtype = np.int64 if vtkIdTypeArray().GetDataTypeSize() == 8 else np.int32
    verts = vtkPoints()
    verts.SetData(numpy_to_vtk(np.ascontiguousarray(points), deep=True))
    polys = vtkCellArray()
    polys.SetData(
        numpy_to_vtkIdTypeArray(np.arange(0, 3 * len(triangles) + 1, 3, dtype=dtype), deep=True),
        numpy_to_vtkIdTypeArray(triangles.ravel().astype(dtype), deep=True),
    )
    poly = vtkPolyData()
    poly.SetPoints(verts)
    poly.SetPolys(polys)
    return poly


def _mask(points, faces, step):
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from vtkmodules.vtkImagingStencil import vtkImageStencilToImage, vtkPolyDataToImageStencil

    extent = np.ptp(points, axis=0)
    sizes = [int(np.ceil(x / step)) + 4 for x in extent]
    if prod(sizes) > 8_000_000:
        raise ValueError("centerline grid exceeds 8 million voxels, increase spacing")
    origin = points.min(axis=0) + 0.5 * (extent - step * (np.array(sizes) - 1))
    stencil = vtkPolyDataToImageStencil()
    stencil.SetInputData(_poly(points, faces))
    stencil.SetOutputOrigin(*origin)
    stencil.SetOutputSpacing(step, step, step)
    stencil.SetOutputWholeExtent(0, sizes[0] - 1, 0, sizes[1] - 1, 0, sizes[2] - 1)
    image = vtkImageStencilToImage()
    image.SetInputConnection(stencil.GetOutputPort())
    image.SetInsideValue(1)
    image.SetOutsideValue(0)
    image.SetOutputScalarTypeToUnsignedChar()
    image.Update()
    mask = vtk_to_numpy(image.GetOutput().GetPointData().GetScalars()).reshape(sizes, order="F")
    return mask.astype(bool), origin


def _radius(points, wall, positions):
    from vtkmodules.vtkCommonCore import reference
    from vtkmodules.vtkCommonDataModel import vtkStaticCellLocator

    locator = vtkStaticCellLocator()
    locator.SetDataSet(_poly(points, wall))
    locator.BuildLocator()
    hit = [0.0, 0.0, 0.0]
    cid, sub, d2 = reference(0), reference(0), reference(0.0)
    result = []
    for pos in positions:
        locator.FindClosestPoint(pos, hit, cid, sub, d2)
        result.append(float(d2) ** 0.5)
    return np.array(result)


def extract(domain, config, scale):
    """One path per outlet. Sample radii from the wall, excluding all end caps."""
    keys(config, ("spacing", "min_size", "max_size", "samples_per_diameter"))
    step, low, high = (number(config[k], k) * scale for k in ("spacing", "min_size", "max_size"))
    samples = number(config["samples_per_diameter"], "samples_per_diameter")
    if low > high or samples < 1:
        raise ValueError("invalid centerline size limits or samples_per_diameter")
    try:
        from scipy.ndimage import distance_transform_edt
        from skimage.graph import MCP_Geometric
        from vtkmodules import vtkCommonCore  # noqa: F401
    except ImportError as exc:
        raise ValueError("install eonmesh[centerline] to extract centerlines") from exc
    points, faces, tags = domain.points, domain.faces, domain.tags
    outlets = [int(t) for t in np.unique(tags) if is_outlet(t)]
    if 1 not in tags or not outlets:
        raise ValueError("centerline requires inlet 1 and one or more outlets")
    mask, origin = _mask(points, faces, step)
    if not mask.any():
        raise ValueError("empty centerline grid, reduce spacing")
    clearance = distance_transform_edt(mask)
    cost = np.full(mask.shape, np.inf)
    cost[mask] = 1 / clearance[mask] ** 2

    def seed(tag):
        a, b, c = points[faces[tags == tag].T]
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
        center = np.average((a + b + c) / 3, axis=0, weights=area)
        idx = np.rint((center - origin) / step).astype(int)
        window = np.maximum(idx - 3, 0)
        search = tuple(slice(i, j + 4) for i, j in zip(window, idx))
        candidates = window + np.argwhere(mask[search])
        if not len(candidates):
            raise ValueError(f"cannot seed port {tag}, reduce spacing or check cap")
        d = np.linalg.norm(origin + candidates * step - center, axis=1)
        if d.min() > 2 * step or np.max(clearance[search]) < 1.5:
            raise ValueError(f"port {tag} is under-resolved or off center, reduce spacing")
        return tuple(candidates[d.argmin()].tolist())

    start = seed(1)
    ends = [seed(t) for t in outlets]
    # Six-neighbor paths prevent taking diagonal shortcuts across a thin wall.
    graph = MCP_Geometric(cost, fully_connected=False)
    total, _ = graph.find_costs([start], ends=ends)
    paths, edges, labels = [], [], []
    offset = 0
    for tag, end in zip(outlets, ends):
        if not np.isfinite(total[end]) or start == end:
            raise ValueError(f"no voxel path to outlet {tag}, reduce spacing")
        path = origin + np.asarray(graph.traceback(end)) * step
        paths.append(path)
        indices = offset + np.arange(len(path) - 1)
        edges.append(np.column_stack((indices, indices + 1)))
        labels.extend([tag] * len(indices))
        offset += len(path)
    positions = np.vstack(paths)
    radii = _radius(points, faces[tags == WALL], positions)
    if not np.isfinite(radii).all() or radii.min() <= 0:
        raise ValueError("centerline touches the wall, reduce spacing")
    return Lines(
        positions,
        np.vstack(edges),
        np.asarray(labels),
        radii,
        np.clip(2 * radii / samples, low, high),
    )
