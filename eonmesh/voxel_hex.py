"""Unsmoothed, shared-node Hex8 geometry from a regular multi-label image."""

from pathlib import Path
from tempfile import TemporaryDirectory

import meshio
import numpy as np

from .bundle_io import _hash, _read, _write_json

# VTK order, with x fastest in the source image.
_OFFSETS = np.array(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
    dtype=np.int64,
)
_FACES = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]


def _ambiguous_stars():
    """Reject disconnected occupied or empty octants around a grid vertex."""
    adjacent = np.sum(np.abs(_OFFSETS[:, None] - _OFFSETS[None]), axis=2) == 1
    invalid = np.zeros(256, dtype=bool)
    for k in range(1, 255):
        occupied = (k & (1 << np.arange(8))) != 0
        seen = np.zeros(8, dtype=bool)
        seen[occupied.argmax()] = True
        while True:
            extended = seen | (occupied & adjacent[seen].any(axis=0))
            if np.array_equal(seen, extended):
                break
            seen = extended
        if not np.array_equal(seen, occupied):
            invalid[k] = invalid[255 - k] = True
    return invalid


def generate(labels_zyx, spacing_mm, origin_mm, direction):
    """Origin is the physical centre of voxel [0,0,0], direction columns are X,Y,Z."""
    lab, h, origin, rotation = map(np.asarray, (labels_zyx, spacing_mm, origin_mm, direction))
    if (
        lab.ndim != 3
        or not lab.size
        or lab.dtype.kind not in "iu"
        or lab.min() < 0
        or lab.max() > 2147483647
        or not lab.any()
        or h.shape != (3,)
        or origin.shape != (3,)
        or rotation.shape != (3, 3)
        or any(x.dtype.kind not in "iuf" or not np.isfinite(x).all() for x in (h, origin, rotation))
        or np.any(h <= 0)
    ):
        raise ValueError("invalid image labels, spacing, origin or direction")
    rotation = rotation.astype(float)
    if (
        not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1.0e-10)
        or np.linalg.det(rotation) <= 0
    ):
        raise ValueError("expected a right-handed orthonormal image frame")
    z, y, x = np.nonzero(lab)
    tag = lab[z, y, x].astype(np.int32)
    nz, ny, nx = np.array(lab.shape) + 1
    stride = np.array([1, nx, nx * ny])
    linear = x + nx * (y + ny * z)
    used, indices = np.unique(linear[:, None] + _OFFSETS @ stride, return_inverse=True)
    cells = indices.reshape(-1, 8)
    lattice = np.column_stack(np.unravel_index(used, (nz, ny, nx))[::-1])
    points = (((lattice - 0.5) * h) @ rotation.T + origin) * 0.001
    if not np.isfinite(points).all():
        raise ValueError("image coordinates overflow")
    # Thin, edge-only contacts are unsafe even when the labels form a single
    # connected component elsewhere. Inspect local links without repairing them.
    ambiguous = _ambiguous_stars()

    def validate(rows, registry=None):
        star = np.zeros(len(points) if registry is None else len(registry), dtype=np.uint8)
        for k in range(8):
            np.bitwise_or.at(star, rows[:, k], 1 << k)
        bad = np.flatnonzero(ambiguous[star])
        if len(bad):
            i = bad[0] if registry is None else registry[bad[0]]
            raise ValueError(f"non-manifold voxel contact at grid vertex {lattice[i].tolist()}")

    validate(cells)
    labels, counts = np.unique(tag, return_counts=True)
    if len(labels) > 1:
        order = np.argsort(tag, kind="stable")
        for ids in np.split(order, np.cumsum(counts)[:-1]):
            # Compress the local registry for many small material regions.
            registry, local = np.unique(cells[ids], return_inverse=True)
            validate(local.reshape(-1, 8), registry)
    faces, owners, others = [], [], []
    for corners in _FACES:
        dx, dy, dz = _OFFSETS[corners].sum(axis=0) // 2 - 1
        xx, yy, zz = x + dx, y + dy, z + dz
        inside = (xx >= 0) & (xx < nx - 1) & (yy >= 0) & (yy < ny - 1) & (zz >= 0) & (zz < nz - 1)
        neighbor = np.zeros_like(tag)
        neighbor[inside] = lab[zz[inside], yy[inside], xx[inside]]
        keep = (neighbor == 0) | (tag < neighbor)
        faces.append(cells[keep][:, corners])
        owners.append(tag[keep])
        others.append(neighbor[keep])
    faces, owner, other = np.vstack(faces), np.concatenate(owners), np.concatenate(others)
    interface = int(np.count_nonzero(other))
    exterior = len(faces) - interface
    volume = float(np.prod(h.astype(float)))
    if not np.isfinite(volume) or volume <= 0:
        raise ValueError("invalid voxel volume")
    # The exact affine map must survive transformation to the output precision.
    for k in range(0, len(cells), 32768):
        physical = points[cells[k : k + 32768]]
        if not np.allclose(
            physical - physical[:, :1],
            (_OFFSETS * h) @ rotation.T * 0.001,
            rtol=1.0e-9,
            atol=float(h.min()) * 1.0e-12,
        ):
            raise ValueError("image origin or spacing loses coordinate precision")
    body = meshio.Mesh(points, [("hexahedron", cells)], cell_data={"RegionID": [tag]})
    ids, rev = np.unique(faces, return_inverse=True)
    skin = meshio.Mesh(
        points[ids],
        [("quad", rev.reshape(-1, 4))],
        point_data={"VolumePointID": ids},
        cell_data={"OwnerRegion": [owner], "OtherRegion": [other]},
    )
    report = dict(
        format=1,
        coordinate_unit="m",
        hex8=len(cells),
        points=len(points),
        interface_quads=interface,
        exterior_quads=exterior,
        internal_same_label_faces=(6 * len(cells) - exterior) // 2 - interface,
        volume_mm3=volume * len(cells),
        edge_ratio=float(h.max() / h.min()),
        regions={
            str(i): dict(cells=int(n), volume_mm3=volume * int(n)) for i, n in zip(labels, counts)
        },
    )
    return body, skin, report


def export(image, out):
    from .partition import _same_mesh

    image, out = Path(image), Path(out)
    if out.exists():
        raise ValueError("choose a new voxel output directory")
    names = ("labels_zyx", "spacing_mm", "origin_mm", "direction")
    with np.load(image, allow_pickle=False) as data:
        if set(data.files) != set(names):
            raise ValueError(f"expected voxel NPZ with {names}")
        body, skin, report = generate(*(data[name] for name in names))
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp) / "voxel"
        root.mkdir()
        report["source_sha256"] = _hash(image)
        report["sha256"] = {}
        for name, mesh in (("volume.vtu", body), ("boundaries.vtu", skin)):
            meshio.write(root / name, mesh)
            if not _same_mesh(_read(root / name), mesh):
                raise ValueError("voxel readback differs from source labels")
            report["sha256"][name] = _hash(root / name)
        _write_json(root / "quality.json", report)
        root.rename(out)
    return report
