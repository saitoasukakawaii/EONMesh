"""Typed mesh and array readback for stand-alone, replayable geometry workflows."""

from pathlib import Path

import numpy as np

from .bundle_io import _consistent, _hash, _read, _write_json
from .derived import staging
from .partition import _same_mesh
from .schema import load_json


def _same_view(actual, expected):
    if not any(b.type.startswith("polyhedron") for b in expected.cells):
        return _same_mesh(actual, expected)
    if (
        not np.array_equal(actual.points, expected.points)
        or [b.type for b in actual.cells] != [b.type for b in expected.cells]
        or set(actual.cell_data) != set(expected.cell_data)
        or set(actual.point_data) != set(expected.point_data)
        or any(not np.array_equal(actual.point_data[k], v) for k, v in expected.point_data.items())
    ):
        return False
    for a, b in zip(actual.cells, expected.cells, strict=True):
        if len(a.data) != len(b.data):
            return False
        for f, g in zip(a.data, b.data, strict=True):
            if len(f) != len(g) or any(not np.array_equal(x, y) for x, y in zip(f, g, strict=True)):
                return False
    return all(
        len(actual.cell_data[k]) == len(v)
        and all(np.array_equal(x, y) for x, y in zip(actual.cell_data[k], v, strict=True))
        for k, v in expected.cell_data.items()
    )


def _validate(root, name, meshes, arrays, report, views):
    expected = set(meshes) | set(arrays) | set(views) | {name}
    if (
        any(p.is_symlink() or not p.is_file() for p in root.iterdir())
        or {p.name for p in root.iterdir()} != expected
    ):
        raise ValueError(f"{name} archive file set differs")
    digest = {k: _hash(root / k) for k in sorted(expected - {name})}
    row = dict(report, sha256=digest)
    if not _consistent(load_json(root / name), row):
        raise ValueError(f"{name} receipt differs")
    for key, content in views.items():
        if (root / key).read_bytes() != content:
            raise ValueError(f"{key} view differs")
    for key, mesh in meshes.items():
        if not _same_view(_read(root / key), mesh):
            raise ValueError(f"{key} geometry or fields differ")
    for key, data in arrays.items():
        with np.load(root / key, allow_pickle=False) as z:
            if (
                set(z.files) != set(data)
                or len(z.files) != len(data)
                or any(
                    z[k].dtype != v.dtype or not np.array_equal(z[k], v) for k, v in data.items()
                )
            ):
                raise ValueError(f"{key} arrays differ")
    return row


def publish(dest, name, meshes, arrays, report, *, views=None):
    views = {} if views is None else views
    with staging(dest) as root:
        for key, mesh in meshes.items():
            mesh.write(root / key)
        for key, data in arrays.items():
            np.savez_compressed(root / key, **data)
        for key, content in views.items():
            (root / key).write_bytes(content)
        hashes = {k: _hash(root / k) for k in sorted(set(meshes) | set(arrays) | set(views))}
        _write_json(root / name, dict(report, sha256=hashes))
        return _validate(root, name, meshes, arrays, report, views)


def replay(dest, name, meshes, arrays, report, *, views=None):
    return _validate(Path(dest), name, meshes, arrays, report, {} if views is None else views)
