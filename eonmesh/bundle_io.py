"""Bundle serialization and numeric comparison, independent of stage orchestration."""

import hashlib
import io
import json
from contextlib import redirect_stdout

import meshio
import numpy as np


def _hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )


def _write_msh(path, domain):
    labels = [domain.tags, np.full(len(domain.cells), domain.region)]
    mesh = meshio.Mesh(
        domain.points,
        [("triangle", domain.faces), ("tetra", domain.cells)],
        cell_data={"gmsh:physical": labels, "gmsh:geometrical": labels},
    )
    meshio.write(path, mesh, file_format="gmsh22", binary=False)


def _read(path):
    try:
        # meshio prints a blank line when it encounters a Gmsh section delimiter.
        with redirect_stdout(io.StringIO()):
            return meshio.read(path)
    except SystemExit as exc:
        raise ValueError(f"cannot parse {path.name}") from exc


def _consistent(actual, expected):
    if isinstance(expected, dict):
        return (
            isinstance(actual, dict)
            and actual.keys() == expected.keys()
            and all(_consistent(actual[k], v) for k, v in expected.items())
        )
    if isinstance(expected, float):
        return type(actual) is float and np.isclose(actual, expected, rtol=1e-12, atol=0)
    return actual == expected
