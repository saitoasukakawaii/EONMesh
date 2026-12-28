"""Small transactional writer for derived, explicitly tagged Tet4 geometry."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .bundle import _hash, _write_json, build
from .partition import _load
from .schema import load_json
from .topology import audit_domains


@contextmanager
def staging(destination):
    dest = Path(destination).absolute()
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".eonmesh-") as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        yield stage
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        stage.rename(dest)


def write_tet(directory, points, cells, regions, analysis, tags, *, anatomy=None):
    """Write SI arrays, reconstruct the solver bundle and compare it on disk."""
    from .domains import split

    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    if not audit_domains(split(points, cells, regions, analysis, tags))["strict_pass"]:
        raise ValueError("derived topology is not strict")
    ext = analysis.neighbors < 0
    np.savez_compressed(
        directory / "mesh.npz",
        format=1,
        points=points,
        cells=cells,
        **(dict(regions=regions) if anatomy is None else dict(anatomy=anatomy)),
        exterior_faces=analysis.faces[ext],
        exterior_tags=tags[ext],
    )
    _write_json(
        directory / "recipe.json",
        _recipe(anatomy),
    )
    build(directory / "recipe.json", directory / "mesh")
    verify_tet(directory, (points, cells, regions, tags), anatomy=anatomy)
    return dict(
        input_sha256=_hash(directory / "mesh.npz"),
        output_manifest_sha256=_hash(directory / "mesh" / "manifest.json"),
    )


def _recipe(anatomy):
    kind = "tet_mesh" if anatomy is None else "labelled_tet"
    return dict(version=1, units="m", geometry=dict(type=kind, path="mesh.npz"))


def verify_tet(directory, expected, *, anatomy=None):
    directory = Path(directory)
    p, t, r, a, tags, labels = _load(directory / "mesh")
    if not np.array_equal(labels, anatomy):
        raise ValueError("derived anatomy differs")
    if any(
        not np.array_equal(old, new) for old, new in zip(expected, (p, t, r, tags), strict=True)
    ):
        raise ValueError("derived Tet4 geometry or labels differ")
    if load_json(directory / "recipe.json") != _recipe(anatomy):
        raise ValueError("invalid derived mesh recipe")
    ext = a.neighbors < 0
    fields = dict(
        format=1,
        points=p,
        cells=t,
        exterior_faces=a.faces[ext],
        exterior_tags=tags[ext],
        **(dict(regions=r) if anatomy is None else dict(anatomy=labels)),
    )
    with np.load(directory / "mesh.npz", allow_pickle=False) as z:
        if set(z.files) != set(fields) or any(
            not np.array_equal(z[k], v) for k, v in fields.items()
        ):
            raise ValueError("derived NPZ differs from its solver bundle")
