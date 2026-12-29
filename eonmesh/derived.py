"""Small transactional writer for derived, explicitly tagged Tet4 geometry."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .bundle import _hash, _write_json, build
from .partition import _load
from .schema import load_json
from .topology import audit_domains, declared_components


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


def write_tet(
    directory, points, cells, regions, analysis, tags, *, anatomy=None, fluid_components=1
):
    """Write SI arrays, reconstruct the solver bundle and compare it on disk."""
    from .domains import split

    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    recipe = tet_recipe(anatomy=anatomy, fluid_components=fluid_components)
    domains = split(points, cells, regions, analysis, tags)
    if not audit_domains(domains, geometry=recipe["geometry"])["strict_pass"]:
        raise ValueError("derived topology is not strict")
    labels = regions if anatomy is None else anatomy
    if any(np.asarray(a).dtype.kind not in "iu" for a in (cells, labels, tags)):
        raise ValueError("derived connectivity and labels must be integer arrays")
    # The Tet4 reader widens indices and coordinates. Store that canonical
    # representation even when a backend supplies compact 32-bit arrays.
    ext = analysis.neighbors < 0
    np.savez_compressed(
        directory / "mesh.npz",
        format=1,
        points=np.asarray(points, dtype=np.float64),
        cells=np.asarray(cells, dtype=np.int64),
        **{("regions" if anatomy is None else "anatomy"): np.asarray(labels, dtype=np.int64)},
        exterior_faces=np.asarray(analysis.faces[ext], dtype=np.int64),
        exterior_tags=np.asarray(tags[ext], dtype=np.int64),
    )
    _write_json(directory / "recipe.json", recipe)
    build(directory / "recipe.json", directory / "mesh")
    verify_tet(
        directory,
        (points, cells, regions, tags),
        anatomy=anatomy,
        fluid_components=fluid_components,
    )
    return dict(
        input_sha256=_hash(directory / "mesh.npz"),
        output_manifest_sha256=_hash(directory / "mesh" / "manifest.json"),
    )


def tet_recipe(*, anatomy=None, fluid_components=1):
    kind = "tet_mesh" if anatomy is None else "labelled_tet"
    geom = dict(type=kind, path="mesh.npz", fluid_components=fluid_components)
    if declared_components(geom) == 1:
        del geom["fluid_components"]
    return dict(version=1, units="m", geometry=geom)


def check_recipe(directory, *, anatomy=None, fluid_components=1):
    expected = tet_recipe(anatomy=anatomy, fluid_components=fluid_components)
    for path in (directory / "recipe.json", directory / "mesh" / "recipe.json"):
        actual = load_json(path)
        if actual != expected or type(actual["version"]) is not int:
            raise ValueError("invalid derived mesh recipe")
        declared_components(actual["geometry"])
    if load_json(directory / "mesh" / "manifest.json")["source_sha256"] != _hash(
        directory / "mesh.npz"
    ):
        raise ValueError("derived NPZ does not match the solver manifest")


def verify_tet(directory, expected, *, anatomy=None, fluid_components=1):
    directory = Path(directory)
    p, t, r, a, tags, labels = _load(directory / "mesh")
    if not np.array_equal(labels, anatomy):
        raise ValueError("derived anatomy differs")
    if any(
        not np.array_equal(old, new) for old, new in zip(expected, (p, t, r, tags), strict=True)
    ):
        raise ValueError("derived Tet4 geometry or labels differ")
    check_recipe(directory, anatomy=anatomy, fluid_components=fluid_components)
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
        if (
            len(z.files) != len(fields)
            or set(z.files) != set(fields)
            or any(
                z[k].dtype != np.asarray(v).dtype or not np.array_equal(z[k], v)
                for k, v in fields.items()
            )
        ):
            raise ValueError("derived NPZ differs from its solver bundle")
