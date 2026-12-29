"""Generate and replay a pure Tet4 mesh advanced from a fixed-tag source wall."""

from pathlib import Path

from . import layer_insertion
from .bundle_io import _consistent, _hash, _write_json
from .derived import staging, verify_tet, write_tet
from .domains import label_faces
from .quality import analyze
from .schema import keys, load_json, number
from .topology import source_components
from .transform import _input


def settings(raw):
    keys(raw, ("boundary_layer",), ("insertion", "priority_passes", "search", "min_mean_ratio"))
    cfg = dict(insertion={}, priority_passes=2, search=128, min_mean_ratio=0.0)
    cfg.update(raw)
    layer_insertion.settings(cfg["boundary_layer"], cfg["insertion"])
    if (
        type(cfg["priority_passes"]) is not int
        or not 0 <= cfg["priority_passes"] <= 5
        or type(cfg["search"]) is not int
        or not 1 <= cfg["search"] <= 1000
        or not 0 <= number(cfg["min_mean_ratio"], "min_mean_ratio", positive=False) <= 1
    ):
        raise ValueError("invalid advancing tetrahedron controls")
    return cfg


def _compute(source, options):
    cfg = settings(options)
    digest = _hash(Path(source) / "manifest.json")
    p, t, r, a, tags, _ = _input(source)
    outside = a.neighbors < 0
    boundary = {
        tuple(sorted(f)): int(k) for f, k in zip(a.faces[outside], tags[outside], strict=True)
    }
    q, c, m, ext, _, info = layer_insertion.insert(
        p,
        t,
        r,
        boundary,
        cfg["boundary_layer"],
        cfg["insertion"],
        1.0,
        march=cfg,
        fluid_components=source_components(source),
    )
    b = analyze(q, c, m)
    labels = label_faces(b, ext)
    if _hash(Path(source) / "manifest.json") != digest:
        raise ValueError("advancing Tet4 source changed")
    info.update(source_manifest_sha256=digest, format=1, settings=cfg, output_cells=len(c))
    return (q, c, m, b, labels), info


def export(source, options, out):
    result, row = _compute(source, options)
    with staging(out) as stage:
        row.update(write_tet(stage, *result, fluid_components=source_components(source)))
        _write_json(stage / "march.json", row)
    return row


def verify(source, out):
    dest = Path(out)
    stored = load_json(dest / "march.json")
    (p, t, r, _, labels), info = _compute(source, stored["settings"])
    verify_tet(dest, (p, t, r, labels), fluid_components=source_components(source))
    info.update(
        input_sha256=_hash(dest / "mesh.npz"),
        output_manifest_sha256=_hash(dest / "mesh" / "manifest.json"),
    )
    if not _consistent(stored, info):
        raise ValueError("advancing tetrahedron receipt differs")
    return info
