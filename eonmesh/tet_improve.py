"""Export and replay a Tet4 quality optimization run."""

from pathlib import Path

from .bundle import _consistent, _hash, _write_json
from .derived import staging, verify_tet, write_tet
from .schema import load_json
from .tet_improve_kernel import improve, settings
from .topology import source_components
from .transform import _input

__all__ = ["export", "improve", "settings", "verify"]


def export(source, controls, out):
    identity = _hash(Path(source) / "manifest.json")
    p, t, r, _, tags, _ = _input(source)
    result, report = improve(p, t, r, tags, controls)
    with staging(out) as stage:
        report.update(write_tet(stage, *result, fluid_components=source_components(source)))
        report["source_manifest_sha256"] = identity
        _write_json(stage / "improvement.json", report)
        if _hash(Path(source) / "manifest.json") != identity:
            raise ValueError("input changed during improvement")
    return report


def verify(source, out):
    out = Path(out)
    stored = load_json(out / "improvement.json")
    p, t, r, _, tags, _ = _input(source)
    (x, c, m, _, labels), report = improve(p, t, r, tags, stored["settings"])
    verify_tet(out, (x, c, m, labels), fluid_components=source_components(source))
    report.update(
        source_manifest_sha256=_hash(Path(source) / "manifest.json"),
        input_sha256=_hash(out / "mesh.npz"),
        output_manifest_sha256=_hash(out / "mesh" / "manifest.json"),
    )
    if not _consistent(stored, report):
        raise ValueError("tetrahedral improvement receipt mismatch")
    return report
