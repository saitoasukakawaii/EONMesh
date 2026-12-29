"""Standalone cylindrical face map and local quadratic error inspection."""

import csv
import io
import json
from pathlib import Path

import numpy as np

from . import adaptive_tet10
from .bundle_io import _hash, _read
from .derived import staging
from .order_plot import shape
from .schema import EXTERIOR, SCALES, WALL, load_json
from .tube import _profiles


def _records(skin):
    rows = []
    for k, block in enumerate(skin.cells):
        fields = {name: v[k] for name, v in skin.cell_data.items()}
        idx = np.flatnonzero(fields["ErrorPatchCount"] > 0)
        nodes = skin.points[block.data[idx]] * 1000
        bary = fields["WitnessBarycentric"][idx]
        weights = shape(bary) if block.type == "triangle6" else bary
        xyz = np.einsum("ij,ijk->ik", weights, nodes)
        for n, i in enumerate(idx):
            rows.append(
                dict(
                    id=int(fields["SourceFaceID"][i]),
                    tag=int(fields["BoundaryID"][i]),
                    order=2 if block.type == "triangle6" else 1,
                    sampled=float(fields["SampledError_m"][i]) * 1e6,
                    witness=float(fields["WitnessError_m"][i]) * 1e6,
                    upper=float(fields["ErrorUpperBound_m"][i]) * 1e6,
                    count=int(fields["ErrorPatchCount"][i]),
                    bary=bary[n].tolist(),
                    xyz=xyz[n].tolist(),
                    nodes=nodes[n].tolist(),
                )
            )
    return sorted(rows, key=lambda x: x["id"])


def _csv(rows):
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(
        [
            "SourceFaceID",
            "BoundaryID",
            "GeometryOrder",
            "Sampled_um",
            "Witness_um",
            "UpperBound_um",
            "Lambda0",
            "Lambda1",
            "Lambda2",
            "WitnessX_mm",
            "WitnessY_mm",
            "WitnessZ_mm",
            "Patches",
        ]
    )
    for r in rows:
        writer.writerow(
            [
                r["id"],
                r["tag"],
                r["order"],
                r["sampled"],
                r["witness"],
                r["upper"],
                *r["bary"],
                *r["xyz"],
                r["count"],
            ]
        )
    return out.getvalue().encode("utf-8")


def _render(source, skin, report):
    if "surface_bound" not in report:
        raise ValueError("wall report requires an analytic tube")
    recipe = load_json(Path(source) / "recipe.json")
    stations = _profiles(recipe["geometry"]["stations"]) * SCALES[recipe["units"]] * 1000
    rows = _records(skin)
    b = report["surface_bound"]
    if not rows or len(rows) != b["wall_faces"]:
        raise ValueError("tube report has inconsistent face count")
    limit = report["settings"].get("max_surface_error_m")
    data = dict(
        tet4=report["tet4"],
        tet10=report["tet10"],
        stations=stations.tolist(),
        witness=b["witness_face"],
        upper=b["upper_bound_face"],
        wall=WALL,
        outer=EXTERIOR,
        limit=None if limit is None else limit * 1e6,
        steps=b["promotion_history"],
        tags=sorted({r["tag"] for r in rows}),
        source=report["source_manifest_sha256"],
        rows=rows,
    )
    json_data = json.dumps(data, allow_nan=False, ensure_ascii=True, separators=(",", ":"))
    template = Path(__file__).with_name("order_report.html").read_text(encoding="utf8")
    page = template.replace("__WALL_DATA__", json_data.replace("<", r"\u003c"))
    return {"faces.csv": _csv(rows), "index.html": page.encode("utf8")}


def _check(dest, files):
    if (
        not dest.is_dir()
        or dest.is_symlink()
        or {p.name for p in dest.iterdir()} != set(files)
        or any(
            (dest / k).is_symlink() or not (dest / k).is_file() or (dest / k).read_bytes() != v
            for k, v in files.items()
        )
    ):
        raise ValueError("tube wall report differs")


def write_verified(source, skin, row, out):
    """Used immediately after workbench elevation and replay."""
    files = _render(source, skin, row)
    with staging(out) as dest:
        for name, content in files.items():
            (dest / name).write_bytes(content)
        _check(dest, files)


def generate(source, archive, out, *, check=False):
    row = adaptive_tet10.verify(source, archive)
    path = Path(archive) / "boundaries.vtu"
    skin = _read(path)
    if _hash(path) != row["sha256"]["boundaries.vtu"]:
        raise ValueError("tube wall changed during replay")
    if check:
        _check(Path(out), _render(source, skin, row))
    else:
        write_verified(source, skin, row, out)
    return row["surface_bound"]
