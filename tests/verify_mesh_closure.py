"""Observed branch, wall, MMG and medical exchange results; only synthetic geometry."""
import argparse
import copy
import json
import os
import sys
from pathlib import Path

import numpy as np

from eonmesh.anatomy import audit_bundle
from eonmesh.batch import run_batch
from eonmesh.bundle import build, check
from eonmesh.config import load_json
from eonmesh.quality import analyze
from eonmesh.surface import generate
from eonmesh.surface_prep import _read
from eonmesh.topology import audit_bundle as topology

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n", encoding="utf8")


def case(root, name, config):
    path = root / (name + ".json")
    save(path, config)
    out = root / name
    q = build(path, out)
    assert check(out) == q
    return out, q


def branch(root):
    result = run_batch(EXAMPLES / "branch-closure.json", root / "branch")
    rows = result["cases"]
    assert rows["baseline"]["status"] == "passed", rows
    assert rows["fixed-repair"]["status"] == "passed", rows
    assert "fixed-repair" in result["ranking"], result
    fixed = load_json(root / "branch" / "fixed-repair" / "repair.json")
    before, after = fixed["before"]["mean_ratio"], fixed["after"]["mean_ratio"]
    assert after["min"] >= before["min"] - 1e-12
    best = result["ranking"][0]
    return {"baseline_min": rows["baseline"]["quality"]["min"], "best": best,
            "best_min": rows[best]["quality"]["min"],
            "best_relative_gain": rows[best]["quality"]["min"] / rows["baseline"]["quality"]["min"] - 1,
            "fixed_repair_moves": fixed["accepted_moves"], "ranking": result["ranking"],
            "cases": rows}


def wall(root):
    cfg = load_json(EXAMPLES / "surface-fsi.json")
    g = cfg["geometry"]
    g["path"] = str(EXAMPLES / "lumen.obj")
    samples, _, _ = _read(Path(g["path"]), None)
    values = .22 + .08 * samples[:, 0] / 5
    g["wall"] = {"thickness": {"source": "image_derived_estimate", "points": samples.tolist(),
                                "values": values.tolist(), "max_distance": 10, "neighbors": len(samples)},
                 "layers": 3, "growth": 1.5}
    out, q = case(root, "variable-wall", cfg)
    # Independently reconstruct the wall offsets from the final Tet4 artifact.
    import meshio

    mesh = meshio.read(out / "volume.vtu")
    points, cells = mesh.points, mesh.get_cells_type("tetra")
    regions = mesh.get_cell_data("RegionID", "tetra")
    a = analyze(points, cells, regions)
    ids = np.unique(a.faces[a.neighbors >= 0])
    base = points[ids] * 1000
    n = len(ids)
    offsets = np.linalg.norm(points[-3*n:].reshape(3,n,3)*1000-base, axis=2)
    distance = np.linalg.norm(base[:,None,:] - samples[None,:,:], axis=2)
    expected = []
    for d in distance:
        if d.min() < 1e-12:
            expected.append(values[d.argmin()])
        else:
            weights = 1 / d**2
            expected.append(float(weights @ values / weights.sum()))
    widths = np.array([1., 1.5, 2.25])
    fractions = np.cumsum(widths) / widths.sum()
    error = float(np.max(np.abs(offsets - fractions[:,None] * expected)))
    assert error < 1e-10
    assert float(offsets[-1].max() - offsets[-1].min()) > .03
    return {"sample_source": "synthetic image-derived estimate fixture; not measured patient thickness",
            "thickness_mm_range": [float(offsets[-1].min()),float(offsets[-1].max())],
            "max_offset_error_mm": error, "tetrahedra": q["tetrahedra"]}


def adaptive(root):
    cfg = load_json(EXAMPLES / "mmg-fsi.json")
    cfg["adapt"]["quality_guard"] = {"on_degradation": "rollback"}
    out, q = case(root, "guarded-mmg", cfg)
    receipt = load_json(out / "adaptation.json")
    result = {"guard": receipt["quality_guard"], "before": receipt["before"]["mean_ratio"],
              "selected": q["mean_ratio"]}
    # A real centerline tensor metric on the fixed-surface FSI tube.
    cfg = load_json(EXAMPLES / "mmg-fsi.json")
    cfg["centerline"] = {"spacing": .2, "min_size": .6, "max_size": 1.2,
                          "samples_per_diameter": 5}
    cfg["adapt"] = {"mode": "anisotropic-centerline", "axial_ratio": 1.7,
                    "preserve_surface": True, "quality_guard":{"on_degradation":"rollback",
                    "max_min_drop":.15,"max_p05_drop":.15,"max_mean_drop":.15}}
    try:
        out, q = case(root, "anisotropic-centerline", cfg)
    except (ValueError, RuntimeError, OSError) as exc:
        result["centerline_metric"] = {"status":"rejected", "reason":str(exc)}
    else:
        receipt = load_json(out / "adaptation.json")
        result["centerline_metric"] = {"status":"passed","metric":receipt["metric"],
                                       "decision":receipt["quality_guard"]["decision"],
                                       "quality":q["mean_ratio"]}
    return result


def branch_layers(root):
    source = load_json(EXAMPLES / "branch-fsi.json")
    source["geometry"]["path"] = str(EXAMPLES / "branch.obj")
    trials = []
    for i, thick in enumerate((.04,.08,.12)):
        cfg = copy.deepcopy(source)
        cfg["geometry"]["boundary_layer"] = {"thickness":thick,"layers":2,"growth":1.3,
                                             "smoothing_iterations":5}
        try:
            out, q = case(root, f"branch-layer-{i}", cfg)
        except (ValueError, RuntimeError, OSError) as exc:
            trials.append({"thickness_mm":thick,"status":"rejected","reason":str(exc)})
        else:
            assert topology(out)["strict_pass"]
            trials.append({"thickness_mm":thick,"status":"passed",
                           "prisms":load_json(out / "prisms.json"),"quality":q["mean_ratio"]})
    return trials


def medical(root, medical_root):
    # Import the pinned project's public synthetic fixture, not patient data.
    sys.path.insert(0, str(medical_root / "tests"))
    from test_medimg_19_26 import mini, rules
    from eonmedimage.vascular.tetmesh import tetrahedralize, export_tet_reference
    from eonmedimage.vascular.plc import remesh_tetgen

    reference = tetrahedralize(mini())
    records = {}
    reports = {}
    for method in ("voxel", "tetgen"):
        path = root / (method + ".npz")
        remesh = None
        if method == "voxel":
            export_tet_reference(reference, rules(), path)
        else:
            remesh = remesh_tetgen(reference, rules(), path, max_volume_mm3=.08)
        cfg = {"version":1,"units":"mm","geometry":{"type":"labelled_tet","path":str(path)},
               "quality":{"min_mean_ratio":.005}}
        if os.environ.get("EONMESH_NATIVE_MEDICAL") == "1":
            from eonmesh.labelled_tet import generate as load_tet
            geom = cfg["geometry"]
            reference_mesh = load_tet(geom, .001, path)
            geom["backend"] = "native"
            for a, b in zip(reference_mesh, load_tet(geom, .001, path)):
                np.testing.assert_equal(a, b)
            print(method, "native five-label import matches Python")
        out, q = case(root, "medical-"+method, cfg)
        report = audit_bundle(out, collision=True)
        assert report["strict_pass"], report["failures"]
        assert report["collision"]=="passed" and len(report["tears"])==2
        for tear in report["tears"]:
            assert np.isclose(tear["volume_m3"], .125e-9, rtol=1e-7)
            for area in tear["lumen_contact_area_m2"].values():
                assert np.isclose(area, .25e-6, rtol=1e-7)
        reports[method] = report
        records[method] = {"tetrahedra":q["tetrahedra"], "min_mean_ratio":q["mean_ratio"]["min"],
                           "remesh":remesh,"anatomy_audit":report}
        save(root / ("anatomy-"+method+".json"), report)
    for key in reports["voxel"]["contacts"]:
        assert np.isclose(reports["voxel"]["contacts"][key]["area_m2"],
                          reports["tetgen"]["contacts"][key]["area_m2"], rtol=1e-7)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--medical-root", required=True, type=Path)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    result = {}
    # Record each gate immediately, so later failure retains earlier evidence.
    for name, function in (("branch",lambda:branch(root)),("wall",lambda:wall(root)),
                           ("adaptation",lambda:adaptive(root)),("branch_layers",lambda:branch_layers(root)),
                           ("medical",lambda:medical(root,args.medical_root.resolve()))):
        result[name] = function()
        save(root / "closure.json", result)
        print(name, json.dumps(result[name],allow_nan=False), flush=True)
    print("Synthetic geometry closure passed; exploratory rejection results are retained.")


if __name__ == "__main__":
    main()
