"""Final surface policies and backend-independent certificate replay."""

import tempfile
import unittest
from contextlib import contextmanager
from importlib.util import find_spec
from pathlib import Path

import meshio
import numpy as np

from eonmesh import bundle, surface_certificate, surface_distance
from eonmesh import surface_fidelity as fidelity
from eonmesh.bundle_io import _hash, _write_json
from eonmesh.schema import load_json
from eonmesh.surface_remesh import Reference

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
SURFACE = all(find_spec(k) for k in ("tetgen", "igl"))


class PortableEvidenceTests(unittest.TestCase):
    def test_policy(self):
        base = dict(max_deviation=0.02)
        for bad in (
            dict(max_deviation=-1),
            dict(max_deviation=False),
            dict(distance_bound=None),
            dict(tag_limits=[1]),
            dict(tag_limits={"03": 1}),
            dict(tag_limits={"3": -1}),
            dict(max_area_change=-0.1),
            dict(tag_area_limits={"1": False}),
            dict(distance_bound={"max_depth": -1}),
            dict(port=1),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                fidelity.settings({**base, **bad}, 0.001)
        policy = fidelity.settings(
            {**base, "tag_limits": {"1": 0.005}, "distance_bound": {"max_uncertainty": 0.001}},
            0.001,
        )
        self.assertAlmostEqual(policy.distance, 2e-5)
        self.assertAlmostEqual(policy.tag_limits[1], 5e-6)
        self.assertAlmostEqual(policy.controls["max_uncertainty"], 1e-6)

    def test_replay_checks_structure_and_point_distances(self):
        p = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]])
        a = (p, np.array([[0, 1, 2]]))
        b = (p + [0, 0, 0.125], a[1])
        # Split across vertex 0. The three leaves map to target face 0.
        data = dict(
            nodes=np.array([2, 0, 0, 0]),
            cuts=np.array([[0.25, 0.7]]),
            faces=np.array([0, 0]),
            pair=np.array([[0.0, 0, 0], [0, 0, 0.125]]),
        )
        controls = surface_distance.settings({})
        bound, report = surface_certificate.replay(a, b, data, 0.125, controls)
        self.assertEqual(report["leaves"], 3)
        self.assertAlmostEqual(bound[0], 0.125)
        for bad in (
            dict(nodes=np.array([2, 0, 0])),
            dict(nodes=np.array([2, 0, 0, 0, 0])),
            dict(nodes=np.array([2, 0, 0, 5])),
            dict(nodes=np.zeros(4, dtype=float)),
            dict(cuts=np.array([[-1e-9, 0.5]])),
            dict(cuts=np.array([[0.1, np.nan]])),
            dict(cuts=np.empty((0, 2))),
            dict(cuts=np.ones((2, 2))),
            dict(faces=np.array([-1, 0])),
            dict(pair=np.array([[0.0, 0, 0], [0.5, 0.5, 0.125]])),
            dict(pair=np.array([[0.9, 0.9, 0], [0.9, 0.9, 0.125]])),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                surface_certificate.replay(a, b, {**data, **bad}, 0.125, controls)
        with self.assertRaisesRegex(ValueError, "deviation limit"):
            surface_certificate.replay(a, b, data, 0.12, controls)
        with self.assertRaisesRegex(ValueError, "too deep"):
            surface_certificate.replay(a, b, data, 0.125, dict(controls, max_depth=0))

    def test_reject_weak_certificate_or_false_witness(self):
        p = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
        a = (p, np.array([[0, 1, 2], [1, 3, 2]]))
        b = (p, np.array([[0, 1, 3], [0, 3, 2]]))
        data = dict(
            nodes=np.array([0, 5]),
            cuts=np.empty((0, 2)),
            faces=np.array([0, 0]),
            pair=np.zeros((2, 3)),
        )
        with self.assertRaisesRegex(ValueError, "uncertainty"):
            surface_certificate.replay(
                a, b, data, 2, surface_distance.settings({"max_uncertainty": 0.2})
            )
        # The opposite corner belongs to face 1. A point on the diagonal
        # is a projection onto face 0 but fails the full nearest-face check.
        data["pair"] = np.array([[0.0, 1, 0], [0.5, 0.5, 0]])
        with self.assertRaisesRegex(ValueError, "nearest point"):
            surface_certificate.replay(a, b, data, 2, surface_distance.settings({}))

    @unittest.skipUnless(find_spec("igl"), "requires libigl for construction")
    def test_archive_roundtrip_and_multi_batch(self):
        p = np.array([[0.0, 0.0, 0.0], [1, 0, 0], [0.7, 0.6, 0.2], [0, 1, 0]])
        a = Reference(p, np.tile([[0, 1, 2], [0, 2, 3]], (1025, 1)))
        b = Reference(p, [[0, 1, 3], [1, 2, 3]])
        trace = surface_certificate.Recorder()
        cfg = surface_distance.settings({"max_uncertainty": 0.001})
        gen = surface_distance.directed(a, b, 0.15, cfg, trace=trace)
        values, replay = surface_certificate.replay((p, a.f), (p, b.f), trace.arrays(), 0.15, cfg)
        self.assertEqual(replay["patches"], gen["patches"])
        self.assertAlmostEqual(values.max(), gen["distance_upper_bound"])
        self.assertAlmostEqual(replay["witness"]["distance_m"], gen["witness"]["distance"])
        self.assertEqual(len(values), len(a.f))


@contextmanager
def edited(out, name):
    path = out / name
    previous = path.read_bytes()
    manifest = out / "manifest.json"
    baseline = manifest.read_bytes()
    try:

        def save():
            raw = load_json(manifest)
            raw["sha256"][name] = _hash(path)
            _write_json(manifest, raw)

        yield path, save
    finally:
        path.write_bytes(previous)
        manifest.write_bytes(baseline)


@unittest.skipUnless(SURFACE, "requires surface extras")
class SurfaceFidelityBundleTests(unittest.TestCase):
    def test_solver_attachment_and_integrity(self):
        from eonmesh.cli import main

        source = EXAMPLES / "lumen.obj"
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "mesh"
            quality = bundle.build(EXAMPLES / "remesh-fsi.json", out)
            self.assertEqual(quality, bundle.check(out, reference_surface=source))
            result = fidelity.check(out, source)
            self.assertEqual(set(result["patches"]), {"1", "2", "3"})
            self.assertEqual(result, load_json(out / fidelity.REPORT))
            self.assertGreater(result["measured_m"], 4e-6)
            self.assertLess(result["upper_bound_m"], 5e-6)
            self.assertLessEqual(result["upper_bound_m"] - result["measured_m"], 1e-7)
            self.assertEqual(
                result["patches"]["3"]["to_input"]["root_faces"], quality["interface_faces"]
            )
            self.assertEqual(
                main(["surface-fidelity-check", str(out), "--reference-surface", str(source)]), 0
            )
            self.assertEqual(main(["check", str(out), "--reference-surface", str(source)]), 0)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                fidelity.check(out, EXAMPLES / "branch.obj")

            with edited(out, fidelity.REPORT) as (path, save):
                _write_json(path, {**result, "upper_bound_m": 0.0})
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    fidelity.check(out)
                save()
                with self.assertRaisesRegex(ValueError, "report differs"):
                    bundle.check(out)
            with edited(out, fidelity.PROOF) as (path, save):
                with np.load(path, allow_pickle=False) as store:
                    arrays = dict(store)
                arrays["from_input_3_nodes"][0] = -1
                np.savez(path, **arrays)
                save()
                with self.assertRaisesRegex(ValueError, "tag 3 from_input"):
                    fidelity.check(out)
            with edited(out, fidelity.FINAL) as (path, save):
                mesh = meshio.read(path)
                mesh.cell_data["DistanceUpperBound_m"][0][0] = 0
                mesh.write(path)
                save()
                with self.assertRaisesRegex(ValueError, "map differs from replay"):
                    fidelity.check(out)
                mesh.points[0, 1] += 0.001
                mesh.write(path)
                save()
                with self.assertRaisesRegex(ValueError, "final fluid boundary"):
                    fidelity.check(out)
            with edited(out, fidelity.REFERENCE) as (path, save):
                mesh = meshio.read(path)
                mesh.points[0, 2] += 0.0001
                mesh.write(path)
                save()
                with self.assertRaisesRegex(ValueError, "archived reference"):
                    fidelity.check(out, source)
            with edited(out, "boundaries.vtu") as (path, save):
                mesh = meshio.read(path)
                mesh.points[0, 0] += 1e-6
                mesh.write(path)
                save()
                with self.assertRaisesRegex(ValueError, "inconsistent with tetrahedra"):
                    fidelity.check(out)
            with edited(out, "fluid.msh") as (path, save):
                mesh = meshio.read(path)
                mesh.cell_data["gmsh:physical"][0][0] = 42
                meshio.write(path, mesh, file_format="gmsh22", binary=False)
                save()
                with self.assertRaisesRegex(ValueError, "incorrect gmsh:physical"):
                    fidelity.check(out)
            self.assertEqual(fidelity.check(out), result)

    @unittest.skipUnless(find_spec("skimage") and find_spec("scipy"), "requires wrapper extras")
    def test_distinguish_port_limit_and_source_leak(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            out = root / "mesh"
            spec = root / "recipe.json"
            source = EXAMPLES / "lumen-leak.obj"
            recipe = load_json(EXAMPLES / "wrapped-lumen.json")
            g = recipe["geometry"]
            g["path"] = str(source)
            policy = g["surface_fidelity"]
            # A wall allowance of 70 micrometres cannot justify a port
            # deviation beyond that port's own 60 micrometre threshold.
            policy["tag_limits"]["1"] = 0.060
            _write_json(spec, recipe)
            with self.assertRaisesRegex(ValueError, "surface fidelity tag 1"):
                bundle.build(spec, out)
            self.assertFalse(out.exists())
            policy["tag_limits"] = {"3": 0.070}
            _write_json(spec, recipe)
            bundle.build(spec, out)
            result = fidelity.check(out, source)
            port = result["patches"]["1"]
            wall = result["patches"]["3"]
            self.assertLess(port["upper_bound_m"], 65e-6)
            self.assertGreater(port["measured_m"], 60e-6)
            self.assertEqual(wall["from_input"]["root_faces"], 21)
            self.assertGreater(wall["measured_m"], 66e-6)
            self.assertLess(wall["relative_area_change"], -0.01)
            self.assertGreater(port["relative_area_change"], 0.0005)
            self.assertLess(wall["upper_bound_m"], 67e-6)
            for option, reason in [
                ({"tag_limits": {"66": 1}}, "unknown boundary"),
                ({"tag_area_limits": {"1": 0.0001}}, "tag 1 relative area change"),
                ({"max_area_change": 0.01}, "tag 3 relative area change"),
                ({"distance_bound": {"max_patches": 1}}, "budget"),
            ]:
                with edited(out, "recipe.json") as (path, save):
                    current = load_json(path)
                    current["geometry"]["surface_fidelity"].update(option)
                    _write_json(path, current)
                    save()
                    with self.assertRaisesRegex(ValueError, reason):
                        fidelity.check(out)
