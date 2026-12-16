"""Direct Tet4 input, layer reconstruction, and scoped optimization regression tests."""

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

from eonmesh import direct, repair
from eonmesh.bundle import _hash, _read, build, check
from eonmesh.config import load_json
from eonmesh.domains import label_faces
from eonmesh.quality import analyze
from eonmesh.topology import audit_bundle
from eonmesh.tube import generate


def geometry():
    return dict(
        type="tube",
        algorithm="delaunay",
        size=1.1,
        sectors=12,
        axial_size=1.0,
        stations=[
            dict(x=-2, radius=2.0, thickness=0.55),
            dict(x=1, radius=1.8, thickness=0.5),
            dict(x=4, radius=2.1, thickness=0.48),
        ],
        boundary_layer=dict(layers=2, first_height=0.13, growth=1.25),
    )


class RecipeTests(unittest.TestCase):
    def test_reject_invalid_surface_before_gmsh(self):
        for overrides in (
            dict(algorithm="auto"),
            dict(radial_layers=20),
            dict(size=False),
            dict(boundary_layer=dict(layers=1, thickness=1.8)),
            dict(boundary_layer=dict(layers=True, thickness=0.1)),
            dict(boundary_layer=dict(layers=2, growth=0.5, thickness=0.2)),
            dict(boundary_layer=dict(layers=2, thickness=0.25, first_height=0.12)),
        ):
            with self.subTest(overrides), self.assertRaises(ValueError):
                generate({**geometry(), **overrides}, 0.001)

    def test_reject_invalid_selectors(self):
        for config in (
            dict(rings=1),
            dict(boundaries=[]),
            dict(boundaries=[1, 1]),
            dict(boundaries=[1], rings=0),
            dict(regions=[True]),
            dict(regions=[10.0]),
        ):
            with self.subTest(config), self.assertRaises(ValueError):
                repair.settings(config)

    def test_selective_repair_and_out_of_scope_change(self):
        # Two disjoint stars have the same defect. Only the target can move.
        p = np.array(
            [
                [0.0, 0, 0],
                [1.0, 0, 0],
                [0.5, np.sqrt(3) / 2, 0],
                [0.5, np.sqrt(3) / 6, np.sqrt(2 / 3)],
                [0.46, 0.17, 0.03],
            ]
        )
        t = np.array([[4, 1, 2, 3], [0, 4, 2, 3], [0, 1, 4, 3], [0, 1, 2, 4]])
        x, c = np.vstack([p, p + 2]), np.vstack([t, t + 5])
        r = np.repeat([10, 20], 4)
        a = analyze(x, c, r)
        tags = np.where(r[a.owners] == 10, 1, 14)
        for domain, boundary, free in ((10, 1, 4), (20, 14, 9)):
            cfg = dict(regions=[domain], boundaries=[boundary], rings=1, target=0.9)
            q, b, receipt = repair.relocate(x, c, r, None, cfg, tags=tags)
            np.testing.assert_array_equal(np.flatnonzero((q != x).any(axis=1)), [free])
            self.assertGreater(b.mean_ratio[r == domain].min(), a.mean_ratio[r == domain].min())
            self.assertEqual(receipt["locked_nodes"], 9)
            q[13 - free, 0] += 1e-5
            with self.assertRaisesRegex(ValueError, "locked"):
                repair.verify_geometry(x, q, c, r, None, cfg, tags=tags)
        for cfg in (dict(regions=[99]), dict(boundaries=[3]), dict(regions=[10], boundaries=[14])):
            with self.assertRaises(ValueError):
                repair.relocate(x, c, r, None, cfg, tags=tags)

    def test_interface_seeds_respect_material_side(self):
        geom = geometry()
        for key in ("boundary_layer", "algorithm", "size"):
            del geom[key]
        p, t, r, b = generate(dict(**geom, radial_layers=3, wall_layers=2), 0.001)
        a = analyze(p, t, r)
        tags = label_faces(a, b)
        for surface, region in ((3, 10), (13, 20)):
            cfg = repair.settings(dict(boundaries=[surface], rings=1))
            fixed = repair._fixed(p, t, r, None, a, tags, cfg)
            free = np.setdiff1d(np.arange(len(p)), fixed)
            self.assertTrue(len(free))
            self.assertFalse(np.isin(free, a.faces).any())
            self.assertFalse(np.isin(free, t[r != region]).any())
            with self.assertRaisesRegex(ValueError, "outside"):
                repair.relocate(
                    p, t, r, None, dict(regions=[30 - region], boundaries=[surface]), tags=tags
                )


@unittest.skipUnless(find_spec("gmsh") and find_spec("scipy"), "install eonmesh[direct]")
class DirectTests(unittest.TestCase):
    def test_cad_distance_field_is_confined_to_fluid(self):
        from eonmesh.cad import generate as cad_generate

        examples = Path(__file__).resolve().parents[1] / "examples"
        cfg = load_json(examples / "cad-near-wall-fsi.json")["geometry"]
        path = examples / cfg["path"]
        coarse = dict(cfg)
        del coarse["near_wall"]
        data = []
        for recipe in (coarse, cfg):
            p, t, r, b = cad_generate(recipe, 0.001, path)
            a = analyze(p, t, r)
            tags = label_faces(a, b)
            centre = p[t].mean(axis=1)
            near = (r == 10) & (np.linalg.norm(centre[:, 1:], axis=1) > 0.00145)
            data.append((np.median(a.volumes[near]), np.count_nonzero(tags == 3)))
        self.assertLess(data[1][0], data[0][0])
        self.assertEqual(data[1][1], data[0][1])
        with self.assertRaisesRegex(ValueError, "interface CAD"):
            cad_generate(dict(cfg, near_wall=dict(cfg["near_wall"], surfaces=[4])), 0.001, path)
        with self.assertRaisesRegex(ValueError, "delaunay"):
            cad_generate(dict(cfg, algorithm="frontal"), 0.001, path)

    def test_direct_fsi_both_algorithms_and_layer_tampering(self):
        import gmsh

        for algorithm, code in (("delaunay", 1), ("frontal", 4)):
            with self.subTest(algorithm), tempfile.TemporaryDirectory() as tmp:
                src = Path(tmp) / "config.json"
                out = Path(tmp) / "result"
                geom = dict(geometry(), algorithm=algorithm, surface_slip=dict(surfaces=[1]))
                cfg = dict(
                    version=1,
                    units="mm",
                    geometry=geom,
                    repair=dict(regions=[10], boundaries=[1], rings=2, target=0.8, max_moves=25),
                )
                src.write_text(json.dumps(cfg))
                calls = []
                real = gmsh.model.mesh.generate

                def observe(dim):
                    calls.append((dim, gmsh.option.getNumber("Mesh.Algorithm3D")))
                    self.assertEqual(len(gmsh.model.mesh.getElements(3)[0]), 0)
                    return real(dim)

                with (
                    patch("eonmesh.tube.generate", side_effect=AssertionError("legacy tube")),
                    patch("eonmesh.tube._extrude", side_effect=AssertionError("sweep")),
                    patch("eonmesh.adapt.remesh", side_effect=AssertionError("remesh")),
                    patch.object(gmsh.model.mesh, "generate", side_effect=observe),
                ):
                    report = build(src, out)
                self.assertEqual(calls, [(3, code)])
                self.assertEqual(report, check(out))
                self.assertTrue(audit_bundle(out)["strict_pass"])
                self.assertEqual(report["interface_nodes"], 7 * 12)
                self.assertEqual(report["interface_faces"], 6 * 12 * 2)
                self.assertEqual(set(report["patches"]), {"1", "2", "3", "11", "12", "13", "14"})
                self.assertFalse((out / "prisms.json").exists())
                mesh = _read(out / "volume.vtu")
                self.assertEqual([b.type for b in mesh.cells], ["tetra"])
                layer = mesh.cell_data["LayerID"][0]
                self.assertEqual(set(layer), {-1, 0, 1, 2})
                receipt = load_json(out / "direct.json")
                np.testing.assert_allclose(
                    receipt["radial_fluid_thickness_m"], [0.00013, 0.0001625]
                )
                self.assertEqual(receipt["gmsh_algorithm3d"], code)
                # The hash is recomputed: offline validation must detect incorrect evidence.
                receipt["radial_fluid_thickness_m"][0] *= 1.1
                (out / "direct.json").write_text(json.dumps(receipt))
                manifest = load_json(out / "manifest.json")
                manifest["sha256"]["direct.json"] = _hash(out / "direct.json")
                (out / "manifest.json").write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, "layer report"):
                    check(out)

    def test_cfd_without_layers_and_host_options_restored(self):
        import gmsh

        geom = geometry()
        del geom["boundary_layer"]
        for row in geom["stations"]:
            del row["thickness"]
        owned = not gmsh.isInitialized()
        if owned:
            gmsh.initialize(readConfigFiles=False, interruptible=False)
        try:
            before = gmsh.model.getCurrent()
            old = gmsh.option.getNumber("Mesh.Algorithm3D")
            geom["algorithm"] = "frontal" if old == 1 else "delaunay"
            p, t, r, b, layers = direct.generate(geom, 0.01)
            self.assertEqual(gmsh.option.getNumber("Mesh.Algorithm3D"), old)
            self.assertEqual(gmsh.model.getCurrent(), before)
            self.assertEqual(set(layers), {0})
            self.assertEqual(set(b.values()), {1, 2, 3})
            a = analyze(p, t, r)
            direct.audit(geom, 0.01, p, t, r, layers, a, label_faces(a, b))
        finally:
            if owned:
                gmsh.finalize()

    def test_solid_only_and_fixed_rings(self):
        geom = dict(geometry(), wall_layers=2, boundary_layer=dict(thickness=0.28, layers=2))
        p, t, r, b, layers = direct.generate(geom, 0.001)
        a = analyze(p, t, r)
        tags = label_faces(a, b)
        q, _, _ = repair.relocate(
            p,
            t,
            r,
            repair._partitions(None, layers),
            dict(regions=[20], target=0.95, max_moves=40),
            tags=tags,
        )
        np.testing.assert_array_equal(p[t[r == 10]], q[t[r == 10]])
        direct.audit(geom, 0.001, q, t, r, layers, a, tags)
        moved = q.copy()
        moved[a.faces[a.neighbors >= 0][0, 0], 1] += 1e-7
        with self.assertRaisesRegex(ValueError, "layer nodes"):
            direct.audit(geom, 0.001, moved, t, r, layers, a, tags)
        swapped = layers.copy()
        swapped[layers == 1], swapped[layers == 2] = 2, 1
        with self.assertRaises(ValueError):
            direct.audit(geom, 0.001, p, t, r, swapped, a, tags)
        with self.assertRaisesRegex(ValueError, "port"):
            direct.port_nodes(p, t, layers, a, tags, [3])
