"""Tests for reverse engineering a hollow surface without prior volume data."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import meshio
import numpy as np

from eonmesh import cad, cli

HAS_EXTRAS = all(find_spec(x) for x in ("scipy", "igl", "gmsh"))


def tube(n=24, steps=8):
    # Circular inlet, smaller outlet, wall thickness 1.2 mm. Axis is X.
    x = np.linspace(0, 20, steps + 1)[:, None]
    angle = np.arange(n) * 2 * np.pi / n
    points = []
    quads = []
    for dr in (0.0, 1.2):
        r = 4.5 - x * 0.05 + dr
        points.append(
            np.stack(
                [np.broadcast_to(x, (len(x), n)), r * np.cos(angle), r * np.sin(angle)], axis=-1
            )
        )
    ids = np.arange(2 * (steps + 1) * n).reshape(2, steps + 1, n)

    def band(a, b):
        return np.stack([a, np.roll(a, -1, axis=-1), np.roll(b, -1, axis=-1), b], axis=-1).reshape(
            -1, 4
        )

    for rows in ids:
        quads.append(band(rows[:-1], rows[1:]))
    for end in (0, -1):
        quads.append(band(ids[0, end], ids[1, end]))
    f = np.vstack(quads)[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3)
    return np.vstack(points).reshape(-1, 3), f


class Options(unittest.TestCase):
    def test_cad_optimize_strict(self):
        with self.assertRaisesRegex(ValueError, "boolean"):
            cad.generate(
                dict(
                    type="cad",
                    path="none.brep",
                    size=1,
                    volumes={"10": [1]},
                    surfaces={},
                    optimize_netgen=1,
                ),
                0.001,
                Path("none.brep"),
            )


@unittest.skipUnless(HAS_EXTRAS, "install eonmesh[reverse]")
class WallTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "wall.stl"
        self.p, self.f = tube()
        self.write(self.p, self.f)

    def write(self, p, f):
        meshio.write_points_cells(self.src, p, [("triangle", f)], file_format="stl", binary=True)

    def test_ports_winding_units_order(self):
        from eonmesh.reverse_wall import load_wall, port_order

        report = io.StringIO()
        with contextlib.redirect_stdout(report):
            self.assertEqual(cli.main(["wall-ports", str(self.src)]), 0)
        info = json.loads(report.getvalue())
        self.assertEqual(info["default_port_order"], [1, 2])
        self.assertEqual(len(info["ports"]), 2)
        self.assertAlmostEqual(
            info["ports"][0]["lumen_area_mm2"], 0.5 * 24 * 4.5**2 * np.sin(np.pi / 12), places=4
        )
        self.write(self.p[:, [1, 2, 0]] * 0.001, self.f[:, ::-1])
        p, walls, ports, data = load_wall(self.src, "m")
        self.assertEqual(set(walls), {3, 14})
        self.assertAlmostEqual(data["wall_volume_mm3"], info["wall_volume_mm3"], places=3)
        self.assertEqual(port_order(ports, [2, 1]), [2, 1])
        for order in ([1], [1, 1], [True, 2], [1, 3]):
            with self.assertRaises(ValueError):
                port_order(ports, order)

    def test_open_and_disconnected_input(self):
        from eonmesh.reverse import inspect

        self.write(self.p, self.f[:-1])
        with self.assertRaisesRegex(ValueError, "closed"):
            inspect(self.src)
        self.write(np.vstack([self.p, self.p + 50]), np.vstack([self.f, self.f + len(self.p)]))
        with self.assertRaisesRegex(ValueError, "disconnected"):
            inspect(self.src)

    def test_readonly_and_invalid_controls(self):
        from eonmesh.reverse import reverse

        old = self.src.read_bytes()
        with self.assertRaises(FileExistsError):
            reverse(self.src, self.root)
        dest = self.root / "result"
        for kwargs in (
            dict(patch_size=-1),
            dict(outer_patch_size=True),
            dict(max_error=float("nan")),
            dict(near=(1, 2)),
            dict(near=(5, 1, 1)),
            dict(boundary_layer={"first_height": 0.15, "layers": 0}),
            dict(near=(1, 1, 1), boundary_layer={"first_height": 0.15, "layers": 1}),
            dict(balls=[[0, 0, 0, 1, 8]]),
        ):
            with self.assertRaises(ValueError):
                reverse(self.src, dest, **kwargs)
        self.assertEqual(old, self.src.read_bytes())
        self.assertFalse(dest.exists())

    def test_error_limit_prevents_publication(self):
        from eonmesh.reverse import reverse

        dest = self.root / "rejected"
        stats = dict(stl_to_fit_mm={"max": 0.01}, fit_to_stl_mm={"max": 0.5})
        with (
            patch("eonmesh.reverse._executables", return_value=("mmgs", "python")),
            patch("eonmesh.reverse_cage.parameterize", return_value=(None, None)),
            patch("eonmesh.reverse_fit.reconstruct", return_value=(None, None, stats)),
            patch("eonmesh.reverse._worker") as worker,
        ):
            with self.assertRaisesRegex(ValueError, "bidirectional"):
                reverse(self.src, dest, max_error=0.2)
            worker.assert_not_called()
        self.assertEqual(list(self.root.iterdir()), [self.src])

    def test_projection_seams_and_tessellation(self):
        from eonmesh.reverse_cage import gridquads, reference, refine, relax
        from eonmesh.reverse_fit import layout, reconstruct
        from eonmesh.reverse_stl import repaired_stl
        from eonmesh.reverse_wall import load_wall

        p, walls, ports, _ = load_wall(self.src, "mm")
        (self.root / "export").mkdir()
        for side in (3, 14):
            ref = reference(p, walls[side], ports, side)
            seed, _ = tube(8, 4)
            x = seed.reshape(2, 40, 3)[int(side == 14)]
            a = np.arange(40).reshape(5, 8)
            b = np.roll(a, -1, axis=1)
            q = np.stack((a[:-1], b[:-1], b[1:], a[1:]), axis=-1).reshape(-1, 4)
            if side == 3:
                q = q[:, ::-1]
            g = q[:, [0, 3, 1, 2]].reshape(-1, 2, 2)
            for _ in range(3):
                x, g = refine(x, g)
                x = relax(x, gridquads(g).reshape(-1, 4), ref, 2)
            ctrl, rims, stats = reconstruct(x, g, ref)
            self.assertEqual(stats["patches"], 32)
            self.assertLess(stats["stl_to_fit_mm"]["p95"], 0.1)
            np.savez(self.root / f"wall{side}.npz", ctrl=ctrl, boundary=rims, grid=g)
            ctrl[0, 0, 0] += 1
            with self.assertRaisesRegex(ValueError, "seam"):
                layout(ctrl, g)
        result = repaired_stl(self.root, ports)
        for label in ("fluid", "wall"):
            self.assertGreater(result[label]["volume_mm3"], 0)
            self.assertTrue((self.root / "export" / (label + ".stl")).is_file())

    @unittest.skipUnless(
        os.environ.get("EONMESH_FREECAD_PYTHON") and os.environ.get("EONMESH_MMGS"),
        "needs MMGS and FreeCAD Python",
    )
    def test_step_roundtrip_and_mesh(self):
        from eonmesh.bundle import check
        from eonmesh.reverse import reverse

        dest = self.root / "cad"
        r = reverse(self.src, dest, patch_size=2.5, size=1.2, mesh=True, max_error=0.4)
        self.assertLessEqual(r["cad"]["max_interface_pole_gap_mm"], 1e-7)
        self.assertEqual(check(dest / "mesh"), r["mesh"])
        self.assertTrue(json.loads((dest / "topology.json").read_text())["strict_pass"])
        self.assertEqual(set(r["mesh"]["patches"]), {"1", "2", "3", "11", "12", "13", "14"})

        from eonmesh.reverse_check import check as verify

        self.assertEqual(verify(dest, self.src), r)
        with self.assertRaisesRegex(ValueError, "source STL checksum"):
            verify(dest, dest / "fluid.stl")
        (dest / "fsi.step").write_bytes(b"incomplete")
        with self.assertRaisesRegex(ValueError, "modified"):
            verify(dest)

    def test_workbench_port_upload(self):
        from eonmesh.reverse_gui import _run

        info = _run(self.src.read_bytes(), "mm")
        self.assertEqual(info["default_port_order"], [1, 2])

    def test_local_patch_metric(self):
        import subprocess

        from eonmesh.reverse_cage import reference, remesh
        from eonmesh.reverse_wall import load_wall

        p, walls, ports, _ = load_wall(self.src, "mm")
        ref = reference(p, walls[3], ports, 3)
        with patch(
            "eonmesh.reverse_cage.subprocess.run",
            return_value=subprocess.CompletedProcess([], 1, b"", b"test failure"),
        ):
            with self.assertRaisesRegex(ValueError, "MMGS failed"):
                remesh(ref, self.root, "unused", 3.0, [(0, 0, 0, 5.0, 1.0)])
        sizes = np.loadtxt(self.root / "wall.sol", skiprows=5, max_rows=len(np.unique(walls[3])))
        self.assertAlmostEqual(sizes.min(), 1.0)
        self.assertAlmostEqual(sizes.max(), 4.5)

    @unittest.skipUnless(
        os.environ.get("EONMESH_FREECAD_PYTHON")
        and os.environ.get("EONMESH_MMGS")
        and find_spec("streamlit")
        and find_spec("plotly"),
        "requires workbench and external CAD tools",
    )
    def test_workbench_reverse_build(self):
        from streamlit.testing.v1 import AppTest

        script = Path(__file__).resolve().parents[1] / "eonmesh/gui.py"
        app = AppTest.from_file(str(script), default_timeout=180).run()
        app.sidebar.toggle(key="reverse-mode").set_value(True).run()
        if not hasattr(app.get("file_uploader")[0], "upload"):
            self.skipTest("Streamlit version lacks upload simulation")
        app.get("file_uploader")[0].upload("tube.stl", self.src.read_bytes()).run()
        self.assertFalse(list(app.exception) + list(app.error))
        self.assertEqual(len(app.table), 1)
        for item, value in zip(app.number_input, [2.5, 2.5, 0.4, 1.2]):
            item.set_value(value)
        app.checkbox(key="reverse-layered").check().run()
        app.button[0].click().run()
        self.assertFalse(list(app.exception) + list(app.error))
        self.assertEqual(len(app.table[-1].value), 2)
        self.assertEqual(len(app.get("plotly_chart")), 1)
        self.assertEqual(len(app.get("download_button")), 1)
        app.checkbox(key="reverse-patches").check().run()
        app.radio(key="layer-patch-0-mode").set_value("沿壁测地距离").run()
        app.checkbox(key="reverse-virtual").check()
        app.checkbox(key="reverse-auto").check().run()
        self.assertFalse(app.get("download_button"))
        app.number_input(key="layer-patch-0-X").set_value(10.0)
        app.number_input(key="layer-patch-0-Y").set_value(4.0)
        app.number_input(key="layer-patch-0-r").set_value(2.5)
        app.number_input(key="layer-patch-0-n").set_value(3)
        app.button[0].click().run()
        self.assertFalse(list(app.exception) + list(app.error))
        self.assertEqual(len(app.table[-1].value), 3)
        self.assertEqual(len(app.get("plotly_chart")), 1)
        app.number_input[0].set_value(2.8).run()
        self.assertFalse(app.get("download_button"))
