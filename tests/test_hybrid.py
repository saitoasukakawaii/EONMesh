"""用独立的面关联枚举、棱台体积和畸变棱柱检验混合网格。"""

import hashlib
import json
import math
import tempfile
import unittest
from collections import defaultdict
from importlib.util import find_spec
from itertools import combinations
from pathlib import Path

import meshio
import numpy as np

from eonmesh import bundle, hybrid

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "hybrid.json"


class HybridTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.out = self.folder / "run"
        self.recipe = self.folder / "cfg.json"
        self.cfg = json.loads(EXAMPLE.read_text())
        self.g = self.cfg["geometry"]
        self.g.update(sectors=8, axial_size=3, radial_layers=3, prism_layers=2)

    def build(self):
        self.recipe.write_text(json.dumps(self.cfg))
        return hybrid.build(self.recipe, self.out)

    def assert_topology(self):
        # 枚举每一个体单元的拓扑面，外表面只出现一次，域内或域间共享面出现两次。
        volume = meshio.read(self.out / "volume.vtu")
        surface = meshio.read(self.out / "boundaries.vtu")
        uses = defaultdict(list)
        for block, labels in zip(volume.cells, volume.cell_data["RegionID"]):
            for cell, label in zip(block.data.tolist(), labels):
                if block.type == "tetra":
                    faces = combinations(cell, 3)
                else:
                    a, b, c, d, e, f = cell
                    faces = ((a, b, c), (d, e, f), (a, b, e, d), (a, c, f, d), (b, c, f, e))
                for face in faces:
                    uses[tuple(sorted(face))].append((block.type, int(label)))
        self.assertTrue(all(len(u) <= 2 for u in uses.values()))
        self.assertTrue(any({kind for kind, _ in u} == {"tetra", "wedge"} for u in uses.values()))
        ids = surface.point_data["VolumeNodeID"] - 1
        np.testing.assert_array_equal(volume.points[ids], surface.points)
        for block, tags, second in zip(
            surface.cells, surface.cell_data["BoundaryID"], surface.cell_data["OtherSideID"]
        ):
            for face, tag, other in zip(ids[block.data], tags, second):
                incident = uses.pop(tuple(sorted(face)))
                if other == 13:
                    self.assertEqual(tag, 3)
                    self.assertEqual(sorted(label for _, label in incident), [10, 20])
                else:
                    self.assertEqual(len(incident), 1)
                    self.assertEqual(incident[0][1], 10 if tag < 10 else 20)
        for incident in uses.values():
            self.assertEqual(len(incident), 2)
            self.assertEqual(incident[0][1], incident[1][1])

    def test_fsi_volume_and_topology(self):
        report = self.build()
        self.assertEqual(hybrid.check(self.out), report)
        self.assertEqual(report["mode"], "fsi")
        self.assertEqual(report["interface_faces"], 64)
        self.assertEqual(report["wedges"], 256)
        self.assertEqual(report["tetrahedra"], 96)
        self.assertEqual(report["exterior_quads"], 64)
        self.assertGreater(report["min_wedge_jacobian_m3"], 0)
        self.assert_topology()
        companion = bundle.check(self.out / "tet4")
        self.assertEqual(companion["tetrahedra"], 96 + 3 * 256)
        self.assertEqual(companion["interface_faces"], report["interface_faces"])
        self.assertFalse((self.out / "eonsim.json").exists())

        def exact(radii):
            # 两个内接正八棱台各长 6 mm。
            return (
                8
                * math.sin(math.pi / 4)
                * 1e-9
                * sum(a * a + a * b + b * b for a, b in zip(radii, radii[1:]))
            )

        fluid = exact([5.0, 3.5, 4.2])
        total = exact([5.8, 4.5, 5.1])
        np.testing.assert_allclose(report["regions"]["10"]["volume_m3"], fluid, rtol=1e-13)
        np.testing.assert_allclose(report["regions"]["20"]["volume_m3"], total - fluid, rtol=1e-13)

    def test_cfd_and_radial_growth(self):
        del self.g["wall_layers"]
        for station in self.g["stations"]:
            del station["thickness"]
        report = self.build()
        self.assertEqual(report["mode"], "cfd")
        self.assertEqual(report["interface_faces"], 0)
        self.assertEqual(report["wedges"], 128)
        self.assert_topology()
        volume = meshio.read(self.out / "volume.vtu")
        wedges = volume.cells_dict["wedge"]
        pairs = volume.points[wedges[:, (0, 3)]]
        # 挤出边沿半径方向，沿轴向坐标不变，两个棱柱层宽度比为 1.25。
        np.testing.assert_array_equal(pairs[:, 0, 0], pairs[:, 1, 0])
        inlet = pairs[pairs[:, 0, 0] == 0]
        widths = np.linalg.norm(inlet[:, 0] - inlet[:, 1], axis=1)
        self.assertAlmostEqual(widths.min(), 0.005 / (1 + 1.25 + 1.25**2))
        self.assertAlmostEqual(widths.max() / widths.min(), 1.25)
        self.assertAlmostEqual(report["first_layer_radial_m"]["max"], widths.min())
        self.assertAlmostEqual(report["first_layer_radial_m"]["min"], widths.min() * 3.5 / 5)

    @unittest.skipUnless(find_spec("gmsh"), "需安装 eonmesh[cad]")
    def test_example_against_gmsh(self):
        import gmsh

        hybrid.build(EXAMPLE, self.out)
        mesh = meshio.read(self.out / "volume.vtu")
        if gmsh.isInitialized():
            self.skipTest("保留已打开的 Gmsh 会话")
        gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.open(str(self.out / "hybrid.msh"))
            for kind, block in ((4, 0), (6, 1)):
                ids, _ = gmsh.model.mesh.getElementsByType(kind)
                order = ids.argsort()
                jac = gmsh.model.mesh.getElementQualities(ids, "minDetJac")
                volumes = gmsh.model.mesh.getElementQualities(ids, "volume")
                # Gmsh 的参考棱柱挤出坐标范围为 [-1,1]，本模块为 [0,1]。
                np.testing.assert_allclose(
                    jac[order] * (2 if kind == 6 else 1),
                    mesh.cell_data["MinJacobian_m3"][block],
                    rtol=1e-12,
                    atol=0,
                )
                np.testing.assert_allclose(
                    volumes[order], mesh.cell_data["Volume_m3"][block], rtol=1e-12, atol=0
                )
        finally:
            gmsh.finalize()

    def test_interior_inversion_despite_positive_endpoints(self):
        # 此单元 det J(t)=(1-3t)(1-2t)，两端为正，内部负值。
        points = np.array(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [-2, 0, 1], [0, -1, 1]], dtype=float
        )
        with self.assertRaisesRegex(ValueError, "Wedge6"):
            hybrid._wedge_metrics(points, np.arange(6).reshape(1, 6))

    def test_reject_invalid_or_existing(self):
        for invalid in (0, True, -1, 1.5, 3, 6):
            self.g["prism_layers"] = invalid
            with self.assertRaisesRegex(ValueError, "prism_layers"):
                self.build()
            self.assertFalse(self.out.exists())
        self.g["prism_layers"] = 1
        self.cfg["quality"] = {"min_mean_ratio": 1}
        with self.assertRaises(ValueError):
            self.build()
        self.assertFalse(self.out.exists())
        self.out.mkdir()
        with self.assertRaises(FileExistsError):
            self.build()

    def test_tamper_and_rehash(self):
        self.build()
        path = self.out / "volume.vtu"
        volume = meshio.read(path)
        wedge = volume.cells[1].data
        wedge[0, :2] = wedge[0, 1::-1]
        meshio.write(path, volume)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            hybrid.check(self.out)
        file = self.out / "hybrid.json"
        manifest = json.loads(file.read_text())
        manifest["sha256"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        file.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "wedge"):
            hybrid.check(self.out)
