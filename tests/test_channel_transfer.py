"""Independent histories through remeshing, layer count changes and continuation."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import meshio
import numpy as np

from eonmesh import (
    ale_motion,
    ale_regrid,
    channel_transfer,
    conservative_projection,
    conservative_remap,
    image_tet,
    layer_cycle,
    layer_insertion,
    p1_projection,
    projection_audit,
)
from eonmesh.bundle_io import _hash, _write_json
from eonmesh.partition import _load
from eonmesh.prolong import _domain
from eonmesh.schema import load_json
from examples import dual_regrid
from tests.test_dual_lumen import two_channels

HERE = Path(__file__).resolve().parents[1] / "examples"
SURFACE = find_spec("scipy") and find_spec("igl")


class ChannelTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_global_sum_cannot_mask_opposite_mass_errors(self):
        groups = np.array([1, 2])
        v = np.array([1.0, 2.0])
        initial = channel_transfer.mass_reference(groups, v, np.array([1.0, -0.5]))
        with self.assertRaisesRegex(ValueError, "component 1"):
            channel_transfer.mass_errors(initial, groups, v, np.array([0.9, -0.45]))
        t = np.arange(8).reshape(2, 4)
        before = channel_transfer.inventory(t, groups, v, np.repeat([1.0, -0.5], 4), None)
        after = channel_transfer.inventory(t, groups, v, np.repeat([0.9, -0.45], 4), None)
        with self.assertRaisesRegex(ValueError, "p1 integral"):
            channel_transfer.check_inventory(before, after)

    @unittest.skipUnless(find_spec("scipy"), "requires SciPy")
    def test_normalize_by_channel_even_when_integrals_agree(self):
        tet = np.eye(4)[:, 1:]
        p = np.vstack((tet, tet + [2, 0, 0]))
        t = np.arange(8).reshape(2, 4)
        labels = np.array([1, 2])
        values = np.repeat([1e8, 1e-12], 4)
        forged = values.copy()
        forged[4] += 1e-13
        forged[5] -= 1e-13
        np.testing.assert_allclose(forged[t].mean(axis=1), values[t].mean(axis=1), rtol=1e-15)
        with self.assertRaisesRegex(ValueError, "weak residual"):
            projection_audit.audit(p, t, p, t, values, forged, channels=(labels, labels))

    @unittest.skipUnless(find_spec("scipy"), "requires SciPy")
    def test_rbf_keeps_each_lumen_independent_and_all_controls_exact(self):
        p, t, r, a, _, _ = _load(two_channels(self.root))
        boundary = np.unique(a.faces)
        flow = np.unique(t[r == 10])
        free = np.setdiff1d(flow, boundary)
        first = p[:, 1] < 0.00175
        moved = np.intersect1d(boundary, flow[first[flow]])
        shift = np.zeros((1, len(moved), 3))
        shift[0, :, 2] = 2e-5
        coords, u, *_ = next(ale_motion.frames(p, t, r, moved, shift, method="rbf"))
        self.assertTrue((~first[free]).any())
        np.testing.assert_array_equal(u[flow[~first[flow]]], 0.0)
        np.testing.assert_allclose(u[flow[first[flow]], 2], 2e-5, rtol=1e-12)
        np.testing.assert_array_equal(coords[boundary], p[boundary] + u[boundary])

    @unittest.skipUnless(SURFACE and find_spec("tetgen"), "requires TetGen, SciPy and libigl")
    def test_real_regrid_conserves_opposite_histories_after_inlet_order_reversal(self):
        start, dest = self.root / "inputs", self.root / "output"
        dual_regrid.make(start)
        src, move = start / "initial/mesh", start / "motion.npz"
        cfg = load_json(HERE / "dual-regrid.json")
        p, t, r, _, tags, _ = _load(src)
        with np.load(move) as data, self.assertRaisesRegex(ValueError, "explicit fluid_components"):
            next(ale_regrid.frames(p, t, r, tags, config=cfg, **dict(data)))
        with patch("eonmesh.p1_projection.build_map", wraps=conservative_remap.build_map) as search:
            with patch("eonmesh.conservative_remap.build_map", side_effect=AssertionError):
                result = ale_regrid.export(src, move, cfg, dest)
            self.assertEqual(search.call_count, 1)
        self.assertEqual(result, ale_regrid.verify(src, move, dest))
        row = result["frames"][0]
        self.assertEqual(row["remeshes"], 1)
        remesh = row["segments"][0]["remesh"]
        self.assertEqual(remesh["method"], "tetgen")
        self.assertLess(max(map(abs, remesh["volume_jump_m3"].values())), 1e-21)
        for segment in row["segments"]:
            self.assertGreater(segment["swept_contact"]["triangles"], 0)
            self.assertLess(segment["volume_balance"]["max_scaled_cell_error"], 1e-12)
            groups = segment["volume_balance"]["groups"]
            self.assertEqual(set(groups), {"0", "1", "2"})
            for lumen in ("1", "2"):
                self.assertLess(groups[lumen]["scaled_error"], 1e-12)
                self.assertEqual(set(groups[lumen]["patches_m3"]), {"1", "2", "3"})
        self.assertNotEqual(remesh["after"], remesh["before"])
        for order in ("p0", "p1"):
            errors = remesh[order]["regional_integral_relative_error"]
            self.assertEqual(set(errors), {"1", "2", "20"})
            self.assertLess(max(errors.values()), 1e-10)
        for key, sign, mass in (("1", 1, 1.8), ("2", -1, 5.4)):
            for phase in ("before", "after"):
                block = remesh["components"][phase][key]
                self.assertAlmostEqual(block["p1_integral"][0] * 1e9, sign * 0.255, places=11)
                self.assertAlmostEqual(block["p0_integral"][0] * 1e9, mass, places=10)
            self.assertAlmostEqual(row["components"][key]["p0_integral"][0] * 1e9, mass)
        p, t, r, a, tags, _ = _load(dest / "mesh")
        pos = channel_transfer.identify(p, t, r, a, tags, 2)
        mesh = meshio.read(dest / row["file"])
        ids = mesh.cell_data["Component"][0]
        np.testing.assert_array_equal(ids, np.where(pos > 0, 3 - pos, 0))
        np.testing.assert_array_equal(mesh.cell_data["RegionID"][0], r)
        with np.load(dest / "state.npz") as z:
            data = dict(z)
        hold = self.root / "hold.npz"
        nodes = data["boundary_nodes"]
        np.savez(hold, node_ids=nodes, displacement_m=np.zeros((1, len(nodes), 3)))
        follow = self.root / "follow"
        saved = ale_regrid.export(dest, hold, cfg, follow)
        self.assertEqual(saved, ale_regrid.verify(dest, hold, follow))
        self.assertEqual(saved["frames"][0]["components"], row["components"])
        original = data["boundary_channels"].copy()
        data["boundary_channels"][np.flatnonzero(data["boundary_channels"] == 1)[0]] = 2
        np.savez_compressed(dest / "state.npz", **data)
        result["state_sha256"] = _hash(dest / "state.npz")
        _write_json(dest / "motion.json", result)
        with self.assertRaisesRegex(ValueError, "trace"):
            ale_regrid.export(dest, hold, cfg, self.root / "broken")
        self.assertFalse((self.root / "broken").exists())
        # Even a consistent permutation of both channels must agree with the VTU.
        data["boundary_channels"] = np.where(original > 0, 3 - original, 0)
        np.savez_compressed(dest / "state.npz", **data)
        result["state_sha256"] = _hash(dest / "state.npz")
        _write_json(dest / "motion.json", result)
        with self.assertRaisesRegex(ValueError, "terminal frame"):
            ale_regrid.export(dest, hold, cfg, self.root / "swapped")

    @unittest.skipUnless(SURFACE, "requires SciPy and libigl")
    def test_dynamic_layers_transport_separate_histories(self):
        src = two_channels(self.root)
        one, two = self.root / "one", self.root / "two"
        layer_insertion.export(src, dict(boundary_layer=dict(layers=1, thickness=0.00004)), one)
        p, t, r, *_ = _load(one)
        field = np.column_stack((p * 1e3, np.sin(1e4 * p[:, 1])))
        rho = np.where(r == 20, 0, np.where(p[t, 1].mean(axis=1) < 0.00175, 1, 3))
        cfg = dict(target_first_m=0.00004, min_layers=1, max_layers=4, method="rbf")
        change, hold = self.root / "change.npz", self.root / "hold.npz"
        np.savez(change, thickness_m=[0.00008], nodal=field, cell_density=rho)
        log = layer_cycle.export(one, change, cfg, two)
        self.assertEqual(layer_cycle.verify(one, change, two), log)
        row = log["frames"][0]
        self.assertEqual((row["before"], row["after"]), (1, 2))
        self.assertLess(max(row["component_mass_error"].values()), 1e-10)
        event = row["transfer"]["components"]
        for k in ("1", "2"):
            for name in ("p1_integral", "p0_integral"):
                np.testing.assert_allclose(
                    event["before"][k][name], event["after"][k][name], rtol=1e-10
                )
        np.savez(hold, thickness_m=[0.00008])
        third = layer_cycle.export(two, hold, cfg, self.root / "three")
        self.assertEqual(third["frames"][0]["components"], row["components"])
        with np.load(two / "state.npz") as z:
            data = dict(z)
        data["nodal"][0, 0] += 3
        np.savez_compressed(two / "state.npz", **data)
        log["state_sha256"] = _hash(two / "state.npz")
        _write_json(two / "cycle.json", log)
        with self.assertRaisesRegex(ValueError, "terminal frame"):
            layer_cycle.export(two, hold, cfg, self.root / "bad-state")

    @unittest.skipUnless(SURFACE, "requires SciPy and libigl")
    def test_static_transfer_evidence_separates_regions_and_components(self):
        image = self.root / "input.npz"
        np.savez(image, **dual_regrid.image((3, 5, 1)))
        cfg = load_json(HERE / "image-dual.json")
        image_tet.export(image, dict(cfg, iterations=0), self.root / "image")
        src = self.root / "image/mesh"
        p, t, r, *_ = _load(src)
        x, cells, _, _ = _domain(_load(src), "fluid")
        levels = np.where(x[:, 1] < np.median(x[:, 1]), 1e8, 1e-12)
        field = self.root / "flow.vtu"
        meshio.write_points_cells(
            field,
            x,
            [("tetra", cells)],
            point_data={"u": levels},
            cell_data={"u": [levels[cells].mean(axis=1)]},
        )
        for degree in (0, 1):
            folder = self.root / f"degree-{degree}"
            args = (src, src, field, folder, dict(degree=degree))
            receipt = conservative_projection.export(*args, domain="fluid")
            audit = projection_audit.verify_export(*args, domain="fluid")
            self.assertEqual(set(receipt["channels"]), {"1", "2"})
            for k, expected in (("1", 1e8), ("2", 1e-12)):
                self.assertAlmostEqual(
                    audit["channels"][k]["component_amplitude"][0] / expected, 1.0
                )
        for api, field, archive, name, label, physical in (
            (
                p1_projection,
                p,
                "cross_mass.npz",
                "projection.json",
                "component_labels",
                "material_labels",
            ),
            (
                conservative_remap,
                r,
                "overlap.npz",
                "remap.json",
                "target_component",
                "target_region",
            ),
        ):
            with self.subTest(api=api.__name__):
                dest = self.root / api.__name__
                path = self.root / "field.npy"
                np.save(path, field)
                row = api.export(src, src, path, dest)
                api.verify(src, src, path, dest)
                np.testing.assert_allclose(np.load(dest / "field.npy"), field, atol=1e-14)
                self.assertEqual(set(row["regional_integral_relative_error"]), {"1", "2", "20"})
                with np.load(dest / archive) as z:
                    evidence = dict(z)
                self.assertEqual(set(evidence[label]), {0, 1, 2})
                self.assertEqual(set(evidence[physical]), {10, 20})
                evidence[label][evidence[label] == 1] = 2
                np.savez_compressed(dest / archive, **evidence)
                row["sha256"][archive] = _hash(dest / archive)
                _write_json(dest / name, row)
                with self.assertRaisesRegex(ValueError, "labels|identities"):
                    api.verify(src, src, path, dest)
