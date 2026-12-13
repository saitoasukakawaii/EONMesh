"""Independent area/volume identities and face-connected flow paths."""

import json
import unittest
from importlib.util import find_spec
from itertools import combinations
from pathlib import Path

import numpy as np

from eonmesh.dissection import generate
from eonmesh.domains import interface_pairs, label_faces, split
from eonmesh.quality import analyze

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "dissection.json"


def _volumes(cfg, points):
    """Integrate the inscribed polygons directly, without using any element IDs."""
    radius, length = cfg["radius"], cfg["length"]
    cap = cfg["proximal_cap"] + cfg["distal_cap"]
    t = cfg["flap_thickness"]
    section = points[points[:, 0] == 0, 1:]
    ring = section[np.isclose(np.linalg.norm(section, axis=1), radius, atol=1e-11, rtol=0)]

    def area(vertices):
        y, z = vertices[np.argsort(np.arctan2(vertices[:, 1], vertices[:, 0]))].T
        return abs(y @ np.roll(z, -1) - z @ np.roll(y, -1)) / 2

    total = area(ring)
    tl = area(ring[ring[:, 0] <= cfg["flap_offset"] - t / 2 + 1e-11])
    fl = area(ring[ring[:, 0] >= cfg["flap_offset"] + t / 2 - 1e-11])
    shell = total * ((1 + cfg["wall_thickness"] / radius) ** 2 - 1)
    holes = sum(t * f["width"] * (f["x_end"] - f["x_start"]) for f in cfg["tears"])
    return [
        tl * length,
        fl * (length - cap),
        (total - tl - fl) * length - holes,
        shell * length + fl * cap,
        holes,
    ]


def _neighbors(cells):
    """Edges of the cell graph from shared triangles, excluding point or edge contact."""
    faces = {}
    for i, tet in enumerate(np.sort(cells, axis=1).tolist()):
        for face in combinations(tet, 3):
            if face in faces:
                yield faces.pop(face), i, face
            else:
                faces[face] = i


@unittest.skipUnless(find_spec("scipy"), "install eonmesh[dissection]")
class DissectionTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads(EXAMPLE.read_text(encoding="utf-8"))["geometry"]

    def test_example_interface_and_material_volumes(self):
        p, t, r, b, anatomy = generate(self.cfg, 0.001)
        q = analyze(p, t, r, min_mean_ratio=0.05)
        self.assertEqual(set(b.values()), {1, 2, 100, 11, 12, 14})
        np.testing.assert_array_equal(r, np.where(np.isin(anatomy, [1, 2, 5]), 10, 20))
        fluid, solid = split(p, t, r, q, label_faces(q, b))
        pairs = interface_pairs(fluid, solid)
        self.assertEqual(len(pairs), len(np.unique(q.faces[q.neighbors >= 0])))
        a, u, v, w = (p * 1000)[t.T]
        det = np.linalg.det(np.stack((u - a, v - a, w - a), axis=1))
        self.assertTrue(np.all(det > 0))
        measured = np.bincount(anatomy, weights=det / 6)[1:]
        expected = _volumes(self.cfg, p * 1000)
        np.testing.assert_allclose(measured, expected, rtol=1e-11)
        self.assertAlmostEqual(measured[-1], 72.0)

    def test_each_tear_links_both_lumens_through_faces(self):
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        # Distinct widths, lateral offsets and axial edges off the nominal grid.
        cfg = dict(
            self.cfg,
            length=22,
            tears=[
                {"x_start": 3.5, "x_end": 7, "width": 3, "z_center": -1.5},
                {"x_start": 14, "x_end": 18.5, "width": 4, "z_center": 1},
            ],
        )
        p, t, r, b, ids = generate(cfg, 1)
        q = analyze(p, t, r)
        np.testing.assert_allclose(np.bincount(ids, weights=q.volumes)[1:], _volumes(cfg, p))
        t = t[r == 10]
        ids = ids[r == 10]
        edges = list(_neighbors(t))
        row, col, faces = map(np.array, zip(*edges))
        graph = coo_matrix((np.ones(len(row)), (row, col)), shape=(len(t), len(t))).tocsr()

        def components(mask):
            return connected_components(graph[mask][:, mask], directed=False, return_labels=False)

        self.assertEqual(components(ids != 5), 2)
        self.assertEqual(components(ids == 5), 2)
        self.assertEqual(components(ids > 0), 1)
        centers = p[t].mean(axis=1)
        for tear in cfg["tears"]:
            a, b = tear["x_start"], tear["x_end"]
            selected = (ids == 5) & (centers[:, 0] > a) & (centers[:, 0] < b)
            self.assertEqual(components(selected | (ids != 5)), 1)
            for lumen in (1, 2):
                joint = (selected[row] & (ids[col] == lumen)) | (
                    selected[col] & (ids[row] == lumen)
                )
                u, v, w = p[faces[joint].T]
                area = np.linalg.norm(np.cross(v - u, w - u), axis=1).sum() / 2
                self.assertAlmostEqual(area, (b - a) * tear["width"])
                patch = np.vstack((u, v, w))
                z = tear["z_center"]
                np.testing.assert_allclose(
                    [patch[:, 2].min(), patch[:, 2].max()],
                    [z - tear["width"] / 2, z + tear["width"] / 2],
                )

    def test_single_tear_blind_distal_end(self):
        cfg = dict(
            self.cfg,
            length=23,
            distal_cap=3,
            tears=self.cfg["tears"][:1],
            flap_offset=1.2,
            flap_layers=1,
            wall_layers=1,
        )
        p, t, r, b, ids = generate(cfg, 1)
        self.assertEqual(set(b.values()), {1, 2, 11, 12, 14})
        q = analyze(p, t, r)
        np.testing.assert_allclose(np.bincount(ids, weights=q.volumes)[1:], _volumes(cfg, p))
        interface_pairs(*split(p, t, r, q, label_faces(q, b)))
        self.assertEqual(p[t[ids == 2], 0].max(), 20)
        self.assertEqual(p[t[ids == 2], 0].min(), 2)

    def test_reject_invalid_dimensions_and_openings(self):
        first, second = self.cfg["tears"]
        for changes in [
            {"typo": 3},
            {"flap_offset": -9.5},
            {"flap_thickness": 0},
            {"proximal_cap": 0},
            {"distal_cap": -1},
            {"cross_section_size": 0},
            {"wall_layers": True},
            {"flap_layers": 0},
            {"tears": []},
            {"tears": [second, first]},
            {"tears": [first, dict(second, x_start=18)]},
            {"tears": [dict(first, width=20)]},
            {"tears": [dict(first, x_start=2)]},
            {"tears": [dict(first, z_center=8)]},
            {"tears": [dict(first, x_end=10)]},
            {"tears": [dict(first, width=True)]},
            {"tears": [dict(first, extra=2)]},
        ]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                generate({**self.cfg, **changes}, 0.001)
