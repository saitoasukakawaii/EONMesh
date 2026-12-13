"""Regression checks independent of the production topology/quality code."""

import math
import unittest
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from eonmesh.tube import generate


def parameters():
    return {
        "type": "tube",
        "stations": [
            {"x": -2, "radius": 3},
            {"x": 1, "radius": 2},
            {"x": 6, "radius": 2.5},
        ],
        "sectors": 9,
        "radial_layers": 3,
        "axial_size": 2,
        "growth": 1.5,
    }


class TubeTest(unittest.TestCase):
    def check_conformity(self, cells, regions, boundary, interface_count):
        adjacent = defaultdict(list)
        for tet, region in zip(cells.tolist(), regions.tolist()):
            for face in combinations(sorted(tet), 3):
                adjacent[face].append(region)
        self.assertTrue(all(len(r) <= 2 for r in adjacent.values()))
        self.assertEqual(set(boundary), {f for f, r in adjacent.items() if len(r) == 1})
        self.assertEqual(sum(len(set(r)) == 2 for r in adjacent.values()), interface_count)
        for f, tag in boundary.items():
            self.assertEqual(adjacent[f], [10 if tag <= 3 else 20])

    def check_volumes(self, points, cells, regions, config):
        # Exact volume of each regular polygonal frustum, converted mm³ -> m³.
        def frustum_volume(outer):
            n = config["sectors"]
            factor = 1e-9 * n * math.sin(2 * math.pi / n) / 6
            stations = config["stations"]
            radii = [s["radius"] + (s["thickness"] if outer else 0) for s in stations]
            return factor * sum(
                (s1["x"] - s0["x"]) * (a * a + a * b + b * b)
                for s0, s1, a, b in zip(stations, stations[1:], radii, radii[1:])
            )

        volumes = np.linalg.det(points[cells[:, 1:]] - points[cells[:, :1]]) / 6
        self.assertTrue(np.all(volumes > 0))
        fluid = frustum_volume(False)
        np.testing.assert_allclose(volumes[regions == 10].sum(), fluid, rtol=1e-13)
        if 20 in regions:
            np.testing.assert_allclose(
                volumes[regions == 20].sum(), frustum_volume(True) - fluid, rtol=1e-13
            )

    def test_tapered_cfd(self):
        config = parameters()
        p, t, r, b = generate(config, 0.001)
        self.check_conformity(t, r, b, 0)
        self.check_volumes(p, t, r, config)
        self.assertEqual(Counter(b.values()), {1: 45, 2: 45, 3: 90})
        x = np.unique(p[:, 0])
        self.assertEqual(len(x), 6)
        self.assertTrue((np.diff(x) <= 0.002).all())
        for station in config["stations"]:
            section = p[p[:, 0] == station["x"] * 0.001]
            widths = np.diff(np.linalg.norm(section[::9, 1:], axis=1))
            np.testing.assert_allclose(widths[:-1], 1.5 * widths[1:])
            self.assertAlmostEqual(widths.sum(), station["radius"] * 0.001)
        for f, tag in b.items():
            if tag in (1, 2):
                np.testing.assert_array_equal(p[list(f), 0], x[0 if tag == 1 else -1])

    def test_varying_thickness_fsi(self):
        config = parameters()
        config["wall_layers"] = 2
        for station, thickness in zip(config["stations"], [0.5, 0.25, 0.6]):
            station["thickness"] = thickness
        p, t, r, b = generate(config, 0.001)
        self.check_conformity(t, r, b, 90)
        self.check_volumes(p, t, r, config)
        self.assertEqual(Counter(b.values()), {1: 45, 2: 45, 11: 36, 12: 36, 14: 90})
        repeated = generate(config, 0.001)
        for old, new in zip((p, t, r), repeated):
            np.testing.assert_array_equal(old, new)
        self.assertEqual(b, repeated[3])

    def test_single_layer_fan(self):
        config = {**parameters(), "sectors": 3, "radial_layers": 1}
        del config["growth"]
        p, t, r, b = generate(config, 0.001)
        self.check_conformity(t, r, b, 0)
        self.check_volumes(p, t, r, config)
        for s in config["stations"]:
            s["thickness"] = 0.1
        p, t, r, b = generate(config, 0.001)
        self.check_conformity(t, r, b, 30)
        self.check_volumes(p, t, r, config)

    def test_invalid_config(self):
        config = parameters()
        for key, value in [
            ("type", "box"),
            ("sectors", 2),
            ("sectors", 3.5),
            ("sectors", True),
            ("radial_layers", 0),
            ("growth", 0.9),
            ("growth", 1e100),
            ("axial_size", 0),
            ("axial_size", math.nan),
            ("wall_layers", 1),
            ("misspelled", True),
            ("stations", []),
            ("stations", config["stations"][::-1]),
        ]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                generate({**config, key: value}, 1)
        for key, value in [
            ("x", -2),
            ("x", math.inf),
            ("radius", 0),
            ("radius", "1"),
            ("thickness", 0.1),
            ("typo", True),
        ]:
            invalid = parameters()
            invalid["stations"][1][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                generate(invalid, 1)
        for scale in (0, -1, math.nan, True):
            with self.subTest(scale=scale), self.assertRaises(ValueError):
                generate(config, scale)
        for station in config["stations"]:
            station["thickness"] = 0.2
        with self.assertRaises(ValueError):
            generate({**config, "wall_layers": 0}, 1)
        config["stations"][0]["thickness"] = -1
        with self.assertRaises(ValueError):
            generate(config, 1)


if __name__ == "__main__":
    unittest.main()
