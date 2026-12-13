import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from eonmesh.adapt_guard import apply, settings, verify, violations
from eonmesh.quality import analyze


def state(height):
    points = np.array([[0., 0, 0], [1., 0, 0], [0., 1, 0], [0., 0, height]])
    cells = np.array([[0, 1, 2, 3]])
    regions = np.array([10])
    a = analyze(points, cells, regions)
    return points, cells, regions, a, np.full(len(a.faces), 3)


class GuardTests(unittest.TestCase):
    def test_regional_quality_and_controls(self):
        old, bad = state(1), state(.7)
        p = settings({})
        self.assertTrue(violations(old[3].report, bad[3].report, p))
        self.assertFalse(violations(bad[3].report, old[3].report, p))
        for options in ({"on_degradation": "ignore"}, {"max_min_drop": -1},
                        {"max_mean_drop": True}, {"extra": 1}):
            with self.assertRaises(ValueError):
                settings(options)

    def test_rollback_and_recheck(self):
        before, candidate = state(1), state(.7)
        config = {"quality_guard": {"on_degradation": "rollback"},
                  "preserve_surface": False, "max_volume_change": .4}
        audit = {"before": before[3].report, "after": candidate[3].report}
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            selected = apply(directory, before, candidate, audit, config)
            self.assertIs(selected, before)
            self.assertEqual(audit["quality_guard"]["decision"], "rollback")
            self.assertEqual(audit["relative_volume_change"], {"10": 0.0})
            verify(directory, audit, config, selected, 1.)
            with self.assertRaisesRegex(ValueError, "selected geometry"):
                verify(directory, audit, config, candidate, 1.)
            audit["quality_guard"]["decision"] = "accepted"
            with self.assertRaisesRegex(ValueError, "quality guard"):
                verify(directory, audit, config, selected, 1.)

    def test_reject_and_accept(self):
        old, bad = state(1), state(.7)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            with self.assertRaisesRegex(ValueError, "quality guard"):
                apply(directory, old, bad, {}, {"quality_guard": {}})
            self.assertEqual(list(directory.iterdir()), [])
            audit = {"before": bad[3].report, "after": old[3].report}
            config = {"quality_guard": {}, "preserve_surface": False, "max_volume_change": .5}
            selected = apply(directory, bad, old, audit, config)
            self.assertIs(selected, old)
            verify(directory, audit, config, selected, 1.)
