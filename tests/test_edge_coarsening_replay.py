"""Replay the retained accepted operations, never the global search."""
from dataclasses import replace
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from eonmesh.edge_coarsening import coarsen_edges
from eonmesh.edge_coarsening_replay import verify_coarsening
from eonmesh.quality import analyze
from tests.test_edge_coarsening import fixture


class ReplayTests(unittest.TestCase):
    def setUp(self):
        p, t, r = fixture()
        self.p = np.vstack((p, p+[3., 0., 0.]))
        self.t = np.vstack((t, t+6))
        self.r = np.r_[r, r]
        self.tags = np.arange(101, 101+len(analyze(self.p, self.t, self.r).faces))
        self.out = coarsen_edges(self.p, self.t, self.r, max_edge_length=.03, tags=self.tags)

    def verify(self, result):
        return verify_coarsening(self.p, self.t, self.r, result, tags=self.tags)

    def test_replay_without_search(self):
        with patch('eonmesh.edge_coarsening._candidates', side_effect=AssertionError('search rerun')):
            receipt = self.verify(self.out)
        self.assertEqual(receipt['accepted_operations'], 2)
        self.assertEqual(receipt['output_tetrahedra'], 8)
        self.assertTrue(receipt['original_ids_verified'])
        self.assertFalse(receipt['candidate_search_verified'])

    def test_forged_record(self):
        for key, value in (('edge_length', 1.), ('cavity_min_gain', .1),
                           ('changed_original_cells', [0]), ('remove_original_node', 99)):
            rec = deepcopy(self.out.report)
            rec['operations'][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.verify(replace(self.out, report=rec))
        rec = deepcopy(self.out.report)
        rec['operations'][1]['remove_original_node'] = rec['operations'][0]['remove_original_node']
        with self.assertRaisesRegex(ValueError, 'removed original node'):
            self.verify(replace(self.out, report=rec))

    def test_forged_result_arrays(self):
        for key, value in (('cell_ids', self.out.cell_ids[::-1]),
                           ('point_ids', self.out.point_ids[::-1]),
                           ('tags', self.out.tags[::-1])):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'output differs'):
                self.verify(replace(self.out, **{key: value}))

    def test_protected_noop_and_counts(self):
        out = coarsen_edges(self.p, self.t, self.r, max_edge_length=.03,
                            tags=self.tags, protected_nodes=[5, 11])
        self.assertEqual(self.verify(out)['accepted_operations'], 0)
        rec = deepcopy(self.out.report)
        rec['attempts'] += 1
        with self.assertRaisesRegex(ValueError, 'attempt counts'):
            self.verify(replace(self.out, report=rec))


if __name__ == '__main__':
    unittest.main()
