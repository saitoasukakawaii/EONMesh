import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tests import benchmark_large_mesh
import sys
# The standalone solver campaign imports its sibling benchmark driver.
sys.modules.setdefault("benchmark_large_mesh",benchmark_large_mesh)
from tests.verify_adaptive_solver import cube,channel_boundary_adapter
from eonmesh.bundle import _hash,check


class ChannelAdapterTests(unittest.TestCase):
    def test_six_plane_tags_without_source_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            mesh=cube(root/"cube",2)
            identity=_hash(mesh/"manifest.json")
            report=channel_boundary_adapter(mesh,root/"channel.msh")
            self.assertEqual(len(report["boundary_tag_map"]),6)
            self.assertEqual(report["source_sha256"],_hash(mesh/"fluid.msh"))
            self.assertEqual(report["solver_sha256"],_hash(root/"channel.msh"))
            self.assertEqual(identity,_hash(mesh/"manifest.json"))
            self.assertEqual(check(mesh)["tetrahedra"],48)
