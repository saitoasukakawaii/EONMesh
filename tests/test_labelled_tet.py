"""Targeted importer regression; no existing large case rerun."""
import json
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from eonmesh.bundle import build, check
from itertools import permutations
from eonmesh.quality import analyze
from eonmesh.topology import audit_bundle


class LabelledTetTest(unittest.TestCase):
    def test_import_and_reject_duplicate_faces(self):
        # Tiny explicit integer-grid fixture, independent of SciPy/dissection backend.
        shape=(7,5,5)
        points=np.indices(tuple(n+1 for n in shape)).reshape(3,-1).T.astype(float)
        cells=[]; anatomy=[]
        for x,y,z in np.ndindex(shape):
            label=4 if x in (0,6) or y in (0,4) else (1 if x<3 else 2 if x>3 else 5 if (y,z)==(2,2) else 3)
            for perm in permutations(range(3)):
                ijk=np.vstack((np.array([x,y,z]),np.array([x,y,z])+np.cumsum(np.eye(3,dtype=int)[list(perm)],axis=0)))
                c=np.ravel_multi_index(ijk.T,tuple(n+1 for n in shape))
                a,b,c0,d=points[c]
                if np.linalg.det(np.stack((b-a,c0-a,d-a)))<0: c=c[[1,0,2,3]]
                cells.append(c); anatomy.append(label)
        cells=np.array(cells); anatomy=np.array(anatomy)
        regions=np.where(np.isin(anatomy,[1,2,5]),10,20)
        a=analyze(points,cells,regions); boundary={}
        for f,owner in zip(a.faces[a.neighbors<0],a.owners[a.neighbors<0]):
            z=points[f,2]; label=anatomy[owner]
            if regions[owner]==10:
                tag=1 if np.all(z==0) else 2 if label==1 else 100
            else:
                tag=11 if np.all(z==0) else 12 if np.all(z==shape[2]) else 14
            boundary[tuple(sorted(f))]=tag
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            faces=np.array(list(boundary)); tags=np.array(list(boundary.values()))
            fields=dict(format=np.array(1),points=points,cells=cells,anatomy=anatomy,
                        exterior_faces=faces,exterior_tags=tags)
            np.savez(root/"mesh.npz",**fields)
            recipe={"version":1,"units":"mm","geometry":{"type":"labelled_tet","path":"mesh.npz"},
                    "quality":{"min_mean_ratio":.001}}
            (root/"recipe.json").write_text(json.dumps(recipe),encoding="utf-8")
            if find_spec("_eonmesh"):
                from eonmesh.labelled_tet import generate
                import _eonmesh
                geom = recipe["geometry"]
                native = generate(dict(geom, backend="native"), .001, root/"mesh.npz")
                for left, right in zip(native, generate(geom, .001, root/"mesh.npz")):
                    np.testing.assert_equal(left, right)
                for f, t in [(faces[1:], tags[1:]), (faces, np.full_like(tags, 11)),
                             (faces, np.full_like(tags, 3)), (faces, np.roll(tags, 50)),
                             (np.vstack([faces, faces[0]]), np.append(tags, tags[0]))]:
                    with self.assertRaises(ValueError):
                        _eonmesh.from_medimage(points, cells, anatomy, f, t, .001)
            result=build(root/"recipe.json",root/"out")
            self.assertEqual(result["tetrahedra"],len(cells))
            self.assertEqual(check(root/"out"),result)
            self.assertTrue(audit_bundle(root/"out")["strict_pass"])
            np.savez(root/"mesh.npz",**{**fields,"exterior_faces":np.vstack((faces,faces[0])),
                     "exterior_tags":np.r_[tags,tags[0]]})
            with self.assertRaisesRegex(ValueError,"duplicate"):
                build(root/"recipe.json",root/"invalid")
            self.assertFalse((root/"invalid").exists())
