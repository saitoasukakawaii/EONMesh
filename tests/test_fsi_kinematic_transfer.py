import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np

from eonmesh import fsi_kinematic_transfer as fsi
from eonmesh.domains import label_faces, split
from eonmesh.quality import analyze


def fixture(moved=False):
    p = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],
                  [0.,0.,-1.],[.2,.2,.2],[.2,.2,-.2]])
    if moved:
        p[5] = (.31,.18,.22)
        p[6] = (.16,.28,-.21)
    t, r = [], []
    for corners, center, region in (([0,1,2,3],5,10),([0,2,1,4],6,20)):
        for i in range(4):
            c = [corners[j] for j in range(4) if j != i] + [center]
            if np.linalg.det(p[c[1:]] - p[c[0]]) < 0:
                c[0], c[1] = c[1], c[0]
            t.append(c)
            r.append(region)
    t, r = np.asarray(t), np.asarray(r)
    a = analyze(p, t, r)
    tags = {}
    for region, labels in ((10,[1,2,2]),(20,[11,12,14])):
        faces = sorted(tuple(sorted(face)) for face, owner, neighbor
                       in zip(a.faces, a.owners, a.neighbors)
                       if neighbor < 0 and r[owner] == region)
        tags.update(zip(faces, labels))
    return p, t, r, a, label_faces(a, tags), None


def fields(data, scheme):
    X = data[0]
    f, s = split(*data[:5])
    out = {k: np.zeros((len(X), w)) for k,w in fsi._schema(scheme).items()}
    for level, key, disp in fsi._levels(scheme):
        factor = 1. if level == "endpoint" else .9
        d = factor * .002 * X
        x = X+d
        v = factor * np.column_stack((.1+x[:,0], -.4*x[:,1], -.6*x[:,2]))
        i, j = f.global_ids, s.global_ids
        out[key][i,:3] = v[i]
        out[key][i,3] = 2. + X[i,0]*.1
        out[key][i,4:7] = d[i]
        out[key][j,7:10] = v[j]
        out[disp][j] = d[j]
    return out


@unittest.skipUnless(find_spec("scipy"), "requires SciPy common refinement")
class FsiKinematicTransferTests(unittest.TestCase):
    def test_be_bdf2_and_both_divergence_modes(self):
        old, new = fixture(), fixture(True)
        for scheme, mode in (("backward_euler","weak_p1"),("bdf2","cellwise_p0")):
            with self.subTest(scheme=scheme, mode=mode):
                src, cand = fields(old, scheme), fields(new, scheme)
                expected = {k:v.copy() for k,v in cand.items()}
                # An upstream proposal's interior fluid velocity is replaced;
                # all its remaining fields must remain exactly unchanged.
                cand["physical"][5,:3] += [.05,-.03,.02]
                cfg = {"fluid":{"density":1060.,"divergence_mode":mode},
                       "solid_density":1120.}
                result, evidence, report = fsi.project(old,new,src,cand,scheme,cfg)
                for k in expected:
                    np.testing.assert_allclose(result[k],expected[k],rtol=1e-10,atol=1e-12)
                for level,key,disp in fsi._levels(scheme):
                    np.testing.assert_array_equal(result[key][:,3:],cand[key][:,3:])
                    np.testing.assert_array_equal(result[disp],cand[disp])
                    rec = report["levels"][level]
                    self.assertEqual(rec["interface_nodes"],3)
                    self.assertEqual(rec["interface_velocity_max_abs_jump"],0.)
                    self.assertLess(rec["fluid"]["rms_cell_divergence"],1e-10)
                    self.assertLess(max(rec["solid"]["reference_momentum_relative_error"]),1e-10)
                with patch.object(fsi.dp,"project",side_effect=AssertionError("no repeat solve")):
                    with patch("scipy.sparse.linalg.splu",side_effect=AssertionError("no factor")):
                        verified=fsi.verify(old,new,src,cand,scheme,result,evidence,cfg)
                self.assertEqual(set(verified["levels"]),set(report["levels"]))

    def test_interface_history_mismatch_rejected(self):
        old, new = fixture(), fixture(True)
        src, cand = fields(old,"bdf2"), fields(new,"bdf2")
        cand["previous_displacement"][0,0] += .001
        with self.assertRaisesRegex(ValueError,"interface"):
            fsi.project(old,new,src,cand,"bdf2")

    def test_tag_change_and_inactive_slot_rejected(self):
        old, new = fixture(), fixture(True)
        src, cand = fields(old,"backward_euler"), fields(new,"backward_euler")
        changed = list(new)
        changed[4] = new[4].copy()
        changed[4][np.flatnonzero(changed[4]==2)[0]] = 100
        with self.assertRaisesRegex(ValueError,"tagged material trace"):
            fsi.project(old,tuple(changed),src,cand,"backward_euler")
        wrong={k:v.astype(np.float32) for k,v in cand.items()}
        with self.assertRaisesRegex(ValueError,"float64"):
            fsi.project(old,new,src,wrong,"backward_euler")
        cand["physical"][5,7] = .1
        with self.assertRaisesRegex(ValueError,"inactive"):
            fsi.project(old,new,src,cand,"backward_euler")

    def test_preserved_integral_and_result_tamper_rejected(self):
        old,new=fixture(),fixture(True)
        scheme="backward_euler"
        src,cand=fields(old,scheme),fields(new,scheme)
        wrong={k:v.copy() for k,v in cand.items()}
        wrong["physical"][5,3]+=.1
        with self.assertRaisesRegex(ValueError,"reference field integral"):
            fsi.project(old,new,src,wrong,scheme)
        result,evidence,_=fsi.project(old,new,src,cand,scheme)
        wrong={k:v.copy() for k,v in result.items()}
        wrong["physical"][6,7]+=.1
        with self.assertRaisesRegex(ValueError,"preserved"):
            fsi.verify(old,new,src,cand,scheme,wrong,evidence)
        wrong={k:v.copy() for k,v in result.items()}
        wrong["physical"][5,0]+=.1
        with self.assertRaises(ValueError):
            fsi.verify(old,new,src,cand,scheme,wrong,evidence)

    def test_unsupported_history_and_inverted_geometry(self):
        old,new=fixture(),fixture(True)
        src,cand=fields(old,"backward_euler"),fields(new,"backward_euler")
        with self.assertRaisesRegex(ValueError,"BE/BDF2"):
            fsi.project(old,new,src,cand,"generalized_alpha")
        # Move the fluid interior node outside its material. The same
        # perturbation at both source and target would not repair the inversion.
        src["physical"][5,4:7] += [2.,0.,0.]
        cand["physical"][5,4:7] += [2.,0.,0.]
        with self.assertRaises(ValueError):
            fsi.project(old,new,src,cand,"backward_euler")
