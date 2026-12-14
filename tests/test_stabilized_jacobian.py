import unittest
from importlib.util import find_spec
import numpy as np

from eonmesh.stabilized_continuity import pressure_rows
from eonmesh.stabilized_jacobian import pressure_action, frozen_geometry_blocks


def fixture():
    # Two positive non-orthogonal tetrahedra sharing one face.
    x = np.array([[0.,0.,0.],[1.,.1,0.],[.2,1.,.1],[.1,.2,1.],[-.1,.1,-.8]])
    t = np.array([[0,1,2,3],[0,2,1,4]])
    rng = np.random.default_rng(503)
    u, ud, w = (rng.normal(size=x.shape)*s for s in (.2,.4,.1))
    p = rng.normal(size=len(x))*.3
    return (x,t,u,p,ud,w), dict(density=1.3,tau=np.array([.03,.07]))


class StabilizedJacobianTests(unittest.TestCase):
    def test_five_independent_and_joint_directions(self):
        args, cfg = fixture()
        rng = np.random.default_rng(504)
        indices = (0,2,3,4,5)
        names = ("d_current","d_velocity","d_pressure","d_velocity_rate","d_mesh_velocity")
        directions = {k:rng.normal(size=args[i].shape)*.2 for k,i in zip(names,indices)}
        for convection in (True,False):
            for active in (*((k,) for k in names),names):
                with self.subTest(convection=convection,active=active):
                    delta = {k:directions[k] for k in active}
                    actual = pressure_action(*args,**cfg,convection=convection,**delta)
                    h=1e-5
                    plus=list(args);minus=list(args)
                    for k,i in zip(names,indices):
                        if k in delta:
                            plus[i]=args[i]+h*delta[k];minus[i]=args[i]-h*delta[k]
                    fd=(pressure_rows(*plus,**cfg,convection=convection)["residual"]-
                        pressure_rows(*minus,**cfg,convection=convection)["residual"])/(2*h)
                    np.testing.assert_allclose(actual,fd,rtol=2e-7,atol=2e-10)

    @unittest.skipUnless(find_spec("scipy"),"requires sparse matrix support")
    def test_sparse_blocks_match_action_and_pressure_gauge(self):
        args,cfg=fixture();rng=np.random.default_rng(505)
        for convection in (True,False):
            for tau in (cfg["tau"],0.):
                ctrl=dict(cfg,tau=tau,convection=convection)
                blocks=frozen_geometry_blocks(*args,**ctrl)
                d={k:rng.normal(size=args[i].shape) for k,i in zip(blocks,(2,3,4,5))}
                action=pressure_action(*args,**ctrl,**{"d_"+k:v for k,v in d.items()})
                assembled=sum(B@d[k].ravel() for k,B in blocks.items())
                np.testing.assert_allclose(assembled,action,rtol=1e-12,atol=1e-13)
                P=blocks["pressure"].toarray()
                np.testing.assert_allclose(P,P.T,atol=1e-14)
                np.testing.assert_allclose(P@np.ones(len(P)),0.,atol=1e-14)
                self.assertGreaterEqual(np.linalg.eigvalsh(P).min(),-1e-14)
                if not convection or np.all(np.asarray(tau)==0):
                    np.testing.assert_array_equal(blocks["mesh_velocity"].toarray(),0.)

    def test_bdf_endpoint_chain_rule_and_translation(self):
        args,cfg=fixture();x,t,u,p,ud,w=args
        rng=np.random.default_rng(506);dx=rng.normal(size=x.shape)*.01;du=rng.normal(size=u.shape)*.01
        dp=rng.normal(size=p.shape)*.01
        for dt_eff in (.1,.1*1.5/2):
            expected=pressure_action(*args,**cfg,d_current=dx,d_velocity=du,d_pressure=dp,
                                     d_velocity_rate=du/dt_eff,d_mesh_velocity=dx/dt_eff)
            h=1e-5
            def res(s):
                return pressure_rows(x+s*dx,t,u+s*du,p+s*dp,ud+s*du/dt_eff,w+s*dx/dt_eff,**cfg)["residual"]
            np.testing.assert_allclose(expected,(res(h)-res(-h))/(2*h),rtol=2e-7,atol=2e-10)
        np.testing.assert_allclose(pressure_action(*args,**cfg,d_current=np.ones_like(x)),0.,atol=1e-14)
        with self.assertRaises(ValueError):pressure_action(*args,**cfg,d_pressure=[1.])
