import unittest
from importlib.util import find_spec
import numpy as np

from eonmesh.fluid_momentum_jacobian import momentum_action, frozen_geometry_blocks
from eonmesh.reduced_pressure_audit import momentum_rows, constant_pressure_action
from eonmesh.stabilized_jacobian import pressure_action
from eonmesh.stabilized_continuity import bdf_rate


def fixture():
    x=np.array([[0.,0.,0.],[1.,.1,0.],[.2,1.,.1],[.1,.2,1.],[-.1,.1,-.8]])
    t=np.array([[0,1,2,3],[0,2,1,4]])
    f=np.array([[1,2,3],[0,3,2],[0,1,3],[2,1,4],[0,4,1],[0,2,4]])
    tags=np.array([2,1,3,2,3,1])
    rng=np.random.default_rng(5830)
    u,ud,w=(rng.normal(size=x.shape)*s for s in (.2,.4,.1))
    p=rng.normal(size=len(x))*.3
    return (x,t,u,p,ud,w,f,tags,{2:.7}),dict(density=1.3,viscosity=.2,tau=np.array([.03,.07]))


class MomentumJacobianTests(unittest.TestCase):
    def test_all_partial_and_joint_split_actions(self):
        args,cfg=fixture();rng=np.random.default_rng(5831)
        idx=(0,2,3,4,5);names=('d_current','d_velocity','d_pressure','d_velocity_rate','d_mesh_velocity')
        d={k:rng.normal(size=args[i].shape)*.2 for k,i in zip(names,idx)}
        for tau in (cfg['tau'],0.):
            ctrl=dict(cfg,tau=tau)
            for active in (*((k,) for k in names),names):
                with self.subTest(tau=tau,active=active):
                    delta={k:d[k] for k in active}
                    got=momentum_action(*args,**ctrl,**delta)
                    h=1e-5;plus=list(args);minus=list(args)
                    for k,i in zip(names,idx):
                        if k in delta:plus[i]=args[i]+h*delta[k];minus[i]=args[i]-h*delta[k]
                    rp=momentum_rows(*plus,**ctrl);rm=momentum_rows(*minus,**ctrl)
                    for k,v in got.items():
                        np.testing.assert_allclose(v,(rp[k]-rm[k])/(2*h),rtol=2e-7,atol=3e-10)
                    np.testing.assert_allclose(got['pressure_rows'],pressure_action(*args[:6],density=ctrl['density'],tau=tau,**delta),rtol=1e-12,atol=1e-13)

    def test_natural_pressure_constant_and_rigid_translation(self):
        args,cfg=fixture();x,t,u,p,ud,w=args[:6]
        got=momentum_action(*args,**cfg,d_pressure=np.ones_like(p))
        np.testing.assert_allclose(got['momentum'],constant_pressure_action(x,t),atol=1e-14)
        np.testing.assert_allclose(got['pressure_rows'],0.,atol=1e-14)
        np.testing.assert_array_equal(got['traction'],0.)
        got=momentum_action(*args,**cfg,d_current=np.ones_like(x))
        for v in got.values():np.testing.assert_allclose(v,0.,atol=1e-14)
        # Isolate the area-normal derivative from the residual's load term.
        got=momentum_action(*args,**cfg,d_current=x)
        base=momentum_rows(*args,**cfg)
        np.testing.assert_allclose(got['traction'],2*base['traction'],atol=1e-14)

    @unittest.skipUnless(find_spec('scipy'),'requires sparse matrices')
    def test_frozen_blocks_match_joint_action(self):
        args,cfg=fixture();rng=np.random.default_rng(5832)
        for tau in (cfg['tau'],0.):
            ctrl=dict(cfg,tau=tau);blocks=frozen_geometry_blocks(*args,**ctrl)
            d={k:rng.normal(size=args[i].shape) for k,i in zip(blocks,(2,3,4,5))}
            got=momentum_action(*args,**ctrl,**{'d_'+k:v for k,v in d.items()})
            for row in ('momentum','pressure_rows'):
                expected=sum(B[row]@d[k].ravel() for k,B in blocks.items())
                np.testing.assert_allclose(expected,got[row].ravel(),rtol=1e-12,atol=1e-13)
            if np.all(np.asarray(tau)==0):
                self.assertEqual(blocks['pressure']['pressure_rows'].nnz,0)
                self.assertEqual(blocks['mesh_velocity']['pressure_rows'].nnz,0)

    def test_endpoint_and_history_chain_from_actual_bdf_rates(self):
        args,cfg=fixture();x,t,u,p,_,w=args[:6]
        rng=np.random.default_rng(5833)
        histories=[rng.normal(size=x.shape)*.01 for _ in range(4)]
        ua,uo,xa,xo=histories
        dx,du,dp,dua,duo,dxa,dxo=[rng.normal(size=z.shape)*.01 for z in (x,u,p,ua,uo,xa,xo)]
        for dt,prev in ((.1,0.),(.15,.1)):
            def evaluate(s):
                xx=x+s*dx;uu=u+s*du
                ud,_=bdf_rate(uu,ua+s*dua,dt,older=uo+s*duo,previous_dt=prev)
                ww,_=bdf_rate(xx,xa+s*dxa,dt,older=xo+s*dxo,previous_dt=prev)
                return (xx,t,uu,p+s*dp,ud,ww,*args[6:])
            # Variable step coefficients independent of the reference map.
            alpha=1/dt+(1/(dt+prev) if prev else 0.)
            beta=-(dt+prev)/(dt*prev) if prev else -1/dt
            gamma=dt/(prev*(dt+prev)) if prev else 0.
            got=momentum_action(*evaluate(0.),**cfg,d_current=dx,d_velocity=du,d_pressure=dp,
                d_velocity_rate=alpha*du+beta*dua+gamma*duo,d_mesh_velocity=alpha*dx+beta*dxa+gamma*dxo)
            h=1e-5;rp=momentum_rows(*evaluate(h),**cfg);rm=momentum_rows(*evaluate(-h),**cfg)
            for k in got:np.testing.assert_allclose(got[k],(rp[k]-rm[k])/(2*h),rtol=3e-7,atol=2e-8)

    def test_invalid_direction(self):
        args,cfg=fixture()
        for bad in ([1.],np.full(args[0].shape,np.nan)):
            with self.assertRaises(ValueError):momentum_action(*args,**cfg,d_current=bad)


if __name__=='__main__':unittest.main()
