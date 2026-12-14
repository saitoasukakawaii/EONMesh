"""Reference FSI neutral projection: exact traces and independent KKT evidence."""
import tempfile
import copy
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

from eonmesh import bundle, fsi_reference_projection as fsi, quality
from eonmesh.config import load_json
from eonmesh.domains import label_faces, split
from eonmesh.partition import _load


def fixture(moved=False):
    p=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],
                [0.,0.,-1.],[.2,.2,.2],[.2,.2,-.2]])
    if moved:
        p[5]=(.31,.18,.22);p[6]=(.16,.28,-.21)
    t=[];r=[]
    for corners,center,region in (([0,1,2,3],5,10),([0,2,1,4],6,20)):
        for i in range(4):
            cell=[corners[j] for j in range(4) if j!=i]+[center]
            if np.linalg.det(p[cell[1:]]-p[cell[0]])<0:
                cell[0],cell[1]=cell[1],cell[0]
            t.append(cell);r.append(region)
    t=np.array(t,dtype=int);r=np.array(r,dtype=int)
    a=quality.analyze(p,t,r)
    exterior={}
    for region,labels in ((10,[1,2,2]),(20,[11,12,14])):
        faces=sorted(tuple(sorted(face)) for face,owner,neighbor in zip(a.faces,a.owners,a.neighbors)
                     if neighbor<0 and r[owner]==region)
        assert len(faces)==3
        exterior.update(zip(faces,labels))
    tags=label_faces(a,exterior)
    return p,t,r,a,tags,None


def fields(data,scheme):
    x=data[0];active={d.name:d.global_ids for d in split(*data[:5])}
    out={k:np.zeros((len(x),width)) for k,width in fsi._schema(scheme).items()}
    v=np.column_stack((.01+x[:,0]*.02,x[:,1]*.03,x[:,2]*.04))
    d=.002*x
    for name,ids in active.items():
        if name=="fluid":
            out["physical"][ids,:3]=v[ids]
            out["physical"][ids,3]=2.+.1*x[ids,0]
            out["physical"][ids,4:7]=d[ids]
        else:
            out["physical"][ids,7:10]=v[ids]
            out["solid_displacement"][ids]=d[ids]
    if scheme=="bdf2":
        out["previous_physical"][:]=.9*out["physical"]
        out["previous_displacement"][:]=.9*out["solid_displacement"]
    if scheme=="generalized_alpha":
        for k in ("fluid_rate","mesh_velocity","mesh_acceleration"):
            out[k][active["fluid"]]=v[active["fluid"]]*.1
        out["solid_acceleration"][active["solid"]]=v[active["solid"]]*.1
    return out


@unittest.skipUnless(find_spec("scipy"),"install eonmesh[dissection]")
class FsiReferenceProjection(unittest.TestCase):
    def test_affine_histories_and_offline_audit(self):
        old,new=fixture(),fixture(True)
        for scheme in ("backward_euler","bdf2","generalized_alpha"):
            with self.subTest(scheme=scheme):
                source=fields(old,scheme)
                result,evidence,report=fsi.project_fields(old,new,source,scheme)
                for k,v in fields(new,scheme).items():
                    np.testing.assert_allclose(result[k],v,rtol=1e-9,atol=2e-12)
                for name in ("fluid","solid"):
                    self.assertEqual(report["domains"][name]["trace_nodes"],4)
                    self.assertEqual(report["domains"][name]["free_nodes"],1)
                    self.assertLess(report["physical_integrals"]["errors"]["endpoint"][name]
                                    ["current_volume_relative_error"],1e-10)
                with patch.object(fsi.p1_projection,"project",side_effect=AssertionError("offline must not solve")):
                    _,_,recomputed=fsi.project_fields(old,new,source,scheme,saved=result,evidence=evidence)
                self.assertTrue(bundle._consistent(recomputed,report))

    def test_diagnostic_receipt_roundoff_and_material_tamper(self):
        old,new=fixture(),fixture(True)
        source=fields(old,"bdf2")
        target,raw,report=fsi.project_fields(old,new,source,"bdf2")
        scales=fsi._domain_field_scales(old,new,source,target,"bdf2")
        saved=copy.deepcopy(report)
        # Different BLAS/reduction orders change tiny residuals and signed
        # sums by roundoff, even with identical retained state and evidence.
        for name,q in saved["domains"].items():
            q["max_free_row_residual"]+=np.finfo(float).eps*scales[name]
            q["source_max_relative_first_moment_error"]+=np.finfo(float).eps
            tag="10" if name=="fluid" else "20"
            q["regional_integral_relative_error"][tag]+=np.finfo(float).eps
        p=saved["physical_integrals"]
        q=p["before"]["endpoint"]["fluid"]
        q["momentum_per_density"][0]+=np.finfo(float).eps*q["momentum_absolute_scale"][0]
        q["velocity_divergence"]["mean"]+=np.finfo(float).eps*q["velocity_divergence"]["max_abs"]
        p["errors"]["endpoint"]["fluid"]["current_volume_relative_error"]+=np.finfo(float).eps
        self.assertIsNone(fsi._diagnostic_difference(saved,report,scales))
        # Significant changes, nonfinite diagnostics and structural metadata
        # cannot pass the scale-aware roundoff test.
        for path,value in (
            (("domains","fluid","trace_nodes"),999),
            (("domains","fluid","regional_integral_relative_error","10"),1e-7),
            (("domains","fluid","max_free_row_residual"),1e-7),
            (("physical_integrals","before","endpoint","fluid","current_volume"),1.),
            (("physical_integrals","before","endpoint","fluid","momentum_per_density",0),.1),
            (("physical_integrals","before","endpoint","fluid","velocity_divergence","mean"),float("nan"))):
            bad=copy.deepcopy(report);at=bad
            for k in path[:-1]:at=at[k]
            at[path[-1]]=value
            self.assertEqual(fsi._diagnostic_difference(bad,report,scales),path)
        self.assertFalse(bundle._consistent(saved,report))

    def test_current_geometry_divergence_and_gate(self):
        old,new=fixture(),fixture(True)
        source=fields(old,"bdf2")
        target,evidence,report=fsi.project_fields(old,new,source,"bdf2",
            {"fluid_divergence_rms_limit":.1})
        # Independent affine oracle: x_current=(1+.002)x_ref, and
        # tr(du/dx_ref)=.02+.03+.04. Previous BDF2 data are scaled by .9.
        for name,factor in (("endpoint",1.),("previous",.9)):
            expected=factor*.09/(1+factor*.002)
            for side in ("before","after"):
                q=report["physical_integrals"][side][name]["fluid"]["velocity_divergence"]
                for key in ("mean","rms","max_abs"):
                    self.assertAlmostEqual(q[key],expected,places=10)
        with patch.object(fsi.p1_projection,"project",side_effect=AssertionError("offline must not solve")):
            _,_,verified=fsi.project_fields(old,new,source,"bdf2",
                {"fluid_divergence_rms_limit":.1},saved=target,evidence=evidence)
        self.assertTrue(bundle._consistent(verified,report))
        with self.assertRaisesRegex(ValueError,"divergence exceeds"):
            fsi.project_fields(old,new,source,"bdf2",{"fluid_divergence_rms_limit":.08})
        for value in (0,-1,float("nan"),True):
            with self.subTest(value=value),self.assertRaises(ValueError):
                fsi.settings({"fluid_divergence_rms_limit":value})

    def test_cellwise_incompressibility_nontrivial_correction(self):
        # Two interior nodes, nonzero perturbation with zero reference
        # integral and fixed zero exterior trace. Zero is feasible.
        points=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],
                         [.2,.2,.2],[.3,.3,.3]])
        cells=[]
        for i in range(4):
            face=[j for j in range(4) if j!=i]
            tet=face+[4]
            if i==0:
                cells.extend([[tet[j] for j in range(4) if j!=k]+[5] for k in range(4)])
            else:
                cells.append(tet)
        cells=np.array(cells)
        for tet in cells:
            if np.linalg.det(points[tet[1:]]-points[tet[0]])<0:
                tet[0],tet[1]=tet[1],tet[0]
        region=np.full(len(cells),10)
        volume=quality.analyze(points,cells,region).volumes
        mass=fsi.p1_projection._assemble_mass(cells,volume/volume.sum(),len(points))
        B,_=fsi.p1_projection._constraints(cells,region,volume,len(points),np.array([10]))
        base=np.zeros_like(points)
        base[4]=[.1,-.2,.3]
        base[5]=-B[0,4]/B[0,5]*base[4]
        current=points@np.array([[1.1,.2,0.],[0.,1.,.1],[0.,0.,.9]])
        args=(current,cells,region,mass,B,np.array([4,5]),base)
        corrected,lam,info=fsi._velocity_correction(*args)
        self.assertGreater(info["max_abs_velocity_correction"],.01)
        np.testing.assert_allclose(corrected,0.,atol=1e-10)
        with patch("numpy.linalg.svd",side_effect=AssertionError("offline must not solve")):
            _,_,audit=fsi._velocity_correction(*args,saved=corrected,multipliers=lam)
        self.assertTrue(bundle._consistent(audit,info))
        bad=corrected.copy();bad[4,0]+=.01
        with self.assertRaises(ValueError):
            fsi._velocity_correction(*args,saved=bad,multipliers=lam)
        sparse,dual,stats=fsi._velocity_correction(*args,backend="scipy-minres")
        np.testing.assert_allclose(sparse,corrected,rtol=1e-9,atol=1e-10)
        self.assertEqual(stats["backend"],"scipy-minres")
        self.assertLess(stats["max_scaled_constraint_residual"],1e-10)
        with patch("scipy.sparse.linalg.minres",side_effect=AssertionError("offline must not solve")):
            _,_,audit=fsi._velocity_correction(*args,backend="scipy-minres",
                                                saved=sparse,multipliers=dual)
        self.assertTrue(bundle._consistent(audit,stats))
        with self.assertRaises(ValueError):
            fsi._velocity_correction(*args,backend="scipy-minres",saved=bad,multipliers=dual)

    def test_cellwise_incompressibility_integration(self):
        old,new=fixture(),fixture(True)
        source=fields(old,"bdf2")
        config={"enforce_cellwise_incompressibility":True}
        with self.assertRaisesRegex(ValueError,"infeasible cellwise"):
            fsi.project_fields(old,new,source,"bdf2",config)
        # Nonzero trace-free affine velocity in both domains and histories.
        for key in ("physical","previous_physical"):
            source[key][:,2]=0.
            source[key][:,1]*=-2./3.
            source[key][:,9]=0.
            source[key][:,8]*=-2./3.
        corrected,evidence,report=fsi.project_fields(old,new,source,"bdf2",config)
        self.assertIn("previous",report["domains"]["fluid"]["cellwise_incompressibility"])
        self.assertLess(report["physical_integrals"]["after"]["endpoint"]["fluid"]
                        ["velocity_divergence"]["max_abs"],1e-10)
        with patch.object(fsi.p1_projection,"project",side_effect=AssertionError("offline must not solve")):
            _,_,audit=fsi.project_fields(old,new,source,"bdf2",config,saved=corrected,evidence=evidence)
        self.assertTrue(bundle._consistent(audit,report))
        for value in (1,"true",None):
            with self.assertRaises(ValueError):
                fsi.settings({"enforce_cellwise_incompressibility":value})
        sparse_config=dict(config,velocity_correction_backend="scipy-minres")
        sparse,raw,stats=fsi.project_fields(old,new,source,"bdf2",sparse_config)
        for k in corrected:
            np.testing.assert_allclose(sparse[k],corrected[k],rtol=1e-9,atol=1e-10)
        with patch("scipy.sparse.linalg.minres",side_effect=AssertionError("offline must not solve")):
            _,_,audit=fsi.project_fields(old,new,source,"bdf2",sparse_config,saved=sparse,evidence=raw)
        self.assertTrue(bundle._consistent(audit,stats))
        with self.assertRaises(ValueError):
            fsi.settings({"velocity_correction_backend":"automatic-fallback"})

    def test_pressure_p1_weak_projection_and_momentum(self):
        old,new=fixture(),fixture(True)
        source=fields(old,"bdf2")
        for key in ("physical","previous_physical"):
            source[key][:,2]=0.;source[key][:,1]*=-2./3.
            source[key][:,9]=0.;source[key][:,8]*=-2./3.
        cfg={"enforce_pressure_space_incompressibility":True,
             "enforce_current_momentum":True,"velocity_correction_backend":"scipy-minres"}
        corrected,raw,report=fsi.project_fields(old,new,source,"bdf2",cfg)
        for label in ("endpoint","previous"):
            stats=report["domains"]["fluid"]["pressure_space_incompressibility"][label]
            self.assertTrue(stats["current_momentum_enforced"])
            self.assertLess(stats["max_current_momentum_absolute_error"],1e-10)
            weak=report["physical_integrals"]["after"][label]["fluid"]["velocity_divergence"]["pressure_p1"]
            self.assertLess(weak["max_abs"],1e-10)
        with patch("scipy.sparse.linalg.minres",side_effect=AssertionError("offline must not solve")):
            _,_,audit=fsi.project_fields(old,new,source,"bdf2",cfg,saved=corrected,evidence=raw)
        self.assertTrue(bundle._consistent(audit,report))
        with self.assertRaises(ValueError):
            fsi.settings({"enforce_pressure_space_incompressibility":True,
                          "enforce_cellwise_incompressibility":True})
        with self.assertRaisesRegex(ValueError,"pressure test divergence"):
            fsi.project_fields(old,new,fields(old,"backward_euler"),"backward_euler",
                               {"pressure_space_divergence_rms_limit":.08})

    def test_nontrivial_current_momentum_correction(self):
        # Two interior nodes and a non-affine current mesh: reference and
        # current nodal mass weights need not coincide.
        points=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],
                         [.2,.2,.2],[.3,.3,.3]])
        cells=[]
        for i in range(4):
            tet=[j for j in range(4) if j!=i]+[4]
            if i==0:
                cells.extend([[tet[j] for j in range(4) if j!=k]+[5] for k in range(4)])
            else:
                cells.append(tet)
        cells=np.array(cells)
        for tet in cells:
            if np.linalg.det(points[tet[1:]]-points[tet[0]])<0:
                tet[0],tet[1]=tet[1],tet[0]
        region=np.full(len(cells),10)
        volume=quality.analyze(points,cells,region).volumes
        mass=fsi.p1_projection._assemble_mass(cells,volume/volume.sum(),len(points))
        B,_=fsi.p1_projection._constraints(cells,region,volume,len(points),np.array([10]))
        base=np.zeros_like(points);base[4]=[.1,-.2,.3]
        current=points.copy();current[4]=[.22,.18,.21]
        current_volume=quality.analyze(current,cells,region).volumes
        expected=base.copy()
        expected[4]+=[.03,.02,-.04]
        expected[5]-=B[0,4]/B[0,5]*np.array([.03,.02,-.04])
        momentum=(current_volume[:,None]*expected[cells].mean(axis=1)).sum(axis=0)
        args=(current,cells,region,mass,B,np.array([4,5]),base)
        for backend in ("dense-svd","scipy-minres"):
            with self.subTest(backend=backend):
                corrected,lam,report=fsi._velocity_correction(*args,backend=backend,
                    divergence_mode="none",target_momentum=momentum)
                np.testing.assert_allclose(corrected,expected,rtol=0,atol=1e-9)
                np.testing.assert_allclose(B@corrected,B@base,rtol=0,atol=1e-12)
                self.assertGreater(report["max_abs_velocity_correction"],.01)
                _,_,audit=fsi._velocity_correction(*args,backend=backend,divergence_mode="none",
                    target_momentum=momentum,saved=corrected,multipliers=lam)
                self.assertTrue(bundle._consistent(audit,report))
        with self.assertRaisesRegex(ValueError,"infeasible"):
            fsi._velocity_correction(current,cells,region,mass,B,np.array([],dtype=int),base,
                                     divergence_mode="none",target_momentum=momentum)

    def test_nonaffine_conservation_and_rejection(self):
        old,new=fixture(),fixture(True)
        source=fields(old,"backward_euler")
        source["physical"][5,0]+=.07
        result,evidence,report=fsi.project_fields(old,new,source,"backward_euler")
        self.assertLess(report["domains"]["fluid"]["regional_integral_relative_error"]["10"],1e-10)
        self.assertNotEqual(result["physical"][5,0],source["physical"][5,0])
        bad={k:v.copy() for k,v in result.items()}
        bad["physical"][5,7]=.1
        with self.assertRaisesRegex(ValueError,"inactive"):
            fsi.project_fields(old,new,source,"backward_euler",saved=bad,evidence=evidence)
        changed=list(new)
        changed[4]=new[4].copy()
        changed[4][np.flatnonzero(changed[4]==1)[0]]=2
        with self.assertRaises(ValueError):
            fsi.project_fields(old,tuple(changed),source,"backward_euler")
        bad={k:v.copy() for k,v in source.items()}
        bad["physical"][0,7]+=.01
        with self.assertRaisesRegex(ValueError,"trace mismatch"):
            fsi.project_fields(old,new,bad,"backward_euler")

    def test_source_bound_neutral_export_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            def make(name,moved):
                p,t,r,a,tags,_=fixture(moved)
                outside=a.neighbors<0
                inp=root/(name+".npz")
                np.savez_compressed(inp,format=np.array(1),points=p,cells=t,regions=r,
                    exterior_faces=a.faces[outside],exterior_tags=tags[outside])
                recipe=root/(name+".json")
                bundle._write_json(recipe,{"version":1,"units":"m","geometry":{"type":"tet_mesh","path":inp.name}})
                out=root/name;bundle.build(recipe,out)
                return out
            source,target=make("source",False),make("target",True)
            old=_load(source);neutral=root/"neutral";neutral.mkdir()
            path=neutral/"reference-state.npz"
            np.savez_compressed(path,format=np.array(1),points=old[0],cells=old[1],
                                regions=old[2],**fields(old,"bdf2"))
            native={"settings":{"scheme":"bdf2"},"checkpoint":{"step":3,"time":.3,"next_dt":.1},
                    "global_state":{"rigid":[0.,0.],"previous_rigid":[0.,0.],
                                    "time_metadata":[.1],"transfer_physics_signature":[123,456]}}
            bundle._write_json(neutral/"state.json",{"format":1,"schema":"eonmesh.neutral-fsi-state",
                "native_restart_compatible":False,"source":native,
                "target_manifest_sha256":bundle._hash(source/"manifest.json"),
                "state_sha256":bundle._hash(path)})
            out=root/"projected"
            report=fsi.export(source,target,neutral,out)
            self.assertEqual(report["source"],native)
            self.assertTrue(report["requires_solver_import"])
            self.assertEqual(fsi.verify(source,target,neutral,out),report)
            raw=out/"reference-state.npz"
            with np.load(raw,allow_pickle=False) as f:
                a={k:f[k] for k in f.files}
            # Change an active interior field while retaining a consistent
            # file hash; the independent KKT/integral check must reject.
            a["physical"][5,0]+=.001
            np.savez_compressed(raw,**a)
            record=load_json(out/"state.json")
            record["state_sha256"]=bundle._hash(raw)
            bundle._write_json(out/"state.json",record)
            with self.assertRaises(ValueError):
                fsi.verify(source,target,neutral,out)


if __name__=="__main__":
    unittest.main()
