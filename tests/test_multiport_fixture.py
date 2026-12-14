"""Deterministic small conforming T-junction with two disjoint RCR outlets."""
from itertools import permutations, product
from pathlib import Path
import unittest
import tempfile

import numpy as np

from eonmesh import bundle
from eonmesh.domains import split
from eonmesh.partition import _load
from eonmesh.quality import analyze


def arrays():
    # Cubical trunk + transverse branch, with a one-voxel solid shell.
    # All coordinates are exact binary multiples of 0.5 m; a deliberately
    # nonclinical manufactured geometry, not a patient or anatomical model.
    def box(i,j,k):
        return set(product(i,j,k))

    fluid=(box(range(4),range(-1,1),range(-1,1)) |
           box(range(3,5),range(-4,4),range(-1,1)))
    outer=(box(range(5),range(-2,2),range(-2,2)) |
           box(range(2,6),range(-4,4),range(-2,2)))
    assert fluid <= outer
    nodes={};points=[];cells=[];regions=[]
    axes=np.eye(3,dtype=int)
    def node(q):
        key=tuple(map(int,q))
        if key not in nodes:
            nodes[key]=len(points);points.append(key)
        return nodes[key]
    for voxel in sorted(outer):
        origin=np.array(voxel,dtype=int)
        for perm in permutations(range(3)):
            # The Freudenthal split is face-conforming between cubes.
            q=[origin,origin+axes[perm[0]],
               origin+axes[perm[0]]+axes[perm[1]],origin+1]
            row=[node(v) for v in q]
            inversions=sum(perm[i]>perm[j] for i in range(3) for j in range(i+1,3))
            if inversions%2:row[1],row[2]=row[2],row[1]
            cells.append(row);regions.append(10 if voxel in fluid else 20)
    p=np.asarray(points,dtype=float)*.5
    t=np.asarray(cells,dtype=np.int64);r=np.asarray(regions,dtype=np.int64)
    a=analyze(p,t,r)
    outside=a.neighbors<0
    f=a.faces[outside];owners=r[a.owners[outside]]
    tags=[]
    for row,material in zip(f,owners):
        q=p[row]
        if np.all(q[:,0]==0):tag=1 if material==10 else 11
        elif np.all(q[:,1]==-2):tag=101 if material==10 else 12
        elif np.all(q[:,1]==2):tag=102 if material==10 else 12
        elif material==20:tag=14
        else:raise AssertionError("unsealed fluid wall")
        tags.append(tag)
    return p,t,r,f,np.asarray(tags,dtype=np.int64)


def make_mesh(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=False)
    p,t,r,f,tags=arrays()
    np.savez_compressed(root/"geometry.npz",format=np.array(1),points=p,cells=t,
                        regions=r,exterior_faces=f,exterior_tags=tags)
    bundle._write_json(root/"recipe.json",{"version":1,"units":"m",
        "geometry":{"type":"tet_mesh","path":"geometry.npz"}})
    mesh=root/"mesh";bundle.build(root/"recipe.json",mesh)
    return mesh


class MultiportFixtureTests(unittest.TestCase):
    def test_exact_conforming_disjoint_ports(self):
        with tempfile.TemporaryDirectory() as tmp:
            mesh=make_mesh(Path(tmp)/"fixture")
            p,t,r,a,tags,_=_load(mesh)
            self.assertEqual(len(t),960)
            self.assertEqual(int(np.count_nonzero(r==10)),264)
            domains=split(p,t,r,a,tags)
            self.assertEqual(set(domains[0].tags),{1,3,101,102})
            self.assertEqual(set(domains[1].tags),{11,12,13,14})
            ports=[]
            for tag in (1,101,102):
                triangles=a.faces[tags==tag]
                x,y,z=p[triangles].transpose(1,0,2)
                area=np.linalg.norm(np.cross(y-x,z-x),axis=1).sum()*.5
                self.assertAlmostEqual(float(area),1.,places=14)
                ports.append(set(triangles.ravel()))
            for i in range(3):
                for j in range(i+1,3):
                    self.assertFalse(ports[i]&ports[j])
            self.assertGreater(float(a.volumes.min()),0.)
