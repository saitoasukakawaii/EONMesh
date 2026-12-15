"""A 2 mm square fluid lumen inside a 4 mm square solid tube."""
from itertools import permutations, product

import numpy as np

from eonmesh.quality import analyze


def square_tube():
    nodes, tets, regions = {}, [], []
    for x,y,z in product(range(4), repeat=3):
        for order in permutations(range(3)):
            vertex = [x,y,z]
            tet = [nodes.setdefault(tuple(vertex), len(nodes))]
            for axis in order:
                vertex[axis] += 1
                tet.append(nodes.setdefault(tuple(vertex), len(nodes)))
            if (order[1]-order[0]) % 3 != 1:
                tet[1], tet[2] = tet[2], tet[1]
            tets.append(tet)
            regions.append(10 if x in (1,2) and y in (1,2) else 20)
    p, t, r = np.array(list(nodes)), np.array(tets), np.array(regions)
    a = analyze(p,t,r)
    boundary = {}
    for face, owner, neighbor in zip(a.faces, a.owners, a.neighbors):
        if neighbor >= 0:
            continue
        z = p[face,2]
        tag = 14
        if np.all(z == 0) or np.all(z == 4):
            tag = (1 if r[owner] == 10 else 11) + int(z[0] == 4)
        boundary[tuple(sorted(face.tolist()))] = tag
    return p*.001,t,r,boundary


def cylinder_rings():
    phase = np.arange(12)*np.pi/6
    return np.array([np.column_stack((.002*np.cos(phase), .002*np.sin(phase),
                                      np.full(12,k*.001))) for k in range(5)])


def reference_cylinder():
    """Uncapped 36-sided wall in millimetres."""
    theta = np.arange(36)*np.pi/18
    xyz = np.array([[2*np.cos(a),2*np.sin(a),z] for z in (0.,4.) for a in theta])
    triangles = []
    for i in range(36):
        j = (i+1)%36
        triangles.extend(((i,j,j+36), (i,j+36,i+36)))
    return xyz, np.array(triangles)
