"""Orthogonal three-port duct for independent volume and boundary checks."""
from itertools import permutations, product
import numpy as np

from eonmesh.quality import analyze


def duct(*, tree=False):
    nodes, cells = {}, []
    end = 11 if tree else 5
    for x, y, z in product(range(-5,end), range(-5,5 if tree else 1), range(2)):
        if y >= 1 and not 5 <= x < 7:
            continue
        if y < -1 and not -1 <= x < 1:
            continue
        for order in permutations(range(3)):
            v = [x,y,z]
            tet = [nodes.setdefault(tuple(v), len(nodes))]
            for axis in order:
                v[axis] += 1
                tet.append(nodes.setdefault(tuple(v), len(nodes)))
            if (order[1]-order[0]) % 3 != 1:
                tet[1], tet[2] = tet[2], tet[1]
            cells.append(tet)
    p, t = np.array(list(nodes)), np.asarray(cells)
    r = np.full(len(t), 10)
    boundary = {}
    for face in analyze(p,t,r).faces:
        xyz = p[face]
        tag = 3
        if np.all(xyz[:,1] == -5):
            tag = 1
        elif np.all(xyz[:,0] == -5):
            tag = 101
        elif np.all(xyz[:,0] == end):
            tag = 103 if tree else 102
        elif tree and np.all(xyz[:,1] == 5):
            tag = 102
        boundary[tuple(sorted(face))] = tag
    return p*.001, t, r, boundary


def tree_paths():
    """EONMedImage paths.json layout, deliberately not ordered by outlet."""
    trunk = [[0,-5,1], [0,0,1]]
    paths = [trunk + [[6,0,1],[11,0,1]], trunk + [[-5,0,1]],
             trunk + [[6,0,1],[6,5,1]]]
    return {"coordinate_system":"LPS", "units":"mm",
            "paths":[{"points":path, "radii_mm":[1.]*len(path)} for path in paths]}
