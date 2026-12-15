"""Orthogonal three-port duct for independent volume and boundary checks."""
from itertools import permutations, product
import numpy as np

from eonmesh.quality import analyze


def duct(*, tree=False, cross=False):
    nodes, cells = {}, []
    end = 11 if tree else 5
    upper_x = 6 if tree else 0
    for x, y, z in product(range(-5,end), range(-5,5 if tree or cross else 1), range(2)):
        if y >= 1 and not upper_x-1 <= x < upper_x+1:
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
            tag = 103 if tree or cross else 102
        elif (tree or cross) and np.all(xyz[:,1] == 5):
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


def cross_paths():
    """Different sample spacings and a small transverse measurement offset."""
    paths = [[[0,-5,1],[0,-3,1],[0,0,1],[5,0,1]],
             [[0,-5,1],[.01,-2,1],[0,0,1],[-5,0,1]],
             [[0,-5,1],[0,-4,1],[0,0,1],[0,5,1]]]
    return {"coordinate_system":"LPS", "units":"mm",
            "paths":[{"points":path, "radii_mm":[1.]*len(path)} for path in paths]}


def narrowed_tree():
    """Reduce duct height from 2 to 1.2 mm on x=9..10 with 1 mm ramps."""
    p, t, r, boundary = duct(tree=True)
    band = (p[:,0] > .0089) & (p[:,0] < .0101)
    p[band,2] = .001 + .6*(p[band,2]-.001)
    doc = tree_paths()
    doc["paths"][0]["points"].insert(-1, [9.5,0,1])
    for path in doc["paths"]:
        path["radii_mm"] = [.5]*len(path["points"])
    doc["paths"][0]["radii_mm"][3] = .25
    return (p,t,r,boundary), doc
