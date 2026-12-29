"""Isolated FreeCAD Python worker. Inputs are numeric control nets and port centers."""

import FreeCAD as App
import numpy as np
import Part

V = App.Vector


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def makeface(poles, m, t):
    s = Part.BSplineSurface()
    s.buildFromPolesMultsKnots(
        [[V(*x) for x in row] for row in poles], m, m, t, t, False, False, 3, 3
    )
    return s.toShape()


def edge(poles, m, t):
    s = Part.BSplineCurve()
    s.buildFromPolesMultsKnots([V(*x) for x in poles], m, t, False, 3)
    return s.toShape()


def walls(n, centers):
    with np.load(f"wall{n}.npz", allow_pickle=False) as data:
        ctrl = data["ctrl"]
        rims = data["boundary"]
    k = ctrl.shape[1]
    m = [4] + [1] * (k - 4) + [4]
    t = list(np.linspace(0, 1, k - 2))
    faces = [makeface(p, m, t) for p in ctrl]
    wires = {}
    for chain in Part.sortEdges([edge(p, m, t) for p in rims]):
        wire = Part.Wire(chain)
        require(wire.isClosed() and wire.isValid(), "invalid spline port wire")
        index = int(np.argmin(np.linalg.norm(centers - np.array(list(wire.CenterOfMass)), axis=1)))
        require(index not in wires, "ambiguous spline port")
        wires[index] = wire
    require(len(wires) == len(centers), "incomplete port set")
    return faces, wires


def sewn(faces):
    obj = Part.makeCompound(faces)
    obj.sewShape()
    require(len(obj.Shells) == 1, "could not sew patches into one shell")
    shell = obj.Shells[0]
    require(shell.isClosed() and len(shell.Faces) == len(faces), "open or incomplete CAD shell")
    solid = Part.makeSolid(shell)
    if solid.Volume < 0:
        solid.reverse()
    require(solid.isValid() and solid.Volume > 0, "invalid CAD solid")
    return solid


def validate(shape, expected):
    require(len(shape.Solids) == len(expected), "wrong number of exported solids")
    stats = []
    for obj, face_count in zip(sorted(shape.Solids, key=lambda s: len(s.Faces)), expected):
        require(
            len(obj.Shells) == 1 and obj.Shells[0].isClosed() and obj.isValid() and obj.Volume > 0,
            "invalid exported solid",
        )
        require(len(obj.Faces) == face_count, "face count changed on CAD readback")
        stats.append(dict(faces=face_count, volume_mm3=obj.Volume))
    return stats


def patches(solid):
    poles = {}
    for face in solid.Faces:
        b = face.Surface
        if b.TypeId == "Part::GeomPlane":
            continue
        require(
            b.TypeId == "Part::GeomBSplineSurface" and b.UDegree == 3 and b.VDegree == 3,
            "expected bicubic B-spline faces",
        )
        cp = np.asarray([[tuple(q) for q in row] for row in b.getPoles()])
        key = tuple(np.round(cp.mean(axis=(0, 1)), 7))
        require(key not in poles, "ambiguous patch centers")
        poles[key] = cp
    return poles


def lumen_from_wall(wall, inner, nports):
    """Reuse the sewn inner faces and the inner wires of the planar annuli.

    Re-sewing a second shell would duplicate topology. Each shared face is
    reversed so the two volumes see opposite exterior normals.
    """

    def signature(face):
        a = np.asarray([[tuple(p) for p in row] for row in face.Surface.getPoles()])
        return tuple(np.round(a.mean(axis=(0, 1)), 7))

    keys = {signature(f) for f in inner}
    faces = []
    caps = []
    for face in wall.Faces:
        if face.Surface.TypeId == "Part::GeomPlane":
            loops = [w for w in face.Wires if not w.isSame(face.OuterWire)]
            require(len(loops) == 1, "expected one inner loop per annulus")
            disk = Part.Face(loops[0])
            if disk.normalAt(0, 0).dot(face.normalAt(0, 0)) < 0:
                disk.reverse()
            caps.append(disk)
        elif signature(face) in keys:
            faces.append(face.reversed())
    require(len(faces) == len(inner) and len(caps) == nports, "lost interface during sewing")
    shell = Part.Shell(faces + caps)
    require(shell.isClosed() and shell.isValid(), "could not close lumen with shared edges")
    solid = Part.makeSolid(shell)
    require(solid.Volume > 0 and solid.isValid(), "invalid lumen orientation or geometry")
    return solid


def main():
    # FreeCAD 26.3 can clear earlier imports from __main__ during startup.
    import json
    from pathlib import Path

    centers = np.load("centers.npy", allow_pickle=False)
    out = Path("export")
    inner, i = walls(3, centers)
    outer, o = walls(14, centers)
    annuli = []
    for n in range(len(centers)):
        disk = Part.Face(i[n])
        outer_disk = Part.Face(o[n])
        ann = Part.Face([o[n], i[n]], "Part::FaceMakerBullseye")
        require(
            ann.isValid()
            and len(ann.Wires) == 2
            and disk.isValid()
            and outer_disk.isValid()
            and abs(disk.Area + ann.Area - outer_disk.Area) < outer_disk.Area * 2e-5,
            "invalid annular end face",
        )
        annuli.append(ann)
    wall = sewn(inner + outer + annuli)
    fluid = lumen_from_wall(wall, inner, len(centers))
    expected = [len(fluid.Faces), len(wall.Faces)]
    for name, obj in [("fluid", fluid), ("wall", wall)]:
        path = str(out / (name + ".step"))
        obj.exportStep(path)
        validate(Part.read(path), [len(obj.Faces)])
    path = str(out / "fsi.step")
    shape = Part.makeCompound([fluid, wall])
    shape.exportStep(path)
    pair = Part.read(path)
    data = validate(pair, expected)
    left, right = map(patches, sorted(pair.Solids, key=lambda s: len(s.Faces)))
    require(
        len(left) == len(inner)
        and len(right) == len(inner) + len(outer)
        and left.keys() <= right.keys(),
        "missing shared spline after STEP readback",
    )
    gap = float(max(np.linalg.norm(left[k] - right[k], axis=2).max() for k in left))
    require(gap <= 1e-7, "nonmatching interface poles in STEP")
    path = str(out / "shared.brep")
    shape.exportBrep(path)
    shared = Part.read(path)
    validate(shared, expected)
    require(
        sum(expected) - len(shared.Faces) == len(inner) and shared.isValid(),
        "incomplete shared BREP interface",
    )
    (out / "cad.json").write_text(
        json.dumps(
            dict(
                fluid=data[0],
                wall=data[1],
                interface_patches=len(inner),
                max_interface_pole_gap_mm=gap,
                freecad=App.Version()[:3],
            ),
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
