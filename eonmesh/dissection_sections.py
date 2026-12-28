"""Preserve reviewed tear identities through an exact labelled Tet4 split.

The original five-class NPZ stays interoperable. An independent material ID
per cell binds each throat to the remesher's volume attribute. The fourth
vertex of S records selects the cell from which the face normal exits.
"""
from contextlib import redirect_stdout
from pathlib import Path
import io
import json

import meshio
import numpy as np

from .schema import WALL
from .anatomical_case import sha256


def _domain(path, points, cells):
    nodes, local = np.unique(cells.ravel(), return_inverse=True)
    with redirect_stdout(io.StringIO()):
        domain = meshio.read(path)
    tet = local.reshape(-1, 4)
    if not (np.array_equal(domain.points, points[nodes]) and
            np.array_equal(domain.get_cells_type("tetra"), tet)):
        raise ValueError("labelled Tet4 and domain node or cell order differ")
    return domain, tet


def write_sections(case_dir, labels, names, registry):
    """Register both sides of each open throat, in true-to-false order.

    registry maps persistent reviewed names to slots 0..999. A covered
    entry stays in the registry without a spurious zero-area section.
    """
    root = Path(case_dir)
    if (not isinstance(registry, dict) or len(registry) > 1000 or
            any(not isinstance(k, str) or not k.strip() or type(i) is not int or
                not 0 <= i < 1000 for k, i in registry.items()) or
            len(set(registry.values())) != len(registry) or len(set(names)) != len(names)
            or not set(names) <= set(registry)):
        raise ValueError("expected a unique stable slot for each named tear")
    with np.load(root/"mesh.npz", allow_pickle=False) as data:
        points = data["points"] * .001
        cells, anatomy = data["cells"], data["anatomy"]
    labels = np.asarray(labels)
    if (labels.dtype.kind not in "iu" or labels.shape != (len(cells),) or
            set(labels) != {1, 2, 3, 4, *range(100, 100+len(names))} or
            not np.array_equal(np.where(labels >= 100, 5, labels), anatomy)):
        raise ValueError("lost or inconsistent dissection material IDs")
    fluid = np.isin(anatomy, [1, 2, 5])
    model, tet = _domain(root/"mesh/fluid.msh", points, cells[fluid])
    _domain(root/"mesh/solid.msh", points, cells[~fluid])
    materials = labels[fluid]
    slots = {i: registry[name] for i, name in enumerate(names, 100)}
    regions = {1: 0, 2: 1, **{label: 2+slot for label, slot in slots.items()}}
    crosswalk = {name: dict(slot=slot, status="absent") for name, slot in registry.items()}
    for i, name in enumerate(names, 100):
        slot = registry[name]
        crosswalk[name].update(status="open", region=2+slot,
                               true_side=100+2*slot, false_side=101+2*slot)
    tri = model.get_cells_type("triangle")
    tags = model.get_cell_data("gmsh:physical", "triangle")
    outside = {tuple(sorted(face)): int(tag) for face,tag in zip(tri,tags)}
    if len(outside) != len(tri):
        raise ValueError("duplicate fluid boundary")
    # All face incidences include an opposite point, even after remeshing.
    face = tet[:, [[1,2,3],[0,2,3],[0,1,3],[0,1,2]]].reshape(-1,3)
    face.sort(axis=1)
    order = np.lexsort(face.T[::-1])
    paired = np.all(face[order[:-1]] == face[order[1:]], axis=1)
    if np.any(paired[:-1] & paired[1:]):
        raise ValueError("nonmanifold fluid face")
    left, right = order[:-1][paired], order[1:][paired]
    mask = materials[left//4] != materials[right//4]
    sections = {}
    def push(index, key):
        sections.setdefault(key, []).append(int(index))
    for a,b in zip(left[mask],right[mask]):
        x,y = materials[a//4], materials[b//4]
        if x > y:
            a,b,x,y = b,a,y,x
        if x not in (1,2) or y not in slots:
            raise ValueError("unexpected direct contact between lumina or between named tears")
        # Select TL owner on entry, throat owner on exit. Never use the
        # smaller vertex ID or an image axis to decide transport direction.
        push(a if x == 1 else b, 100+2*slots[y]+int(x == 2))
    for slot in slots.values():
        if not all(i in sections for i in (100+2*slot, 101+2*slot)):
            raise ValueError("tear does not connect both lumina")
    ports = {}
    for k in order[~(np.r_[False,paired] | np.r_[paired,False])]:
        tag = outside.pop(tuple(face[k]))
        if tag == WALL:
            continue
        lumen = int(materials[k//4])
        if lumen not in (1,2):
            raise ValueError("a tear touches a port")
        ports.setdefault((tag,lumen), []).append(int(k))
    if outside or len(ports)>99:
        raise ValueError("unmatched or excessive port groups")
    by_tag = []
    for idx, ((tag,lumen),items) in enumerate(sorted(ports.items()), 1):
        by_tag.append(dict(tag=tag, section=idx, lumen="true" if lumen==1 else "false"))
        sections[idx] = items
    report = dict(schema="eonmesh.dissection-sections.v1", units="SI", tears=crosswalk,
                  port_groups=by_tag, port_positive="outward", tear_positive="true_to_false",
                  pressure_difference="true_minus_false", true_region=0, false_region=1,
                  solid_labels={"3":"flap","4":"outer_wall"}, section_areas_m2={})
    with (root/"vascular.map").open("x", encoding="utf8") as stream:
        for nodes,label in zip(tet,materials):
            print("V", *(nodes+1), regions[label], file=stream)
        for key,items in sorted(sections.items()):
            p,q,r = model.points[face[items]].transpose(1,0,2)
            report["section_areas_m2"][str(key)] = float(np.linalg.norm(np.cross(q-p,r-p),axis=1).sum()/2)
            for k in items:
                print("S", *(face[k]+1), tet[k//4,k%4]+1, key, file=stream)
    with (root/"tissue_regions.txt").open("x",encoding="utf8") as stream:
        np.savetxt(stream,labels[~fluid],fmt="%d")
    report["sha256"] = {s:sha256(root/s) for s in
                        ("mesh.npz","mesh/fluid.msh","mesh/solid.msh","vascular.map","tissue_regions.txt")}
    with (root/"dissection.json").open("x",encoding="utf8") as stream:
        json.dump(report,stream,indent=2,allow_nan=False,ensure_ascii=False)
        stream.write("\n")
    return report
