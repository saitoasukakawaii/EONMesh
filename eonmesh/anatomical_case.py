"""Portable manifest for direct, immutable Tet4 fluid/solid case handoff."""
import argparse
import hashlib
import io
import json
from contextlib import redirect_stdout
from pathlib import Path

import meshio
import numpy as np
import yaml

SCHEMA="eon.anatomical-case.v1"


def sha256(p):
    h=hashlib.sha256()
    with p.open("rb") as s:
        for b in iter(lambda:s.read(1<<20),b""):
            h.update(b)
    return h.hexdigest()


def local(root,name):
    if not isinstance(name,str) or not name or "\\" in name or ":" in name:
        raise ValueError("expected a portable case-relative path")
    path=Path(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("case input escapes the anatomical directory")
    target=(root/path).resolve(strict=True)
    if not target.is_file() or not target.is_relative_to(root.resolve()):
        raise ValueError("case input is not a regular file inside the anatomical directory")
    return target


def inputs(cfg):
    """References remain relative to the solver case itself."""
    f=cfg["fsi"]
    yield cfg["mesh"]
    yield f["domains"]["solid_mesh"]
    for name in ("initial_field_file","wall_reference_file"):
        if name in f:
            yield f[name]
    field=f.get("inlet",{}).get("flow_rate",{})
    if "nodal_file" in field:
        yield field["nodal_file"]
    if "map_file" in cfg.get("vascular_metrics",{}):
        yield cfg["vascular_metrics"]["map_file"]


def domain(path,region,trace):
    with redirect_stdout(io.StringIO()):
        mesh=meshio.read(path)
    if set(mesh.cells_dict)!={"tetra","triangle"} or set(mesh.get_cell_data("gmsh:physical","tetra"))!={region}:
        raise ValueError("a pure Tet4 volume with the declared region is required")
    xyz=mesh.points
    tet=mesh.get_cells_type("tetra")
    tri=mesh.get_cells_type("triangle")
    tags=mesh.get_cell_data("gmsh:physical","triangle")
    if (not len(tet) or not np.isfinite(xyz).all() or len(np.unique(tet))!=len(xyz)
            or trace not in tags or len(np.unique(np.sort(tri,axis=1),axis=0))!=len(tri)):
        raise ValueError("invalid Tet4 mesh or interface")
    volume=0.
    for start in range(0,len(tet),32768):
        p=xyz[tet[start:start+32768]]
        v=np.linalg.det(p[:,1:]-p[:,:1])/6.
        if (v<=0).any() or not np.isfinite(v).all():
            raise ValueError("nonpositive tetrahedron")
        volume+=float(v.sum())
    surface=tri[tags==trace]
    keys={tuple(sorted(tuple(xyz[n]) for n in face)) for face in surface}
    if len(keys)!=len(surface):
        raise ValueError("overlapping interface")
    return (keys,set(tags),dict(nodes=len(xyz),tetrahedra=len(tet),volume_m3=volume,
                               interface_triangles=len(keys),tags=sorted(map(int,set(tags)))))


def _validate_record(record, f):
    if (record.get("coordinates")!="LPS" or record.get("units")!="SI" or
        not all(isinstance(record.get(k),str) and record[k].strip()
                for k in ("source","measurement_phase","wall_thickness_source","solver_revision"))):
        raise ValueError("missing LPS/SI, source, reference phase, thickness or solver version")
    reg=record.get("registration",{})
    transform=np.asarray(reg.get("source_to_target_lps_mm"),float)
    if (reg.get("reviewed") is not True or transform.shape!=(4,4) or not np.isfinite(transform).all()
        or not np.array_equal(transform[3],[0,0,0,1])
        or not np.allclose(transform[:3,:3].T@transform[:3,:3],np.eye(3),atol=1e-8,rtol=0)
        or np.linalg.det(transform[:3,:3])<=0):
        raise ValueError("reviewed proper LPS rigid registration required")
    if not isinstance(record.get("material_regions"),list) or not record["material_regions"]:
        raise ValueError("wall material region provenance required")
    if not isinstance(f.get("inlet"),dict):
        raise ValueError("explicit anatomical inlet required")
    ports=record["ports"]
    ids=[p["tag"] for p in ports]
    d=f["domains"]
    expected={f["inlet"]["tag"],*d["pressure_tags"]}
    if (len(ids)!=len(expected) or set(ids)!=expected or len({p["branch"] for p in ports})!=len(ids)
            or any(type(p["tag"]) is not int or not p["branch"] or
                   p["role"]!=("inlet" if p["tag"]==f["inlet"]["tag"] else "outlet") for p in ports)):
        raise ValueError("incomplete branch/port crosswalk")
    if d.get("reference_projection") or d.get("interface_matching","conforming")!="conforming":
        raise ValueError("only a conforming trace is supported")
    if f["body"]!="elastic" or f.get("output_interval",0)<=0:
        raise ValueError("elastic two-domain case with time series output required")
    return expected


def describe(case,record):
    case=Path(case).resolve(strict=True)
    root=case.parent
    cfg=yaml.safe_load(case.read_text(encoding="utf8"))
    f=cfg["fsi"]
    d=f["domains"]
    expected=_validate_record(record,f)
    files={case.name:sha256(case)}
    for name in inputs(cfg):
        files[name]=sha256(local(root,name))
    fluid,fluid_tags,fluid_info=domain(local(root,cfg["mesh"]),d["fluid_region"],d["fluid_interface"])
    solid,_,solid_info=domain(local(root,d["solid_mesh"]),d["solid_region"],d["solid_interface"])
    if fluid!=solid or not expected<=fluid_tags or d["fluid_interface"] in expected:
        raise ValueError("missing anatomical ports or nonconforming interface")
    associated=record.get("associated_files",[])
    for name in associated:
        files[name]=sha256(local(root,name))
    return dict(schema=SCHEMA,solver_case=case.name,record=record,files=files,
                geometry=dict(fluid=fluid_info,solid=solid_info),inlet=f["inlet"],
                loads=d.get("rcr_outlets",[]),time=dict(steps=f["steps"],dt_s=f["dt"],
                                                       output_interval=f["output_interval"]))


def write_manifest(case,record,filename="anatomy.eoncase"):
    data=describe(case,record)
    if Path(filename).name!=filename or not filename.endswith(".eoncase"):
        raise ValueError("the manifest must be beside the solver case")
    target=Path(case).parent/filename
    with target.open("x",encoding="utf8") as file:
        file.write(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    return target


def verify_manifest(path):
    path=Path(path).resolve(strict=True)
    raw=json.loads(path.read_text(encoding="utf8"))
    if raw["schema"]!=SCHEMA or Path(raw["solver_case"]).name!=raw["solver_case"]:
        raise ValueError("unknown anatomical case version or nonlocal solver case")
    case=local(path.parent,raw["solver_case"])
    # Validate the hashes before letting an external mesh reader parse the data.
    for name,expected in raw["files"].items():
        if sha256(local(path.parent,name))!=expected:
            raise ValueError("anatomical case checksum changed: "+name)
    actual=describe(case,raw["record"])
    # Tolerate only roundoff in volume sums across platforms.
    for name in ("fluid","solid"):
        computed=actual["geometry"][name]
        reference=raw["geometry"][name]["volume_m3"]
        if not np.isclose(computed["volume_m3"],reference,atol=0.,rtol=1.e-12):
            raise ValueError("anatomical domain volume changed")
        computed["volume_m3"]=reference
    if actual!=raw:
        raise ValueError("inconsistent anatomical case declaration")
    return case,raw


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case",type=Path)
    parser.add_argument("--metadata",type=Path)
    args=parser.parse_args()
    path=(write_manifest(args.case,json.loads(args.metadata.read_text(encoding="utf8")))
          if args.metadata else args.case)
    print(verify_manifest(path)[0])
