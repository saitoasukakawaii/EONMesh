"""Convert a source-bound recovered Hessian metric to EONMETRIC 1."""
import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .bundle import _hash, _read, _write_json
from .config import load_json
from .partition import _load
from .prolong import _domain


def _msh_records(path, points, cells, region):
    lines=path.read_text(encoding="utf8").splitlines()
    if lines[:3]!=["$MeshFormat","2.2 0 8","$EndMeshFormat"]:
        raise ValueError("source domain requires ASCII Gmsh 2.2")
    def section(name):
        start,end=lines.index("$"+name),lines.index("$End"+name)
        if lines.count("$"+name)!=1 or lines.count("$End"+name)!=1 or end-start-2!=int(lines[start+1]):
            raise ValueError("invalid source MSH section")
        return [v.split() for v in lines[start+2:end]]
    xyz={tuple(map(float,x)):i for i,x in enumerate(points)}
    if len(xyz)!=len(points):
        raise ValueError("ambiguous source coordinates")
    node_map,nodes,used={},{},set()
    for row in section("Nodes"):
        if len(row)!=4:
            raise ValueError("invalid source MSH node")
        tag=int(row[0]);p=tuple(map(float,row[1:]))
        if tag<=0 or tag in nodes or p not in xyz or xyz[p] in used:
            raise ValueError("source MSH node identity differs from metric")
        nodes[tag]=p;node_map[tag]=xyz[p];used.add(xyz[p])
    if len(nodes)!=len(points):
        raise ValueError("source MSH node count differs from metric")
    lookup={tuple(sorted(map(int,row))):i for i,row in enumerate(cells)}
    if len(lookup)!=len(cells):
        raise ValueError("duplicate metric cell identity")
    records,used_cells,all_elements={},set(),set()
    for row in section("Elements"):
        a=list(map(int,row));eid,kind,ntags=a[:3]
        if eid<=0 or eid in all_elements or ntags<1 or len(a)<3+ntags:
            raise ValueError("invalid source MSH element")
        all_elements.add(eid)
        if kind==2:
            continue
        if kind!=4 or a[3]!=region or len(a)!=3+ntags+4:
            raise ValueError("expected Tet4 and matching region")
        corners=tuple(a[3+ntags:])
        key=tuple(sorted(node_map[i] for i in corners))
        if key not in lookup or lookup[key] in used_cells:
            raise ValueError("source MSH cell identity differs from metric")
        used_cells.add(lookup[key]);records[eid]=(region,corners,lookup[key])
    if len(records)!=len(cells):
        raise ValueError("source MSH cell count differs from metric")
    return nodes,records


def cell_metrics(nodal,cells):
    """Convex arithmetic average of the four vertex SPD tensors."""
    m=np.asarray(nodal,dtype=float)
    if m.ndim!=3 or m.shape[1:]!=(3,3) or not np.isfinite(m).all() or not np.array_equal(m,m.transpose(0,2,1)):
        raise ValueError("expected finite symmetric nodal metric")
    if np.any(np.linalg.eigvalsh(m)<=0):
        raise ValueError("nodal metric must be SPD")
    result=m[cells].mean(axis=1)
    result=.5*(result+result.transpose(0,2,1))
    if not np.isfinite(result).all() or np.any(np.linalg.eigvalsh(result)<=0):
        raise ValueError("cell metric must be finite SPD")
    return result


def export(source,metric,destination):
    source=Path(source).resolve(strict=True)
    metric=Path(metric).resolve(strict=True)
    dest=Path(destination).absolute()
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    manifest=source/"manifest.json"
    report_path,metric_path=metric/"metric.json",metric/"metric.vtu"
    identity=_hash(manifest);report_hash=_hash(report_path);metric_hash=_hash(metric_path)
    recovered=load_json(report_path)
    if (recovered.get("format")!=1 or recovered.get("method")!="topology-local-quadratic-recovery"
            or recovered.get("source_manifest_sha256")!=identity
            or recovered.get("metric_sha256")!=metric_hash):
        raise ValueError("recovered metric is not bound to this source manifest")
    data=_load(source)
    if data[5] is not None:
        raise ValueError("anatomical interfaces require additional meshopt constraints")
    domain=recovered.get("domain")
    if domain not in ("all","fluid","solid") or (domain=="all" and set(data[2])!={10}):
        raise ValueError("invalid metric domain")
    points,cells,_,_=_domain(data,domain)
    region=20 if domain=="solid" else 10
    src=source/("solid.msh" if region==20 else "fluid.msh")
    src_hash=_hash(src)
    mesh=_read(metric_path)
    if (not np.array_equal(mesh.points,points) or [b.type for b in mesh.cells]!=["tetra"]
            or not np.array_equal(mesh.cells[0].data,cells)):
        raise ValueError("recovered geometry/topology differs from source")
    raw=np.asarray(mesh.point_data["Metric_per_m2"],float)
    if raw.shape!=(len(points),9):
        raise ValueError("recovered nodal tensor count mismatch")
    m=cell_metrics(raw.reshape(-1,3,3),cells)
    nodes,records=_msh_records(src,points,cells,region)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dest.parent,prefix=".eonmesh-pde-metric-") as tmp:
        stage=Path(tmp)/"publish";stage.mkdir()
        deck=stage/"metric.eonmetric"
        with deck.open("x",encoding="ascii") as out:
            out.write(f"EONMETRIC 1\nnodes {len(nodes)}\n")
            for i,x in sorted(nodes.items()):
                out.write(str(i)+" "+" ".join(format(v,".17g") for v in x)+"\n")
            out.write(f"cells {len(records)}\n")
            for i,(tag,corners,j) in sorted(records.items()):
                out.write(" ".join(map(str,(i,tag,*corners)))+" "+
                          " ".join(format(v,".17g") for v in m[j].ravel())+"\n")
            out.write("end\n")
        shutil.copyfile(src,stage/"mesh.msh")
        if (_hash(manifest)!=identity or _hash(report_path)!=report_hash or
                _hash(metric_path)!=metric_hash or _hash(src)!=src_hash or _hash(stage/"mesh.msh")!=src_hash):
            raise ValueError("source or recovered metric changed during export")
        spectrum=np.linalg.eigvalsh(m)
        report={"protocol":1,"domain":domain,"nodes":len(nodes),"cells":len(records),
                "source_manifest_sha256":identity,"mesh_sha256":src_hash,
                "recovery_report_sha256":report_hash,"nodal_metric_sha256":metric_hash,
                "metric_deck_sha256":_hash(deck),"interpolation":"arithmetic vertex SPD mean",
                "eigenvalue_range_per_m2":[float(spectrum.min()),float(spectrum.max())],
                "scope":"frozen metric for fixed-topology r-adaptation; no field or restart transfer"}
        _write_json(stage/"report.json",report)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        stage.rename(dest)
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("metric",type=Path)
    parser.add_argument("-o","--out",type=Path,required=True)
    a=parser.parse_args(argv)
    print(json.dumps(export(a.source,a.metric,a.out),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
