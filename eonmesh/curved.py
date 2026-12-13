"""Gmsh complete Q2/Q3 Hex exchange with the native EONHEX optimizer."""
import json
import math
import os
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .cad import _LOCK
from .bundle import _hash
from .pdeopt import _invoke, _launcher


@contextmanager
def _model(path):
    try:
        import gmsh
    except (ImportError, OSError) as exc:
        raise RuntimeError("curved exchange requires eonmesh[cad] and libGLU") from exc
    with _LOCK:
        if gmsh.isInitialized():
            raise RuntimeError("curved exchange requires an independent Gmsh session")
        gmsh.initialize(readConfigFiles=False, interruptible=False)
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.open(str(path))
            yield gmsh
        except (ValueError, RuntimeError, OSError):
            raise
        except Exception as exc:
            raise ValueError(f"Gmsh curved exchange failed: {exc}") from exc
        finally:
            gmsh.finalize()


def tensor_order(mesh, kind, degree, dim):
    """Gmsh slot -> equispaced tensor coordinates; no copied permutation."""
    _, actual_dim, p, count, reference, corners = mesh.getElementProperties(kind)
    n = degree + 1
    if (actual_dim, p, count, corners) != (dim, degree, n**dim, 2**dim):
        raise ValueError("expected complete Q2/Q3 Hex or Quad")
    ref = np.asarray(reference, dtype=float).reshape(count, dim)
    lo, hi = ref.min(axis=0), ref.max(axis=0)
    if not np.isfinite(ref).all() or np.any(hi <= lo):
        raise ValueError("invalid tensor reference nodes")
    q = (ref - lo) * degree / (hi - lo)
    ijk = np.rint(q).astype(int)
    result = [tuple(map(int,v)) for v in ijk]
    if np.max(np.abs(q - ijk)) > 1e-10 or len(set(result)) != count:
        raise ValueError("unexpected Gmsh tensor grid")
    corners2 = [(0,0),(degree,0),(degree,degree),(0,degree)]
    expected = corners2 if dim == 2 else [(*xy,z) for z in (0,degree) for xy in corners2]
    if result[:2**dim] != expected:
        raise ValueError("unexpected Gmsh corner ordering")
    return result


def _snapshot(gmsh):
    model, mesh = gmsh.model, gmsh.model.mesh
    ids, coords, _ = mesh.getNodes()
    points = {int(i): tuple(map(float, x)) for i,x in zip(ids, np.asarray(coords).reshape(-1,3))}
    if len(points)!=len(ids) or not all(i>0 and all(map(math.isfinite,x)) for i,x in points.items()):
        raise ValueError("invalid or duplicate Gmsh node IDs")
    groups = {(int(d),int(t)): (model.getPhysicalName(d,t),
              tuple(sorted(map(int,model.getEntitiesForPhysicalGroup(d,t)))))
              for d,t in model.getPhysicalGroups()}
    records = {}
    for dim, entity in model.getEntities():
        dim, entity = int(dim), int(entity)
        tags = tuple(sorted(map(int,model.getPhysicalGroupsForEntity(dim,entity))))
        kinds, blocks, connectivity = mesh.getElements(dim,entity)
        for kind, eids, flat in zip(kinds,blocks,connectivity):
            count = mesh.getElementProperties(int(kind))[3]
            if len(flat)!=len(eids)*count:
                raise ValueError("Gmsh connectivity width mismatch")
            for eid, nodes in zip(eids,np.asarray(flat).reshape(-1,count)):
                eid, nodes = int(eid), tuple(map(int,nodes))
                if eid<=0 or eid in records or not set(nodes)<=points.keys():
                    raise ValueError("invalid Gmsh element identity")
                records[eid] = (dim,entity,int(kind),tags,nodes)
    return points, groups, records


def _key(corners, q, p):
    """Orientation-independent native reduced face-entity key."""
    terms=[]
    for tag, v in zip(corners,[(0,0),(p,0),(p,p),(0,p)]):
        weight=math.prod(p-x if bit==0 else x for x,bit in zip(q,v))
        if weight:
            terms.append((tag,weight))
    divisor=math.gcd(*(w for _,w in terms))
    terms.sort()
    return (sum(0<x<p for x in q),0,
            tuple(t for t,_ in terms)+(0,)*(8-len(terms)),
            tuple(w//divisor for _,w in terms)+(0,)*(8-len(terms)))


def _corner_mesh(path, points, groups, records, p):
    kinds={2:10 if p==2 else 36,3:12 if p==2 else 92}
    chosen={i:r for i,r in records.items() if r[0] in (2,3)}
    if {r[0] for r in chosen.values()}!={2,3}:
        raise ValueError("high-order Hex volumes and tagged exterior quadrangles required")
    for d,_,kind,tags,nodes in chosen.values():
        if kind!=kinds[d] or len(tags)!=1 or tags[0]<=0 or len(set(nodes))!=len(nodes):
            raise ValueError("mixed, incomplete or untagged high-order mesh is unsupported")
    corners=sorted({n for r in chosen.values() for n in r[4][:2**r[0]]})
    names=[(d,t,name) for (d,t),(name,_) in groups.items() if d in (2,3) and name]
    with path.open("x",encoding="utf8") as out:
        out.write("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n")
        if names:
            out.write(f"$PhysicalNames\n{len(names)}\n")
            for d,t,name in names:
                if any(c in name for c in "\n\r\\\""):
                    raise ValueError("unsupported escaped physical name")
                out.write(f'{d} {t} "{name}"\n')
            out.write("$EndPhysicalNames\n")
        out.write(f"$Nodes\n{len(corners)}\n")
        for tag in corners:
            out.write(str(tag)+" "+" ".join(format(v,".17g") for v in points[tag])+"\n")
        out.write(f"$EndNodes\n$Elements\n{len(chosen)}\n")
        for eid,(d,entity,_,tags,nodes) in sorted(chosen.items()):
            out.write(f"{eid} {3 if d==2 else 5} 2 {tags[0]} {entity} "+
                      " ".join(map(str,nodes[:2**d]))+"\n")
        out.write("$EndElements\n")
    return chosen


def _native(path,p):
    rows=path.read_text(encoding="utf8").splitlines()
    if len(rows)<6 or rows[:2]!=["EONHEX 1",f"degree {p}"] or rows[-1]!="end":
        raise ValueError("invalid EONHEX header")
    label,count=rows[2].split()
    n=int(count)
    if label!="nodes" or n<=0 or n>len(rows)-6:
        raise ValueError("invalid EONHEX node count")
    nodes={}
    for line in rows[3:3+n]:
        r=line.split()
        if len(r)!=22:
            raise ValueError("invalid EONHEX node record")
        key=tuple(map(int,r[:19]))
        pos=tuple(map(float,r[19:]))
        if key[0] in nodes or not all(map(math.isfinite,pos)):
            raise ValueError("invalid EONHEX stable ID or coordinate")
        nodes[key[0]]=(key,pos)
    cursor=3+n
    sections=[]
    for name,width in (("cells",(p+1)**3),("faces",(p+1)**2)):
        label,count=rows[cursor].split()
        count=int(count)
        if label!=name or count<1 or cursor+count+1>=len(rows):
            raise ValueError("invalid EONHEX element section")
        section={}
        for line in rows[cursor+1:cursor+1+count]:
            v=tuple(map(int,line.split()))
            if len(v)!=width+2 or v[0] in section or len(set(v[2:]))!=width or not set(v[2:])<=nodes.keys():
                raise ValueError("invalid EONHEX connectivity")
            section[v[0]]=(v[1],v[2:])
        sections.append(section)
        cursor+=count+1
    if cursor!=len(rows)-1:
        raise ValueError("unexpected EONHEX records")
    return nodes,*sections


def _map(mesh,p,records,native):
    native_nodes,cells,faces=native
    if set(cells)!={i for i,r in records.items() if r[0]==3} or set(faces)!={i for i,r in records.items() if r[0]==2}:
        raise ValueError("Gmsh/native cell or face identity mismatch")
    order={k:tensor_order(mesh,k,p,d) for d,k in {(r[0],r[2]) for r in records.values()}}
    native_to_source={}
    source_to_native={}
    n=p+1
    regions={}
    for eid,(tag,dofs) in cells.items():
        d,_,kind,tags,source=records[eid]
        if d!=3 or tags!=(tag,):
            raise ValueError("native cell physical group mismatch")
        for q,source_id in zip(order[kind],source):
            native_id=dofs[q[0]+n*(q[1]+n*q[2])]
            if (native_to_source.setdefault(native_id,source_id)!=source_id or
                    source_to_native.setdefault(source_id,native_id)!=native_id):
                raise ValueError("nonconforming Gmsh high-order volume trace")
            regions.setdefault(source_id,set()).add(tag)
    if set(native_to_source)!=set(native_nodes):
        raise ValueError("native node mapping incomplete")
    locked=set()
    for eid,(tag,dofs) in faces.items():
        d,_,kind,tags,source=records[eid]
        if d!=2 or tags!=(tag,) or set(native_to_source[i] for i in dofs)!=set(source):
            raise ValueError("native/Gmsh exterior face mismatch")
        for q,source_id in zip(order[kind],source):
            key,_=native_nodes[source_to_native[source_id]]
            if (key[1],key[2],key[3:11],key[11:19])!=_key(source[:4],q,p):
                raise ValueError("nonconforming Gmsh high-order face ordering")
        locked.update(source)
    locked.update(i for i,v in regions.items() if len(v)>1)
    return native_to_source,locked


def _write_native(path,p,nodes,cells,faces):
    with path.open("x",encoding="utf8") as out:
        out.write(f"EONHEX 1\ndegree {p}\nnodes {len(nodes)}\n")
        for key,pos in nodes.values():
            out.write(" ".join(map(str,key))+" "+" ".join(format(v,".17g") for v in pos)+"\n")
        for name,section in (("cells",cells),("faces",faces)):
            out.write(f"{name} {len(section)}\n")
            for i,(tag,dofs) in section.items():
                out.write(" ".join(map(str,(i,tag,*dofs)))+"\n")
        out.write("end\n")


def optimize(source,output,*,degree,iterations=30,matrix_free=False,timeout=240,ranks=1):
    """Publish geometry-only MSH4.1 and native identity/quality receipts."""
    source=Path(source).resolve(strict=True)
    output=Path(output).absolute()
    if source.suffix.lower()!=".msh" or output.exists() or output.is_symlink():
        raise ValueError("require .msh input and a new output directory")
    if type(degree) is not int or degree not in (2,3):
        raise ValueError("degree must be 2 or 3")
    if type(iterations) is not int or not 1<=iterations<=10000 or type(matrix_free) is not bool:
        raise ValueError("invalid curved optimizer controls")
    if type(ranks) is not int or not 1<=ranks<=64:
        raise ValueError("curved ranks must be an integer in [1,64]")
    if not math.isfinite(timeout) or not 0<timeout<=420:
        raise ValueError("invalid curved optimizer timeout")
    executable=shutil.which(os.environ.get("EONSIM_MESHOPT_HEX","eonsim-meshopt-hex"))
    if executable is None:
        raise ValueError("install eonsim-meshopt-hex or set EONSIM_MESHOPT_HEX")
    executable=str(Path(executable).resolve(strict=True))
    if _invoke([executable,"--version"],15)!="eonsim-meshopt-hex EONHEX 1":
        raise ValueError("incompatible curved optimizer protocol")
    source_hash,backend_hash=_hash(source),_hash(Path(executable))
    launcher=_launcher() if ranks>1 else None
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix="eonhex-",dir=output.parent) as temp:
        root=Path(temp)
        stage=root/"publish"
        stage.mkdir()
        with _model(source) as gmsh:
            points,groups,records=_snapshot(gmsh)
            corner=root/"topology.msh"
            selected=_corner_mesh(corner,points,groups,records,degree)
            args=[executable,"--topology",str(corner),"--degree",str(degree)]
            initial=root/"initial"
            _invoke([*args,"--initialize-only","--output",str(initial)],timeout)
            native=_native(initial/"geometry.eonhex",degree)
            mapping,locked=_map(gmsh.model.mesh,degree,selected,native)
            native_nodes,cells,faces=native
            if ranks>len(cells):
                raise ValueError("curved rank count exceeds Hex cell count")
            curved={i:(key,points[mapping[i]]) for i,(key,_) in native_nodes.items()}
            deck=root/"input.eonhex"
            _write_native(deck,degree,curved,cells,faces)
            solved=root/"solved"
            command=[*args,"--geometry-in",str(deck),"--iterations",str(iterations),
                     "--matrix-free",str(int(matrix_free)),"--output",str(solved)]
            if launcher is not None:
                command=[str(launcher),"-n",str(ranks),*command,
                         "--partition-dir",str(root/"partitions")]
            _invoke(command,timeout)
            updated,new_cells,new_faces=_native(solved/"geometry.eonhex",degree)
            if new_cells!=cells or new_faces!=faces or list(updated)!=list(curved):
                raise ValueError("optimizer changed native identity or topology")
            expected=dict(points)
            for i,(key,pos) in updated.items():
                source_id=mapping[i]
                if key!=curved[i][0] or (source_id in locked and pos!=points[source_id]):
                    raise ValueError("optimizer changed entity key or locked geometry")
                if pos!=points[source_id]:
                    _,param,_,_=gmsh.model.mesh.getNode(source_id)
                    if len(param):
                        raise ValueError("moving parametrized nodes requires CAD-aware projection")
                    gmsh.model.mesh.setNode(source_id,list(pos),[])
                expected[source_id]=pos
            report=json.loads((solved/"report.json").read_text())
            actual_ranks=report.get("ranks",1)
            if (type(actual_ranks) is not int or actual_ranks!=ranks or
                    report.get("protocol")!=1 or report.get("degree")!=degree or
                    report.get("nodes")!=len(curved) or report.get("cells")!=len(cells) or
                    not math.isfinite(report["after"]["certified_minimum"]) or
                    report["after"]["certified_minimum"]<=0 or
                    not all(math.isfinite(report[k]) for k in ("energy_before","energy_after")) or
                    report["energy_after"]>report["energy_before"]+1e-12*max(1.,abs(report["energy_before"]))):
                raise ValueError("invalid curved optimization receipt")
            gmsh.option.setNumber("Mesh.MshFileVersion",4.1)
            gmsh.option.setNumber("Mesh.Binary",0)
            gmsh.option.setNumber("Mesh.SaveAll",1)
            gmsh.write(str(stage/"optimized.msh"))
        with _model(stage/"optimized.msh") as gmsh:
            actual,new_groups,new_records=_snapshot(gmsh)
            if new_groups!=groups or new_records!=records or actual.keys()!=expected.keys():
                raise ValueError("Gmsh export changed identities, groups or connectivity")
            for i,pos in actual.items():
                if any(abs(a-b)>16*max(math.ulp(a),math.ulp(b)) for a,b in zip(pos,expected[i])):
                    raise ValueError("Gmsh export coordinate roundtrip mismatch")
        shutil.copyfile(corner,stage/"topology.msh")
        shutil.copyfile(solved/"geometry.eonhex",stage/"geometry.eonhex")
        shutil.copyfile(deck,stage/"input.eonhex")
        if (_hash(source)!=source_hash or _hash(Path(executable))!=backend_hash):
            raise ValueError("curved source or backend changed during optimization")
        report.update(source_sha256=source_hash, backend_sha256=backend_hash,
                      ranks=ranks, gmsh_nodes=len(points),locked_nodes=len(locked),format="MSH4.1",
                      input_eonhex_sha256=_hash(stage/"input.eonhex"),
                      output_eonhex_sha256=_hash(stage/"geometry.eonhex"),
                      topology_sha256=_hash(stage/"topology.msh"),
                      optimized_msh_sha256=_hash(stage/"optimized.msh"))
        (stage/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        if output.exists() or output.is_symlink():
            raise ValueError("output path appeared during optimization")
        stage.rename(output)
    return report
