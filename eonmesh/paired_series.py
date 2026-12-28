"""Native FSI PVD/PVTU reader. Only data files next to the index are opened."""
from pathlib import Path
import xml.etree.ElementTree as ET

import meshio
import numpy as np


def neighbor(parent, filename, suffixes):
    if (not filename or Path(filename).name!=filename or "/" in filename or "\\" in filename
            or ":" in filename or Path(filename).suffix.lower() not in suffixes):
        raise ValueError("expected a local VTK piece")
    path=(parent/filename).resolve(strict=True)
    if path.parent!=parent.resolve() or not path.is_file():
        raise ValueError("VTK piece escapes its data directory")
    return path


def _index(path):
    path=Path(path).resolve(strict=True)
    if path.stat().st_size>16*1024**2:
        raise ValueError("VTK index is too large")
    root=ET.parse(path).getroot()
    if root.tag!="VTKFile":
        raise ValueError("expected a native VTK index")
    return root


def time_series(path):
    path=Path(path)
    entries=[]
    for item in _index(path).findall("./Collection/DataSet"):
        t=float(item.attrib["timestep"])
        if not np.isfinite(t) or t<0 or entries and t<=entries[-1][0]:
            raise ValueError("invalid PVD time sequence")
        entries.append((t,neighbor(path.parent,item.attrib["file"],{".vtu",".pvtu"})))
    if not entries:
        raise ValueError("empty PVD file")
    return entries


def paired_fluid_solid(path):
    index=Path(path)
    if index.stem.endswith("_solid"):
        index=index.with_name(index.stem[:-6]+".pvd")
    fluid=time_series(index)
    solid=time_series(index.with_name(index.stem+"_solid.pvd"))
    if len(fluid)!=len(solid) or any(t!=u for (t,_),(u,_) in zip(fluid,solid)):
        raise ValueError("fluid and tissue time indices differ")
    return [(t,f,s) for (t,f),(_,s) in zip(fluid,solid)]


def read_field(path):
    """Merge owned cells, require one authoritative copy of each point.

    Compact out inactive joined-domain nodes so that zero-filled fields from
    the other physics cannot affect plotted extrema or distributions.
    """
    path=Path(path)
    if path.suffix.lower()==".pvtu":
        pieces=[neighbor(path.parent,item.attrib["Source"],{".vtu"})
                for item in _index(path).findall("./PUnstructuredGrid/Piece")]
        if not pieces or len(pieces)!=len(set(pieces)):
            raise ValueError("empty or repeated MPI piece")
    else:
        pieces=[path]
    models=[meshio.read(file) for file in pieces]
    if len(models)==1 and ("mesh_node_id" not in models[0].point_data or "tetra" not in models[0].cells_dict):
        return models[0]
    names=set(models[0].point_data)
    if (not {"mesh_node_id","owner"}<=names or
        any(set(m.point_data)!=names or set(m.cells_dict)-{"tetra"} for m in models)):
        raise ValueError("incompatible MPI fields or non-Tet4 mesh")
    xyz=np.concatenate([m.points for m in models])
    data={name:np.concatenate([m.point_data[name] for m in models]) for name in names}
    node=data["mesh_node_id"].reshape(-1)
    rank=np.repeat(np.arange(len(models)),[len(m.points) for m in models])
    owner=data["owner"].reshape(-1)
    if node.dtype.kind not in "iu" or owner.dtype.kind not in "iu" or len(node)!=len(xyz):
        raise ValueError("invalid MPI node identity")
    owned=np.flatnonzero(rank==owner)
    owned=owned[np.argsort(node[owned])]
    ids=node[owned]
    mapping=np.searchsorted(ids,node)
    if (not len(ids) or np.any(np.diff(ids)<=0) or np.any(mapping>=len(ids))
            or not np.array_equal(ids[mapping],node)):
        raise ValueError("missing or duplicate MPI owner")
    if not np.allclose(xyz,xyz[owned[mapping]],atol=1e-12,rtol=1e-12):
        raise ValueError("inconsistent MPI point coordinates")
    for name,field in data.items():
        if not np.allclose(field,field[owned[mapping]],atol=1e-12,rtol=1e-12):
            raise ValueError("inconsistent MPI field "+name)
    offset=0
    cells=[]
    elements=[]
    tags=[]
    for m in models:
        connectivity=m.get_cells_type("tetra")
        if connectivity.size and (connectivity.min()<0 or connectivity.max()>=len(m.points)):
            raise ValueError("invalid local point index")
        cells.append(mapping[offset+connectivity])
        elements.append(m.get_cell_data("mesh_element_id","tetra"))
        tags.append(m.get_cell_data("physical_tag","tetra"))
        offset+=len(m.points)
    element=np.concatenate(elements)
    tets=np.concatenate(cells)
    if len(np.unique(element))!=len(element) or len(np.unique(np.sort(tets,axis=1),axis=0))!=len(tets):
        raise ValueError("duplicate or ghost tetrahedra in owned output")
    active,index=np.unique(tets.ravel(),return_inverse=True)
    take=owned[active]
    order=np.argsort(element)
    points={name:data[name][take] for name in sorted(data)}
    return meshio.Mesh(xyz[take],[("tetra",index.reshape(-1,4)[order])],point_data=points,
                       cell_data={"mesh_element_id":[element[order]],"physical_tag":[np.concatenate(tags)[order]]})
