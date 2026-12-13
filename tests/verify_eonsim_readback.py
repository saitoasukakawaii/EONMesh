"""Cross-repository acceptance of generated meshes, not a flow/FSI solve."""
import argparse
import json
import math
import subprocess
from pathlib import Path

from eonmesh.bundle import build, check


def verify(reader, bundle, output, mode, quality):
    fsi = mode == "fsi"
    tags = [str(k) for k in quality["patches"] if int(k)==2 or int(k)>=100]
    result = subprocess.run([str(reader), mode, str(bundle), str(output), *tags],
                            check=True, capture_output=True, text=True, timeout=180)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix(".txt").write_text(result.stdout, encoding="utf8")
    rows = [line.split() for line in result.stdout.splitlines() if line.strip()]
    regions = {v[1]:(int(v[2]),float(v[3])) for v in rows if v[0]=="region"}
    patches = {v[1]:(int(v[2]),float(v[3])) for v in rows if v[0]=="patch"}
    expected_regions = {k:v for k,v in quality["regions"].items()
                        if fsi or k==("20" if mode=="solid" else "10")}
    expected_patches = {k:v for k,v in quality["patches"].items()
                        if (fsi and k not in ("3","13")) or
                        (not fsi and v["domain"]==("solid" if mode=="solid" else "fluid"))}
    assert regions.keys()==expected_regions.keys()
    assert patches.keys()==expected_patches.keys()
    for k,(count,volume) in regions.items():
        v=expected_regions[k]
        assert count==v["tetrahedra"] and math.isclose(volume,v["volume"]["sum"],rel_tol=1e-10)
    for k,(count,area) in patches.items():
        v=expected_patches[k]
        assert count==v["triangles"] and math.isclose(area,v["area_m2"],rel_tol=1e-10)
    if mode!="solid":
        assert int(next(v[1] for v in rows if v[0]=="nodes"))==quality["points"]
        p=[v for v in rows if v[0]=="partition"]
        assert [int(v[1]) for v in p]==[1,2,4]
        assert all(int(v[2])==quality["tetrahedra"] and int(v[3])==quality["points"]
                   and int(v[4])==quality["exterior_faces"] for v in p)
    print(mode, bundle.name, "PASS")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("reader",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--pde-bundle",type=Path)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    for mode in ("cfd","fsi"):
        g={"type":"tube","stations":[{"x":0,"radius":2},{"x":4,"radius":2}],
           "axial_size":1,"sectors":12,"radial_layers":2}
        if mode=="fsi":
            for s in g["stations"]: s["thickness"]=0.5
            g["wall_layers"]=2
        cfg={"version":1,"units":"mm","geometry":g}
        recipe=a.output/(mode+".json")
        recipe.write_text(json.dumps(cfg),encoding="utf8")
        bundle=a.output/mode
        build(recipe,bundle)
        q=check(bundle)
        verify(a.reader,bundle,a.output/(mode+"-native"),mode,q)
        if mode=="fsi":
            verify(a.reader,bundle,a.output/"solid-readback","solid",q)
    if a.pde_bundle:
        verify(a.reader,a.pde_bundle,a.output/"pde-native","fsi",check(a.pde_bundle))
    print("CFD/FSI mesh ingestion and native partition readback passed; no physical solve claimed.")


if __name__=="__main__":
    main()
