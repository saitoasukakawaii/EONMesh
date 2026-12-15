"""Cross-repository acceptance of generated meshes, not a flow/FSI solve."""
import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np

from eonmesh.bundle import build, check
from eonmesh.wall_refinement import refine_wall, cylinder_projector
from wall_case import square_tube, cylinder_rings
from eonmesh.bifurcation import refine_junction
from branch_case import duct, tree_paths, cross_paths, narrowed_tree
from eonmesh.centerline_tree import refine_from_centerlines
from eonmesh.transition_msh import write_transition_msh
from eonmesh.vessel_transition import optimize_vessel_transition
from eonmesh.curved_vessel import curved_vessel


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


def make_transition_case(directory):
    """Analytic prism and box joined across a planar FSI transition."""
    n = 8
    points = [(x, y, k) for k in range(n+1)
              for x, y in ((0,0), (1,0), (0,1), (0,-1), (1,-1))]
    tets, wedges, pyramids, boundary = [], [], [], []
    for k in range(n):
        a,b,c,d,e,A,B,C,D,E = range(5*k, 5*k+10)
        center = len(points)
        points.append((.5, -.5, k+.5))
        wedges.append((a,b,c,A,B,C))
        pyramids.append((a,b,B,A,center))
        boundary.extend([((b,c,C,B),14), ((c,a,A,C),14)])
        # Use a fixed A-E diagonal on both copies of a horizontal face.
        for face, tag in (((d,e,E,D),4), ((e,b,B,E),4), ((a,d,D,A),4),
                          ((a,b,e,d),1 if k == 0 else None),
                          ((A,D,E,B),2 if k == n-1 else None)):
            u,v,w,x = face
            tets.extend([(center,u,v,w), (center,u,w,x)])
            if tag is not None:
                boundary.extend([((u,v,w),tag), ((u,w,x),tag)])
        if k == 0:
            boundary.append(((a,b,c),11))
        if k == n-1:
            boundary.append(((A,B,C),12))
    write_transition_msh(directory, np.asarray(points)*.001, tets=tets,
                         wedges=wedges, pyramids=pyramids, boundary=boundary,
                         regions=[10]*len(tets)+[20]*n+[10]*n)
    # Closed-form expectations independent of the mesh quality kernels.
    patches = {1:(2,1.), 2:(2,1.), 4:(6*n,3*n), 11:(1,.5), 12:(1,.5),
               14:(4*n,n*(1+math.sqrt(2)))}
    return dict(points=5*(n+1)+n, tetrahedra=15*n, exterior_faces=10*n+6,
                regions={"10":dict(tetrahedra=12*n, volume={"sum":n*1e-9}),
                         "20":dict(tetrahedra=3*n, volume={"sum":n*.5e-9})},
                patches={str(tag):dict(triangles=count, area_m2=area*1e-6)
                         for tag,(count,area) in patches.items()})


def make_stenosis_case(directory, fluid_layers=1, solid_layers=1):
    """Regular polygon frusta with a half-radius throat, in metres."""
    n = 12
    radii = np.array([2.,2.,1.5,1.,1.5,2.,2.]) * .001
    dz = .001
    phase = 2*np.pi*np.arange(n)/n
    rings = np.array([np.column_stack((r*np.cos(phase), r*np.sin(phase), np.full(n,k*dz)))
                      for k,r in enumerate(radii)])
    mesh, trial = optimize_vessel_transition(
        rings, core_fractions=[.55,.65,.7,.8], wall_fraction=.2,
        fluid_layers=fluid_layers, solid_layers=solid_layers, fluid_growth=1.4, solid_growth=1.2)
    assert trial["min_fluid_wedge_quality"] >= trial["trials"][2]["min_fluid_wedge_quality"]
    directory.with_suffix(".json").write_text(json.dumps(trial, allow_nan=False), encoding="utf8")
    write_transition_msh(directory, **mesh)
    # Analytic polygon frusta, independent of the generated cells.
    area = n*math.sin(2*math.pi/n)/2
    a, b = radii[:-1], radii[1:]
    volume = float(area*dz*np.sum(a*a+a*b+b*b)/3)
    slant = np.hypot(dz, 1.2*(b-a)*math.cos(math.pi/n))
    exterior = float(n*math.sin(math.pi/n)*np.sum(1.2*(a+b)*slant))
    cap = float(area*radii[0]**2)
    count = n*(len(radii)-1)
    fluid_cap, solid_cap = (1+2*fluid_layers)*n, 2*solid_layers*n
    patches = {1:(fluid_cap,cap), 2:(fluid_cap,cap),
               11:(solid_cap,.44*cap), 12:(solid_cap,.44*cap), 14:(2*count,exterior)}
    fluid_count, solid_count = 3*fluid_cap*(len(radii)-1), 3*solid_cap*(len(radii)-1)
    return dict(points=((1+fluid_layers+solid_layers)*n+1)*len(radii),
                tetrahedra=fluid_count+solid_count, exterior_faces=2*(fluid_cap+solid_cap+count),
                regions={"10":dict(tetrahedra=fluid_count, volume={"sum":volume}),
                         "20":dict(tetrahedra=solid_count, volume={"sum":.44*volume})},
                patches={str(tag):dict(triangles=num, area_m2=value)
                         for tag,(num,value) in patches.items()})


def make_bend_case(directory):
    """Faceted quarter torus with independent sector volume and trapezoid areas."""
    n, steps = 12, 12
    radius, tube = .012, .002
    delta = math.pi/(2*steps)
    angles = np.arange(steps+1)*delta
    radial = np.column_stack((np.cos(angles), np.sin(angles), np.zeros_like(angles)))
    phase = np.arange(n)*2*np.pi/n
    centers = radius*radial
    rings = centers[:,None] + tube*(-radial[:,None]*np.cos(phase)[None,:,None]
                                    + np.sin(phase)[None,:,None]*[0,0,1])
    mesh, _ = curved_vessel(rings, centers=centers, wall_fraction=.2)
    write_transition_msh(directory, **mesh)
    cap = .5*n*tube**2*math.sin(2*math.pi/n)
    volume = cap*radius*steps*math.sin(delta)
    # Opposite edges of each outer trapezoid are azimuthal chords.
    rho = radius - 1.2*tube*np.cos(phase)
    height = np.hypot(np.diff(rho, append=rho[0])*math.cos(delta/2),
                      1.2*tube*np.diff(np.sin(phase), append=0.))
    exterior = steps*math.sin(delta/2)*float(((rho+np.roll(rho,-1))*height).sum())
    count = n*steps
    patches = {1:(3*n,cap), 2:(3*n,cap), 11:(2*n,.44*cap), 12:(2*n,.44*cap),
               14:(2*count,exterior)}
    return dict(points=(3*n+1)*(steps+1), tetrahedra=15*count, exterior_faces=10*n+2*count,
                regions={"10":dict(tetrahedra=9*count, volume={"sum":volume}),
                         "20":dict(tetrahedra=6*count, volume={"sum":.44*volume})},
                patches={str(tag):dict(triangles=num, area_m2=value)
                         for tag,(num,value) in patches.items()})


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
    wall = a.output / "wall-refined"
    mesh, info = refine_wall(*square_tube(), target_size=.0012, max_edges=8,
                             min_height=.0009, min_quality=.5)
    assert info["after"]["interface_nodes"] == 48 and info["after"]["wall_faces"] == 80
    (a.output/"wall-refined.json").write_text(json.dumps(info, allow_nan=False), encoding="utf8")
    write_transition_msh(wall, **mesh)
    # Four 1 mm axial intervals. Eight diagonal splits each add two
    # tetrahedra per material. Exterior patches retain the original grid.
    patches = {1:(8,4), 2:(8,4), 11:(24,12), 12:(24,12), 14:(128,64)}
    expected = dict(points=133, tetrahedra=416, exterior_faces=192,
                    regions={"10":dict(tetrahedra=112, volume={"sum":16e-9}),
                             "20":dict(tetrahedra=304, volume={"sum":48e-9})},
                    patches={str(k):dict(triangles=n, area_m2=area*1e-6)
                             for k,(n,area) in patches.items()})
    verify(a.reader, wall, a.output / "wall-refined-native", "fsi", expected)
    projected = a.output / "projected"
    tube, _ = curved_vessel(cylinder_rings(), wall_fraction=.3)
    mesh, info = refine_wall(
        tube["points"], tube["tets"], tube["regions"], tube["boundary"],
        target_size=.0013, max_edges=8, min_height=.0004, max_displacement=.00012,
        project=cylinder_projector([0,0,0], [0,0,1], .002))
    assert info["after"]["interface_nodes"] == 68 and len(info["splits"]) == 8
    (a.output/"projected.json").write_text(json.dumps(info, allow_nan=False), encoding="utf8")
    write_transition_msh(projected, **mesh)
    # Each projected diagonal adds one rectangular pyramid to the fluid.
    chord = 4*math.sin(math.pi/12)
    gain = 8*chord*2*(1-math.cos(math.pi/12))/3
    patches = {1:(36,12), 2:(36,12), 11:(24,8.28), 12:(24,8.28), 14:(96,48*1.3*chord)}
    added = np.concatenate([s["cells"] for s in info["splits"]])
    counts = tube["regions"][added]
    expected = dict(points=193, tetrahedra=720+len(added), exterior_faces=216,
                    regions={"10":dict(tetrahedra=432+sum(counts==10), volume={"sum":(48+gain)*1e-9}),
                             "20":dict(tetrahedra=288+sum(counts==20), volume={"sum":(33.12-gain)*1e-9})},
                    patches={str(k):dict(triangles=n, area_m2=area*1e-6)
                             for k,(n,area) in patches.items()})
    verify(a.reader, projected, a.output / "projected-native", "fsi", expected)
    transition = a.output / "transition"
    expected = make_transition_case(transition)
    verify(a.reader, transition, a.output / "transition-native", "fsi", expected)
    stenosis = a.output / "stenosis"
    expected = make_stenosis_case(stenosis)
    verify(a.reader, stenosis, a.output / "stenosis-native", "fsi", expected)
    layered = a.output / "layered"
    expected = make_stenosis_case(layered, fluid_layers=3, solid_layers=2)
    verify(a.reader, layered, a.output / "layered-native", "fsi", expected)
    bend = a.output / "bend"
    expected = make_bend_case(bend)
    verify(a.reader, bend, a.output / "bend-native", "fsi", expected)
    branch = a.output / "junction"
    mesh, stats = refine_junction(*duct(), radius=.002, max_edges=10)
    write_transition_msh(branch, **mesh)
    # 56 cubic millimetres, three 2x2 mm caps, exterior area 120 mm^2.
    patches = {str(k):dict(domain="fluid", triangles=8, area_m2=4e-6)
               for k in (1,101,102)}
    patches["3"] = dict(domain="fluid", triangles=216, area_m2=108e-6)
    count = 336 + sum(len(entry["cells"]) for entry in stats["splits"])
    expected = dict(points=135+len(stats["splits"]), tetrahedra=count, exterior_faces=240,
                    regions={"10":dict(tetrahedra=count, volume={"sum":56e-9})}, patches=patches)
    verify(a.reader, branch, a.output / "junction-native", "cfd", expected)
    tree = a.output / "tree"
    mesh, stats = refine_junction(*duct(tree=True), radius=.003, max_edges=4,
                                  outlet_tree=(101, (102, 103)))
    inferred, auto = refine_from_centerlines(*duct(tree=True), tree_paths(),
                                             radius_tolerance=0., radius=.003, match_tolerance=.0001, max_edges=4)
    assert auto["outlet_tree"] == (101, (102, 103))
    for field in ("points", "tets", "regions"):
        np.testing.assert_array_equal(mesh[field], inferred[field])
    assert auto["lumen_audit"]["segments_by_outlet"] == {"101":2, "102":3, "103":3}
    assert auto["lumen_audit"]["radius_clearance"]["checked_segments"] == 8
    (a.output/"tree-inference.json").write_text(json.dumps(auto, allow_nan=False), encoding="utf8")
    write_transition_msh(tree, **inferred)
    # Footprint 48 mm² and perimeter 52 mm, extruded through 2 mm.
    patches = {str(k):dict(domain="fluid", triangles=8, area_m2=4e-6)
               for k in (1,101,102,103)}
    patches["3"] = dict(domain="fluid", triangles=368, area_m2=184e-6)
    count = 576 + sum(len(entry["cells"]) for entry in stats["splits"])
    expected = dict(points=225+len(stats["splits"]), tetrahedra=count, exterior_faces=400,
                    regions={"10":dict(tetrahedra=count, volume={"sum":96e-9})}, patches=patches)
    verify(a.reader, tree, a.output / "tree-native", "cfd", expected)
    narrowed = a.output / "narrowed"
    data, paths = narrowed_tree()
    mesh, info = refine_from_centerlines(
        *data, paths, radius=.002, match_tolerance=.0001, radius_tolerance=0.,
        max_edges=4, min_quality=.55, adaptation=dict(scope="lumen", max_passes=1),
        sizing=dict(min_size=.0001, max_size=.002, samples_per_diameter=4,
                    narrowing=dict(window=.004, min_drop=.3, factor=.5)))
    assert info["lumen"]["split_count"] == 4 and info["lumen"]["final_min_mean_ratio"] >= .55
    assert info["sizing"]["narrowings"][0]["outlet"] == 103
    (a.output/"narrowed.json").write_text(json.dumps(info, allow_nan=False), encoding="utf8")
    write_transition_msh(narrowed, **mesh)
    # Each side loses 1.6 mm². The top and bottom each gain two inclined ramps.
    wall = 184 - 3.2 + 8*(math.sqrt(1.16)-1)
    patches = dict(patches, **{"3":dict(domain="fluid", triangles=368, area_m2=wall*1e-6)})
    expected = dict(points=229, tetrahedra=600, exterior_faces=400,
                    regions={"10":dict(tetrahedra=600, volume={"sum":92.8e-9})}, patches=patches)
    verify(a.reader, narrowed, a.output / "narrowed-native", "cfd", expected)
    cross = a.output / "trifurcation"
    inferred, auto = refine_from_centerlines(
        *duct(cross=True), cross_paths(), radius=.003, match_tolerance=.0001,
        prefix_tolerance=.00005, allow_multifurcation=True, max_edges=4,
        radius_tolerance=.000011, adaptation=dict(max_passes=3, max_cells=550),
        sizing=dict(min_size=.0002, max_size=.001, samples_per_diameter=4))
    audit = auto["adaptation"]
    assert len(audit["passes"]) == 3 and audit["stop_reason"] == "pass_limit"
    assert audit["final"]["oversized_edges"] > 0 and not audit["converged"]
    assert len(auto["splits"]) == 12 and auto["final_cells"] <= 550
    assert all(s["length_over_target"] > 1 for s in auto["splits"])
    assert auto["outlet_tree"] == (101,102,103) and len(auto["junctions"]) == 1
    assert auto["lumen_audit"]["segments_by_outlet"] == {"101":3, "102":3, "103":3}
    assert auto["lumen_audit"]["radius_clearance"]["checked_segments"] == 9
    (a.output/"trifurcation.json").write_text(json.dumps(auto, allow_nan=False), encoding="utf8")
    write_transition_msh(cross, **inferred)
    # 36 mm² cross footprint, 40 mm perimeter, depth 2 mm.
    patches = {str(k):dict(domain="fluid", triangles=8, area_m2=4e-6)
               for k in (1,101,102,103)}
    patches["3"] = dict(domain="fluid", triangles=272, area_m2=136e-6)
    count = 432 + sum(len(entry["cells"]) for entry in auto["splits"])
    expected = dict(points=171+len(auto["splits"]), tetrahedra=count, exterior_faces=304,
                    regions={"10":dict(tetrahedra=count, volume={"sum":72e-9})}, patches=patches)
    verify(a.reader, cross, a.output / "trifurcation-native", "cfd", expected)
    if a.pde_bundle:
        verify(a.reader,a.pde_bundle,a.output/"pde-native","fsi",check(a.pde_bundle))
    print("CFD/FSI mesh ingestion and native partition readback passed; no physical solve claimed.")


if __name__=="__main__":
    main()
