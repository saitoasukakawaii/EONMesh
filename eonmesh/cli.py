"""Command line for inspecting geometry, building and verifying mesh bundles."""

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .bundle import build, check
from .config import SCALES


def main(argv=None):
    parser = argparse.ArgumentParser(prog="eonmesh")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    hex_build = commands.add_parser("centerline-hex", help="build layered all-Hex8 lumen mesh")
    hex_build.add_argument("recipe", type=Path)
    hex_build.add_argument("-o", "--out", type=Path, required=True)
    voxel = commands.add_parser("voxel-hex", help="shared Hex8 cells from image labels")
    voxel.add_argument("image", type=Path)
    voxel.add_argument("-o", "--out", type=Path, required=True)
    sweep = commands.add_parser("sweep-hex", help="sweep matched four-sided sections to Hex8")
    sweep.add_argument("recipe", type=Path)
    sweep.add_argument("-o", "--out", type=Path, required=True)
    hex_verify = commands.add_parser("centerline-hex-check", help="verify Hex8 bundle")
    hex_verify.add_argument("out", type=Path)
    hadapt = commands.add_parser("adapt-hex", help="adapt a Hex8 core while locking its wall layers")
    hadapt.add_argument("source", type=Path)
    hadapt.add_argument("--method", default="tmop",
                        choices=("tmop", "hyperelastic", "winslow", "multigrid", "topology", "singular"))
    hadapt.add_argument("--guard", choices=("each", "fsi", "positive"), default="each")
    select = hadapt.add_mutually_exclusive_group()
    select.add_argument("--zone", type=int, help="restrict adaptation to this integer ZoneID")
    select.add_argument("--cells", type=int, nargs="+", help="active core cells, zero-based VTU order")
    select.add_argument("--flip", type=int, nargs="+", help="explicit cavity for --method topology")
    target = hadapt.add_mutually_exclusive_group()
    target.add_argument("--target-mm", type=float, help="isotropic target edge length")
    target.add_argument("--target-matrix", type=Path, help="3x3 or per-element 3x3 .npy, in mm")
    hadapt.add_argument("--weight", type=float, help="coefficient for the selected energy")
    hadapt.add_argument("--budget", type=int, help="maximum automatic cavity candidates")
    hgrid = commands.add_parser("rebuild-ogrid", help="rebuild one Hex8 vessel from wall contours")
    hgrid.add_argument("recipe", type=Path)
    for action in (hadapt, hgrid):
        action.add_argument("-o", "--out", type=Path, required=True)
        action.add_argument("--threads", type=int, default=1)
        action.add_argument("--iterations", type=int, default=12)
        action.add_argument("--mg-levels", type=int, help="maximum levels in a V-cycle")
        action.add_argument("--strict-fsi", action="store_true")
    hopt = commands.add_parser("optimize-hex", help="relocate a layered Q1 Hex8 bundle")
    hopt.add_argument("source", type=Path)
    hopt.add_argument("-o", "--out", type=Path, required=True)
    hopt.add_argument("--iterations", type=int, default=40)
    hopt.add_argument("--threads", type=int, default=1)
    hopt.add_argument("--sweeps", type=int, default=0, help="optional max-min repair sweeps")
    hopt.add_argument("--guard-fsi", action="store_true",
                      help="protect passing cells during the local repair sweeps")
    hopt.add_argument("--guard-each", action="store_true",
                      help="protect each passing general and FSI criterion during local sweeps")
    hopt.add_argument("--guard-size", choices=("regular", "high-resolution"),
                      help="protect core sizes, wall-normal heights and individual quality criteria during local sweeps")
    hopt.add_argument("--size-weight", type=float,
                      help="positive sizing merit weight for --guard-size")
    hopt.add_argument("--projected", action="store_true",
                      help="guarded feasible-direction sweeps with --iterations 0 and --guard-size")
    hopt.add_argument("--align-columns", type=float, metavar="TANGENT_MM",
                      help="rotate straight columns toward wall normals while guarding quality and first-cell aspect ratio")
    hopt.add_argument("--first-mm", type=float, help="rebuild the wall stack at this first height")
    hopt.add_argument("--growth", type=float)
    hopt.add_argument("--layers", type=int)
    hopt.add_argument("--tangent-mm", type=float, help="wall pitch target when sliding or reporting")
    hopt.add_argument("--wall-motion-mm", type=float, default=0.,
                      help="bound wall displacement, on tangent planes in --projected mode")
    hopt.add_argument("--strict-layers", action="store_true",
                      help="require the requested first edge, growth and total in every column")
    hopt.add_argument("--strict-fsi", action="store_true", help="return 1 if any FSI test fails")
    haudit = commands.add_parser("hex-quality", help="recompute thirteen Hex8 quality checks")
    haudit.add_argument("source", type=Path)
    haudit.add_argument("--profile", choices=("regular", "high-resolution"),
                        help="also measure physical sizing in mm")
    haudit.add_argument("--strict-size", action="store_true",
                        help="return 1 for any missed profile limit, using volume-equivalent core size")
    haudit.add_argument("--strict-fsi", action="store_true", help="return 1 if any FSI test fails")
    quadratic = commands.add_parser("quadratic-tet", help="create and verify shared Tet10 geometry")
    quadratic.add_argument("source", type=Path, help="verified Tet4 reference bundle")
    quadratic.add_argument("--prescription", type=Path, help="NPZ with edges and targets_m")
    quadratic.add_argument("--max-relaxation-m", type=float, default=0.)
    quadratic.add_argument("--contact-settings", type=Path, help="JSON surface check limits")
    quadratic.add_argument("-o", "--out", type=Path, required=True)
    quadratic_check = commands.add_parser("quadratic-tet-check", help="replay Tet10 geometry checks")
    quadratic_check.add_argument("source", type=Path)
    quadratic_check.add_argument("out", type=Path)
    quadratic_check.add_argument("--prescription", type=Path)
    study = commands.add_parser("mesh-study", help="compare directional CFD or FSI observations")
    study.add_argument("spec", type=Path)
    study.add_argument("--strict", action="store_true", help="fail if tolerances are not met")
    motion = commands.add_parser("move-tet", help="extend prescribed boundary motion through Tet4")
    motion.add_argument("source", type=Path, help="verified reference bundle")
    motion.add_argument("motion", type=Path, help="NPZ with node_ids and displacement_m")
    motion.add_argument("--method", choices=("spring", "diffusion", "elasticity", "rbf"),
                        default="diffusion")
    motion.add_argument("--min-jacobian", type=float, default=.01)
    motion.add_argument("--min-mean-ratio", type=float, default=0.)
    motion.add_argument("--swept-contact", type=Path, help="JSON with separation check limits")
    motion.add_argument("-o", "--out", type=Path, required=True)
    motion_check = commands.add_parser("move-tet-check", help="replay a fixed-topology Tet4 motion")
    motion_check.add_argument("source", type=Path)
    motion_check.add_argument("motion", type=Path)
    motion_check.add_argument("directory", type=Path)
    inspect = commands.add_parser("inspect", help="list surface openings or CAD entity IDs")
    inspect.add_argument("path", type=Path)
    inspect.add_argument("--units", choices=SCALES, default="mm", help="input units for CAD")
    ports = commands.add_parser("wall-ports", help="inspect a closed hollow wall STL")
    ports.add_argument("path", type=Path)
    ports.add_argument("--units", choices=SCALES, default="mm")
    atlas = commands.add_parser("wall-atlas", help="flatten EONSim Tri3 wall results for review")
    atlas.add_argument("mesh", type=Path, help="reference fluid.msh (ASCII Gmsh 2.2, metres)")
    atlas.add_argument("--wall", type=Path, nargs="+", required=True, help="all wall rank CSVs")
    atlas.add_argument("--compare", type=Path, nargs="+", help="second run on the same mesh")
    atlas.add_argument("--label", default="A", help="first run name")
    atlas.add_argument("--compare-label", default="B", help="second run name")
    atlas.add_argument("--anatomy", type=Path, help="anatomy.json or dissection.json")
    atlas.add_argument("--wall-tag", type=int, help="expected Gmsh wall physical ID")
    atlas.add_argument("--step", type=int, help="select one step if CSVs contain several")
    atlas.add_argument("--max-k", type=float, default=2.5, help="maximum principal stretch ratio")
    atlas.add_argument("--vtu", action="store_true", help="write planar fields for EONStudio")
    atlas.add_argument("-o", "--out", type=Path, required=True, help="new output directory")
    review = commands.add_parser("reverse-check", help="check reconstruction files and mesh")
    review.add_argument("path", type=Path)
    review.add_argument("--source", type=Path, help="also verify the input STL checksum")
    reverse = commands.add_parser("reverse", help="fit bicubic FSI solids from a wall STL")
    reverse.add_argument("path", type=Path)
    reverse.add_argument("--units", choices=SCALES, default="mm", help="STL input units")
    reverse.add_argument("-o", "--out", type=Path, required=True)
    reverse.add_argument("--port-order", type=int, nargs="+", help="port IDs, inlet first")
    reverse.add_argument("--patch-size", type=float, default=6.0, help="patch scale in mm")
    reverse.add_argument("--patch-ball", action="append", nargs=5, type=float, metavar=("X", "Y", "Z", "R", "H"))
    reverse.add_argument("--outer-patch-size", type=float, help="override outer patch scale in mm")
    reverse.add_argument("--max-error", type=float, help="sampled bidirectional limit in mm")
    reverse.add_argument("--size", type=float, default=2.35, help="body mesh size in mm")
    wall = reverse.add_mutually_exclusive_group()
    wall.add_argument("--near-wall", type=float, nargs=3, metavar=("SIZE", "WIDTH", "TRANSITION"))
    wall.add_argument("--boundary-layer", nargs=3, metavar=("FIRST_MM", "LAYERS", "GROWTH"),
                      help="prescribe fluid-side Tet4 columns from the FSI interface")
    wall.add_argument("--layer-config", type=Path, metavar="FILE",
                      help="read a boundary_layer JSON object with local CAD patches (mm)")
    reverse.add_argument("--virtual-topology", type=float, metavar="DEVIATION_MM",
                         help="release smooth CAD seams within the local slab limit")
    reverse.add_argument("--auto-size", type=float, metavar="MIN_MM",
                         help="adapt surface sizing to curvature and wall separation")
    reverse.add_argument("--target-tetrahedra", type=int, metavar="COUNT",
                         help="target total fluid + solid Tet4 count")
    reverse.add_argument("--target-tolerance", type=float, metavar="FRACTION")
    reverse.add_argument("--mesh", action="store_true", help="also build and verify Tet4")
    reverse.add_argument("--mmgs", type=Path)
    reverse.add_argument("--freecad-python", type=Path)
    generate = commands.add_parser("build", help="generate and verify a new mesh bundle")
    generate.add_argument("recipe", type=Path)
    generate.add_argument("-o", "--out", type=Path, required=True, help="new output directory")
    verify = commands.add_parser("check", help="recheck a generated bundle")
    verify.add_argument("out", type=Path)
    geometry_check = commands.add_parser(
        "surface-fidelity-check", help="replay only final Tri3 surface bounds against fluid.msh"
    )
    geometry_check.add_argument("out", type=Path)
    for choice in (verify, geometry_check):
        choice.add_argument("--reference-surface", type=Path,
                            help="compare archived surface_fidelity input with the original file")
    topology = commands.add_parser("topology", help="audit Tet4 domain and patch connectivity")
    topology.add_argument("out", type=Path)
    topology.add_argument("--strict", action="store_true", help="fail on disconnected domains or invalid boundary edges")
    batch = commands.add_parser("batch", help="run a local batch or surface quality sweep")
    batch.add_argument("spec", type=Path)
    batch.add_argument("-o", "--out", type=Path, required=True)
    batch.add_argument("--cache", type=Path, help="reuse independently verified local case bundles")
    medcheck = commands.add_parser("medical-check", help="verify EONMedImage v1 geometry bundle")
    medcheck.add_argument("directory", type=Path)
    medbuild = commands.add_parser("medical-build", help="verify and mesh EONMedImage geometry")
    medbuild.add_argument("directory", type=Path)
    medbuild.add_argument("-o", "--out", type=Path, required=True)
    partition = commands.add_parser("partition", help="export RCB Tet4 ownership and one face-ghost layer")
    partition.add_argument("source", type=Path)
    partition.add_argument("--parts", type=int, required=True)
    partition.add_argument("--workers", type=int, default=1)
    partition.add_argument("-o", "--out", type=Path, required=True)
    partcheck = commands.add_parser("partition-check", help="reconstruct and check partition data")
    partcheck.add_argument("source", type=Path)
    partcheck.add_argument("out", type=Path)
    anatomical = commands.add_parser("anatomy-check", help="audit labelled dissection material topology")
    anatomical.add_argument("out", type=Path)
    anatomical.add_argument("--collision", action="store_true", help="require exact CGAL material surface collision check")
    anatomical.add_argument("--strict", action="store_true", help="return nonzero on anatomy failures")
    hot = commands.add_parser("hotspots", help="localize low-quality cells and locked vertices")
    hot.add_argument("out", type=Path)
    hot.add_argument("--limit", type=int, default=20)
    hot.add_argument("--threshold", type=float, default=.15)
    angles = commands.add_parser("angle-check", help="audit Tet4 dihedral quality by region and anatomy")
    angles.add_argument("out", type=Path)
    angles.add_argument("--threshold", type=float, default=15.)
    angles.add_argument("--limit", type=int, default=10)
    metric = commands.add_parser("metric-check", help="audit achieved anisotropic cell and edge metrics")
    metric.add_argument("out", type=Path)
    est = commands.add_parser("estimate", help="scalar P1 Poisson residual marking (all Dirichlet)")
    est.add_argument("source",type=Path)
    est.add_argument("field",type=Path)
    est.add_argument("--field-name",default="u")
    est.add_argument("--rhs",type=float,default=0.)
    est.add_argument("--diffusivity",type=float,default=1.)
    est.add_argument("--theta",type=float,default=.5)
    est.add_argument("-o","--out",type=Path,required=True)
    stokes = commands.add_parser("estimate-stokes", help="exploratory steady P1/P1 Stokes residual marking")
    stokes.add_argument("source",type=Path)
    stokes.add_argument("field",type=Path)
    stokes.add_argument("--viscosity",type=float,default=1.)
    stokes.add_argument("--force",type=float,nargs=3,default=[0.,0.,0.])
    stokes.add_argument("--theta",type=float,default=.5)
    stokes.add_argument("-o","--out",type=Path,required=True)
    fsi_est = commands.add_parser("estimate-fsi", help="exploratory endpoint FSI reference traction indicator")
    fsi_est.add_argument("source",type=Path)
    fsi_est.add_argument("fluid",type=Path)
    fsi_est.add_argument("solid",type=Path)
    fsi_est.add_argument("--settings",type=Path,required=True)
    fsi_est.add_argument("-o","--out",type=Path,required=True)
    bridge = commands.add_parser("pack-fsi-import", help="pack a neutral state for the actual target native partition")
    bridge.add_argument("target",type=Path)
    bridge.add_argument("neutral",type=Path)
    bridge.add_argument("partition",type=Path)
    bridge.add_argument("-o","--out",type=Path,required=True)
    native = commands.add_parser("audit-native-fsi", help="read-only native EONSim v3 elastic FSI state audit")
    native.add_argument("source",type=Path)
    native.add_argument("partition",type=Path)
    native.add_argument("checkpoint",type=Path)
    native.add_argument("--settings",type=Path,required=True)
    native.add_argument("-o","--out",type=Path,required=True)
    ntransfer = commands.add_parser("transfer-native-fsi", help="export neutral nested native FSI state, not restart")
    ntransfer.add_argument("source",type=Path)
    ntransfer.add_argument("derived",type=Path)
    ntransfer.add_argument("partition",type=Path)
    ntransfer.add_argument("checkpoint",type=Path)
    ntransfer.add_argument("--settings",type=Path,required=True)
    ntransfer.add_argument("-o","--out",type=Path,required=True)
    planfsi = commands.add_parser("plan-fsi-candidates", help="prepare verified alternative FSI refinement geometries")
    planfsi.add_argument("source",type=Path)
    planfsi.add_argument("fluid",type=Path)
    planfsi.add_argument("solid",type=Path)
    planfsi.add_argument("--settings",type=Path,required=True)
    planfsi.add_argument("-o","--out",type=Path,required=True)
    rankfsi = commands.add_parser("rank-fsi-candidates", help="rank comparable completed FSI artifacts without re-solving")
    rankfsi.add_argument("root",type=Path)
    rankfsi.add_argument("--settings",type=Path,required=True)
    rankfsi.add_argument("-o","--out",type=Path,required=True)
    accept = commands.add_parser("assess-fsi-candidate", help="recompute source-linked FSI candidate acceptance")
    accept.add_argument("source",type=Path)
    accept.add_argument("derived",type=Path)
    accept.add_argument("before_fluid",type=Path)
    accept.add_argument("before_solid",type=Path)
    accept.add_argument("after_fluid",type=Path)
    accept.add_argument("after_solid",type=Path)
    accept.add_argument("--indicator",type=Path,required=True)
    accept.add_argument("--policy",type=Path,required=True)
    accept.add_argument("-o","--out",type=Path,required=True)
    fsi_cycle = commands.add_parser("adaptive-fsi", help="resumable fixed-step FSI checkpoint candidate windows")
    fsi_cycle.add_argument("source",type=Path)
    fsi_cycle.add_argument("partition",type=Path)
    fsi_cycle.add_argument("checkpoint",type=Path)
    fsi_cycle.add_argument("--case",type=Path,required=True)
    fsi_cycle.add_argument("--solver",type=Path,required=True)
    fsi_cycle.add_argument("--mpiexec",type=Path,required=True)
    fsi_cycle.add_argument("--settings",type=Path,required=True)
    fsi_cycle.add_argument("--max-windows",type=int)
    fsi_cycle.add_argument("-o","--out",type=Path,required=True)
    cycle = commands.add_parser("adaptive-poisson", help="resumable manufactured Poisson solve/mark/refine loop")
    cycle.add_argument("source",type=Path)
    cycle.add_argument("--solver",type=Path,required=True)
    cycle.add_argument("--settings",type=Path,required=True)
    cycle.add_argument("-o","--out",type=Path,required=True)
    hess = commands.add_parser("recover-metric", help="local scalar Hessian and SPD metric recovery")
    hess.add_argument("source",type=Path)
    hess.add_argument("field",type=Path)
    hess.add_argument("--settings",type=Path,required=True)
    hess.add_argument("--domain",choices=["all","fluid","solid"],default="all")
    hess.add_argument("--field-name",default="u")
    hess.add_argument("--coordinate-displacement")
    hess.add_argument("-o","--out",type=Path,required=True)
    remap = commands.add_parser("project-field", help="bounded nonnested Tet4 reference P0/P1 conservative projection")
    remap.add_argument("source",type=Path)
    remap.add_argument("target",type=Path)
    remap.add_argument("field",type=Path)
    remap.add_argument("--settings",type=Path,required=True)
    remap.add_argument("--domain",choices=["all","fluid","solid"],default="all")
    remap.add_argument("--field-name",default="u")
    remap.add_argument("--coordinate-displacement")
    remap.add_argument("-o","--out",type=Path,required=True)
    transfer = commands.add_parser("transfer-history", help="verified nested P1/P0 reference history transfer")
    transfer.add_argument("source",type=Path)
    transfer.add_argument("derived",type=Path)
    transfer.add_argument("spec",type=Path)
    transfer.add_argument("-o","--out",type=Path,required=True)
    trans = commands.add_parser("transform", help="derive immutable Tet4 mesh by flips or edge-star refinement")
    trans.add_argument("source",type=Path)
    trans.add_argument("--method",choices=["flips","refine"],required=True)
    trans.add_argument("--settings",type=Path)
    trans.add_argument("--marking",type=Path)
    trans.add_argument("-o","--out",type=Path,required=True)
    trcheck = commands.add_parser("transform-check", help="verify derived mesh against original and replay operations")
    trcheck.add_argument("source",type=Path)
    trcheck.add_argument("out",type=Path)
    mixed = commands.add_parser("optimize-mixed", help="relocate a verified Tet4/Wedge6 bundle")
    mixed.add_argument("source", type=Path)
    mixed.add_argument("--settings", type=Path)
    mixed.add_argument("--native",action="store_true",help="use the native PETSc mixed elliptic solver")
    mixed.add_argument("--metric-bundle",type=Path,help="source-bound recovered mixed metric bundle")
    mixed.add_argument("-o", "--out", type=Path, required=True)
    curved = commands.add_parser("optimize-curved", help="optimize complete Gmsh Q2/Q3 Hex geometry")
    curved.add_argument("source", type=Path)
    curved.add_argument("--degree", type=int, choices=(2,3), required=True)
    curved.add_argument("--iterations", type=int, default=30)
    curved.add_argument("--matrix-free", action="store_true")
    curved.add_argument("--ranks", type=int, default=1, help="local MPI ranks for curved optimization")
    curved.add_argument("-o", "--out", type=Path, required=True)
    gui = commands.add_parser("gui", help="open the local interactive 3D mesh workbench")
    gui.add_argument("--port", type=int, default=8501)
    from . import advanced_cli

    advanced_cli.register(commands)
    args = parser.parse_args(argv)
    try:
        if args.command == "surface-fidelity-check":
            from . import surface_fidelity

            geometry = surface_fidelity.check(args.out, args.reference_surface)
            print(f"OK {args.out} | fluid boundary distances only | "
                  f"{len(geometry['patches'])} patches | "
                  f"{geometry['measured_m']:.9g} to {geometry['upper_bound_m']:.9g} m")
            return 0
        if args.command in ("adapt-hex", "rebuild-ogrid"):
            from .hex_advanced import run_cli

            report = run_cli(args)
            print(json.dumps(report["criteria"]["counts"], indent=2, allow_nan=False))
            return int(args.strict_fsi and not report["criteria"]["fsi_pass"])
        if args.command in ("optimize-hex", "hex-quality"):
            from . import hex_bundle
            from .hex_layers import LayerDesign

            if args.command == "hex-quality":
                if args.strict_size and not args.profile:
                    raise ValueError("--strict-size requires --profile")
                mesh, audit, _ = hex_bundle.read(args.source)
                result = hex_bundle.analyse(mesh, audit=audit)[0]
                if args.profile:
                    from .hex_fit import HIGH_RESOLUTION, REGULAR

                    window = REGULAR if args.profile == "regular" else HIGH_RESOLUTION
                    result["criteria"]["size_window"] = window.evaluate(mesh, audit)
            else:
                design = None
                options = (args.first_mm, args.tangent_mm, args.growth, args.layers)
                if any(value is not None for value in options):
                    if args.first_mm is None or args.growth is None or args.layers is None:
                        raise ValueError("Specify --first-mm, --growth and --layers together")
                    design = LayerDesign(args.first_mm, .5 if args.tangent_mm is None
                                         else args.tangent_mm, args.growth, args.layers)
                size_window = None
                if args.guard_size:
                    from .hex_fit import HIGH_RESOLUTION, REGULAR

                    size_window = REGULAR if args.guard_size == "regular" else HIGH_RESOLUTION
                elif args.size_weight is not None:
                    raise ValueError("--size-weight requires --guard-size")
                result = hex_bundle.optimize_bundle(
                    args.source, args.out, design, iterations=args.iterations,
                    threads=args.threads, sweeps=args.sweeps, wall_motion_mm=args.wall_motion_mm,
                    strict_layers=args.strict_layers, guard_fsi=args.guard_fsi,
                    guard_each=args.guard_each,
                    size_window=size_window,
                    projected=args.projected,
                    size_weight=1.0 if args.size_weight is None else args.size_weight,
                    align_columns_mm=args.align_columns,
                )
            print(json.dumps(result["criteria"], indent=2, allow_nan=False))
            if args.command == "hex-quality" and args.strict_size:
                if not result["criteria"]["size_window"]["sizing_pass"]:
                    return 1
            return int(args.strict_fsi and not result["criteria"]["fsi_pass"])
        if hasattr(args, "advanced"):
            return args.advanced(args)
        if args.command == "voxel-hex":
            from .voxel_hex import export

            report = export(args.image, args.out)
            print(json.dumps(report, indent=2, allow_nan=False))
            return 0
        if args.command in ("quadratic-tet", "quadratic-tet-check"):
            from . import quadratic_tet
            from .curved_contact import settings
            from .schema import load_json

            if args.command == "quadratic-tet-check":
                report = quadratic_tet.verify(args.source, args.out, prescription=args.prescription)
            else:
                limits = settings(load_json(args.contact_settings)) if args.contact_settings else {}
                report = quadratic_tet.export(args.source, args.out, prescription=args.prescription,
                                              max_relaxation_m=args.max_relaxation_m,
                                              surface_contact=limits)
            print(json.dumps(report, indent=2, allow_nan=False))
            return 0
        if args.command == "mesh-study":
            from .mesh_study import compare
            from .schema import load_json

            result = compare(load_json(args.spec))
            print(json.dumps(result, indent=2, allow_nan=False))
            return int(args.strict and not result["passed"])
        if args.command in ("move-tet", "move-tet-check"):
            from . import ale_motion
            from .schema import load_json

            if args.command == "move-tet":
                folder = args.out
                limits = load_json(args.swept_contact) if args.swept_contact else {}
                report = ale_motion.export(
                    args.source, args.motion, folder, method=args.method, swept_contact=limits,
                    min_jacobian=args.min_jacobian, min_mean_ratio=args.min_mean_ratio,
                )
            else:
                folder = args.directory
                report = ale_motion.verify(args.source, args.motion, folder)
            print(f"OK {folder} | {len(report['frames'])} frames | "
                  f"min swept Jacobian {report['worst_swept_jacobian']:.6g} | "
                  "surface separation checked")
            return 0
        if args.command == "wall-atlas":
            from .wall_atlas import export_atlas

            report = export_atlas(
                args.mesh, args.wall, args.out, compare=args.compare, step=args.step,
                wall_tag=args.wall_tag, anatomy=args.anatomy, max_k=args.max_k,
                label=args.label, compare_label=args.compare_label, vtu=args.vtu,
            )
            print(json.dumps({key: report[key] for key in (
                "wall_tag", "faces", "charts", "area0_m2", "max_k", "p95_k"
            )}, indent=2, allow_nan=False))
            return 0
        if args.command in ("centerline-hex", "centerline-hex-check", "sweep-hex"):
            from . import centerline_hex

            if args.command == "sweep-hex":
                from . import sweep_hex

                result = sweep_hex.build(args.recipe, args.out)
            elif args.command == "centerline-hex":
                result = centerline_hex.build(args.recipe, args.out)
            else:
                result = centerline_hex.verify(args.out)
            print(f"OK {args.out} | {result['hex8']} Hex8 | {result['layer_count']} layers | "
                  f"min scaled Jacobian {result['corner_scaled_jacobian']['min']:.6g}")
            return 0
        if args.command == "optimize-mixed":
            from .mixed_workflow import optimize
            from .config import load_json

            report=optimize(args.source,args.out,load_json(args.settings) if args.settings else {},
                            native=args.native,metric_bundle=args.metric_bundle)
            print(json.dumps(report,indent=2,allow_nan=False))
            return 0
        if args.command == "optimize-curved":
            from .curved import optimize
            report = optimize(args.source, args.out, degree=args.degree,
                              iterations=args.iterations, matrix_free=args.matrix_free, ranks=args.ranks)
            print(json.dumps(report, indent=2, allow_nan=False))
            return 0
        if args.command == "gui":
            import subprocess
            from importlib.util import find_spec

            if not find_spec("streamlit") or not find_spec("plotly"):
                raise ValueError("install eonmesh[gui] or eonmesh[all] for the workbench")
            if not 1 <= args.port <= 65535:
                raise ValueError("port must be in [1,65535]")
            print(f"EONMesh http://127.0.0.1:{args.port}", flush=True)
            return subprocess.call(
                [
                    sys.executable,
                    "-m",
                    "streamlit",
                    "run",
                    str(Path(__file__).with_name("gui.py")),
                    "--server.address=127.0.0.1",
                    f"--server.port={args.port}",
                    "--server.headless=true",
                    "--browser.gatherUsageStats=false",
                    "--server.fileWatcherType=none",
                    "--theme.base=light",
                    "--theme.primaryColor=#117aa1",
                ]
            )
        if args.command == "reverse-check":
            from .reverse_check import check as check_reverse

            report = check_reverse(args.path, args.source)
            print(json.dumps(report, indent=2, allow_nan=False))
            return 0
        if args.command in ("wall-ports", "reverse"):
            from . import reverse as reconstruction

            if args.command == "wall-ports":
                report = reconstruction.inspect(args.path, args.units)
            else:
                from .config import load_json

                layer = load_json(args.layer_config) if args.layer_config else None
                if args.layer_config and not isinstance(layer, dict):
                    raise ValueError("layer-config must be a JSON object")
                if args.boundary_layer:
                    first, count, growth = args.boundary_layer
                    layer = dict(first_height=float(first), layers=int(count), growth=float(growth))
                planning = {}
                if args.virtual_topology is not None:
                    planning["virtual_topology"] = {"deviation": args.virtual_topology}
                if args.auto_size is not None:
                    planning["auto_size"] = {"min_size": args.auto_size}
                if args.target_tetrahedra is not None:
                    planning["target_tetrahedra"] = {"count": args.target_tetrahedra}
                if args.target_tolerance is not None:
                    if args.target_tetrahedra is None:
                        raise ValueError("--target-tolerance requires --target-tetrahedra")
                    planning["target_tetrahedra"]["tolerance"] = args.target_tolerance
                report = reconstruction.reverse(
                    args.path, args.out, units=args.units, order=args.port_order,
                    patch_size=args.patch_size, outer_patch_size=args.outer_patch_size,
                    size=args.size, near=args.near_wall, balls=args.patch_ball,
                    boundary_layer=layer, planning=planning, mesh=args.mesh, mmgs=args.mmgs,
                    freecad_python=args.freecad_python,
                    max_error=args.max_error, progress=lambda msg: print(msg, file=sys.stderr, flush=True),
                )
            print(json.dumps(report, indent=2, allow_nan=False))
            return 0
        if args.command == "inspect":
            path = args.path.resolve(strict=True)
            if path.suffix.lower() in (".step", ".stp", ".brep"):
                from . import cad

                info = cad.inspect(path, args.units)
            else:
                from . import surface_prep

                info = surface_prep.inspect(path)
            print(json.dumps(info, indent=2, allow_nan=False))
            return 0
        if args.command in ("partition", "partition-check"):
            from .partition import check_partition, export_partition

            report = (export_partition(args.source, args.out, args.parts, workers=args.workers)
                      if args.command == "partition" else check_partition(args.source, args.out))
            print(json.dumps(report, indent=2, allow_nan=False))
            return 0
        if args.command == "batch":
            from .batch import run_batch

            report = run_batch(args.spec, args.out, cache_dir=args.cache)
            print(json.dumps(report, indent=2, allow_nan=False))
            return 0 if report["all_passed"] else 1
        if args.command in ("medical-check", "medical-build"):
            from .medical import build_medical, check_medical

            report = (check_medical(args.directory) if args.command == "medical-check"
                      else build_medical(args.directory, args.out))
            print(json.dumps(report, indent=2, allow_nan=False))
            return 0
        if args.command == "angle-check":
            from .angular_quality import bundle_report

            report = bundle_report(args.out, threshold_deg=args.threshold, limit=args.limit)
            print(json.dumps(report, indent=2, allow_nan=False))
            return 0
        if args.command in ("hotspots", "metric-check"):
            from .diagnostics import hotspot_bundle, metric_bundle

            report = (hotspot_bundle(args.out, limit=args.limit, threshold=args.threshold)
                      if args.command == "hotspots" else metric_bundle(args.out))
            print(json.dumps(report, indent=2, allow_nan=False))
            return 0
        if args.command in ("plan-fsi-candidates","rank-fsi-candidates"):
            from .fsi_search import plan,rank
            from .config import load_json
            cfg=load_json(args.settings)
            if args.command=="plan-fsi-candidates":
                report=plan(args.source,args.fluid,args.solid,cfg,args.out)
            else:
                report=rank(args.root,cfg)
                with args.out.open("x",encoding="utf8") as stream:
                    json.dump(report,stream,indent=2,allow_nan=False);stream.write("\n")
            print(json.dumps(report,indent=2,allow_nan=False))
            return 0
        if args.command=="pack-fsi-import":
            from .restart_bridge import pack
            report=pack(args.target,args.neutral,args.partition,args.out)
            print(json.dumps(report,indent=2,allow_nan=False))
            return 0
        if args.command in ("audit-native-fsi","transfer-native-fsi","assess-fsi-candidate"):
            from .config import load_json
            if args.command=="transfer-native-fsi":
                from .native_state import transfer
                report=transfer(args.source,args.derived,args.partition,args.checkpoint,
                                load_json(args.settings),args.out)
            else:
                if args.command=="audit-native-fsi":
                    from .native_state import audit
                    report=audit(args.source,args.partition,args.checkpoint,load_json(args.settings))
                else:
                    from .adaptive_accept import assess
                    report=assess(args.source,args.derived,args.before_fluid,args.before_solid,
                                  args.after_fluid,args.after_solid,load_json(args.indicator),load_json(args.policy))
                with args.out.open("x",encoding="utf8") as stream:
                    json.dump(report,stream,indent=2,allow_nan=False);stream.write("\n")
            print(json.dumps(report,indent=2,allow_nan=False))
            return 1 if args.command=="assess-fsi-candidate" and not report["accepted"] else 0
        if args.command=="adaptive-fsi":
            from .fsi_cycle import run
            from .config import load_json
            report=run(args.source,args.partition,args.checkpoint,args.case,args.solver,args.mpiexec,
                       load_json(args.settings),args.out,max_windows=args.max_windows)
            print(json.dumps(report,indent=2,allow_nan=False))
            return 0
        if args.command=="adaptive-poisson":
            from .cycle import run
            from .config import load_json
            report=run(args.source,args.out,args.solver,load_json(args.settings))
            print(json.dumps(report,indent=2,allow_nan=False))
            return 0
        if args.command=="recover-metric":
            from .hessian import export
            from .config import load_json
            report=export(args.source,args.field,args.out,load_json(args.settings),
                          domain=args.domain,name=args.field_name,displacement=args.coordinate_displacement)
            print(json.dumps(report,indent=2,allow_nan=False))
            return 0
        if args.command=="project-field":
            from .conservative_projection import export
            from .config import load_json
            report=export(args.source,args.target,args.field,args.out,load_json(args.settings),
                          domain=args.domain,name=args.field_name,displacement=args.coordinate_displacement)
            print(json.dumps(report,indent=2,allow_nan=False))
            return 0
        if args.command=="transfer-history":
            from .prolong import transfer
            report=transfer(args.source,args.derived,args.spec,args.out)
            print(json.dumps(report,indent=2,allow_nan=False))
            return 0
        if args.command=="estimate-fsi":
            from .fsi_estimate import estimate_fsi
            from .config import load_json
            report=estimate_fsi(args.source,args.fluid,args.solid,load_json(args.settings))
            with args.out.open("x",encoding="utf8") as stream:
                json.dump(report,stream,indent=2,allow_nan=False)
                stream.write("\n")
            print(json.dumps({"marked":len(report["marked_cell_ids"]),"components":report["components"]}))
            return 0
        if args.command in ("estimate","estimate-stokes"):
            from .estimate import estimate,estimate_stokes
            report=(estimate(args.source,args.field,name=args.field_name,rhs=args.rhs,
                            diffusivity=args.diffusivity,theta=args.theta) if args.command=="estimate"
                    else estimate_stokes(args.source,args.field,viscosity=args.viscosity,
                                         force=args.force,theta=args.theta))
            with args.out.open("x",encoding="utf8") as stream:
                json.dump(report,stream,indent=2,allow_nan=False)
                stream.write("\n")
            print(json.dumps({"eta_l2":report["eta_l2"],"marked":len(report["marked_cell_ids"])}))
            return 0
        if args.command in ("transform","transform-check"):
            from .transform import transform,verify
            from .config import load_json
            report=(transform(args.source,args.out,args.method,
                    load_json(args.settings) if args.settings else {},
                    load_json(args.marking) if args.marking else None)
                    if args.command=="transform" else verify(args.source,args.out))
            print(json.dumps(report,indent=2,allow_nan=False))
            return 0
        if args.command == "anatomy-check":
            from .anatomy import audit_bundle

            report = audit_bundle(args.out, collision=args.collision)
            print(json.dumps(report, indent=2, allow_nan=False))
            return 1 if args.strict and not report["strict_pass"] else 0
        if args.command == "topology":
            from .topology import audit_bundle

            report = audit_bundle(args.out)
            print(json.dumps(report, indent=2, allow_nan=False))
            if args.strict and not report["strict_pass"]:
                print("eonmesh: strict topology audit failed", file=sys.stderr)
                return 1
            return 0
        report = (build(args.recipe, args.out) if args.command == "build"
                  else check(args.out, reference_surface=args.reference_surface))
        extra = f"{report['wedges']} Wedge6 | " if "wedges" in report else ""
        print(
            f"OK {args.out} ({report['mode'].upper()}) | {report['points']} nodes | "
            f"{report['tetrahedra']} Tet4 | {extra}{report['interface_faces']} interface Tri3 | "
            f"min mean ratio {report['mean_ratio']['min']:.6g}"
        )
        return 0
    except (OSError, ValueError, RuntimeError, OverflowError, KeyError, ImportError) as exc:
        print(f"eonmesh: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
