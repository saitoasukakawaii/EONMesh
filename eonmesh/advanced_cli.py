"""Additional mesh workflows. Only load numerical dependencies on dispatch."""

import json
from pathlib import Path

from .schema import load_json


def _improve(args):
    from . import tet_improve

    if args.command == "improve-tet":
        result = tet_improve.export(
            args.source, load_json(args.settings) if args.settings else {}, args.out
        )
    else:
        result = tet_improve.verify(args.source, args.out)
    print(json.dumps({k: result[k] for k in ("edits", "target_reached")}, allow_nan=False))
    return 0


def _regrid(args):
    from . import ale_regrid

    if args.command == "regrid-tet":
        report = ale_regrid.export(
            args.source, args.motion, load_json(args.settings) if args.settings else {}, args.out
        )
    else:
        report = ale_regrid.verify(args.source, args.motion, args.out)
    print(
        f"OK {args.out} | {len(report['frames'])} frames | {report['frames'][-1]['remeshes']} remeshes"
    )
    return 0


def _balance(args):
    from . import ale_balance

    if args.command == "ale-balance":
        settings = load_json(args.settings) if args.settings else {}
        report = ale_balance.export(args.source, args.history, settings, args.out)
    else:
        report = ale_balance.verify(args.source, args.history, args.out)
    print(
        json.dumps(
            [{k: v for k, v in c.items() if k != "intervals"} for c in report["channels"]],
            allow_nan=False,
        )
    )
    return 0


def _prisms(args):
    from .adapt_prisms import export

    report = export(
        args.source, args.indicators, load_json(args.settings) if args.settings else {}, args.out
    )
    print(json.dumps(report, allow_nan=False))
    return 0


def _interface(args):
    from . import interface_transfer

    if args.command == "interface-example":
        interface_transfer.example(args.source, args.out)
        print(f"OK {args.out}")
        return 0
    run = (
        interface_transfer.export
        if args.command == "transfer-interface"
        else interface_transfer.verify
    )
    result = run(args.source, args.out)
    print(
        f"OK {args.out} | {result['fluid_faces']} fluid faces | {result['solid_faces']} solid faces | max error {result['max_relative_error']:.3g}"
    )
    return 0


def _insert(args):
    from .layer_insertion import export

    row = export(args.source, load_json(args.settings), args.out)
    print(
        f"OK {args.out} | {row['core_cells']} original core cells | {row['fluid_wedges']} wedges | min J {row['min_jacobian']:.6g}"
    )
    return 0


def _dynamic(args):
    from . import layer_cycle

    if args.command == "dynamic-layers":
        row = layer_cycle.export(args.source, args.motion, load_json(args.settings), args.out)
    else:
        row = layer_cycle.verify(args.source, args.motion, args.out)
    print(
        f"OK {args.out} | {len(row['frames'])} frames | {row['changes']} layer count changes | {row['frames'][-1]['after']} final layers"
    )
    return 0


def _adaptive_order(args):
    from . import adaptive_tet10

    if args.command == "adaptive-tet10":
        row = adaptive_tet10.export(
            args.source, load_json(args.settings), args.out, args.prescription
        )
    else:
        row = adaptive_tet10.verify(args.source, args.out, args.prescription)
    print(
        f"OK {args.out} | {row['tet4']} Tet4 | {row['tet10']} Tet10 | {row['transition_constraints']} linear constraints"
    )
    if "surface_bound" in row:
        b = row["surface_bound"]
        print(
            f"Wall radial error | witness {b['max_witness_m'] * 1e6:.8g} um "
            f"(face {b['witness_face']}) | upper bound {b['max_upper_bound_m'] * 1e6:.8g} um "
            f"(face {b['upper_bound_face']}) | {len(b['promotion_history'])} promotion rounds"
        )
    return 0


def _tet10_fe(args):
    from . import tet10_fe

    if args.command == "tet10-fe":
        cfg = load_json(args.settings) if args.settings else {}
        row = tet10_fe.export(args.source, args.archive, cfg, args.out, args.prescription)
    else:
        row = tet10_fe.verify(args.source, args.archive, args.out, args.prescription)
    print(json.dumps(row, indent=2, allow_nan=False))
    return 0


def _order_report(args):
    from . import order_report

    result = order_report.generate(
        args.source, args.archive, args.out, check=args.command.endswith("-check")
    )
    print(f"OK {args.out} | {result['wall_faces']} tube wall faces | index.html and faces.csv")
    return 0


def _quad(args):
    if args.command.startswith("quad-layers"):
        from . import quad_layers as action
    else:
        from . import quad_surface as action

    if args.command.endswith("-check"):
        result = action.verify(args.source, args.out)
    else:
        cfg = load_json(args.settings) if args.settings else {}
        result = action.export(args.source, cfg, args.out)
    if "adaptive_front" in result:
        front, spacing = result["adaptive_front"], result["spacing"]
        tip = front.get("selected_tip_angle_deg")
        print(
            f"Refilled core | {front['full_layer_coverage']:.2%} full layers"
            f" | {spacing['passing_faces']}/{spacing['wall_faces']} wall faces within limits"
            f" | min mixed Tet4 ratio {result['min_mixed_tet_ratio']:.6g}"
            + (f" | tip {tip:g} deg" if tip is not None else "")
        )
    if "subdivision" in result:
        row = result["subdivision"]
        print(
            f"OK {args.out} | {row['quads_per_front']} quads per front"
            f" | {row['hexahedral_layers']} interior layers"
            f" | min transition ratio {row['min_transition_ratio']:.6g}"
        )
        return 0
    row = result.get("pairing", result)
    print(
        f"OK {args.out} | {row['quad4']} quad pairs | {row['tri3']} unpaired triangles"
        f" | {row['paired_area_fraction']:.2%} wall area paired"
    )
    return 0


def _gap_audit(args):
    from . import gap_resolution

    if args.command == "gap-audit":
        cfg = load_json(args.settings)
        if isinstance(cfg, dict) and cfg.get("method") == "gap":
            from .gap_refinement import settings as refinement_settings

            cfg = refinement_settings(cfg)["measurement"]
        report = gap_resolution.export(args.source, cfg, args.out)
    else:
        report = gap_resolution.verify(args.source, args.out)
    fields = ("passed", "failed_chords", "marked_cells", "min_spans", "max_span_fraction")
    print(json.dumps({k: report[k] for k in fields}, allow_nan=False))
    return int(args.strict and not report["passed"])


def _subdivide(args):
    from . import subdivide_bundle

    if args.command == "subdivide-tet":
        row = subdivide_bundle.export(
            args.source, load_json(args.settings) if args.settings else {}, args.out, args.fields
        )
    else:
        row = subdivide_bundle.verify(args.source, args.out, args.fields)
    print(
        f"OK {args.out} | {row['source_cells']} -> {row['target_cells']} Tet4 | {len(row['stages'])} batches"
    )
    return 0


def _hanging(args):
    from . import hanging_tet

    if args.command == "hanging-tet":
        row = hanging_tet.export(
            args.source, args.fields, load_json(args.settings) if args.settings else {}, args.out
        )
    else:
        row = hanging_tet.verify(args.source, args.fields, args.out)
    print(
        f"OK {args.out} | {row['cells']} Tet4 | {row['slaves']} dependent nodes | patch error {row['flux_patch_error']:.3g}"
    )
    return 0


def _profile(args):
    from . import profile_sweep

    if args.command.startswith("profile-tet"):
        row = (
            profile_sweep.export_tet(args.settings, args.out)
            if args.command == "profile-tet"
            else profile_sweep.verify_tet_sweep(args.out)
        )
        print(
            f"OK {args.out} | {row['cells']} Tet4 | volume difference {row['relative_volume_change']:.4%}"
        )
    else:
        row = (
            profile_sweep.export(args.settings, args.out)
            if args.command == "profile-sweep"
            else profile_sweep.verify(args.out)
        )
        print(
            f"OK {args.out} | {row['quads']} Quad4 | {row['triangles']} Tri3 | {row.get('hex8', 0)} Hex8 | {row.get('wedge6', 0)} Wedge6"
        )
    return 0


def _dual(args):
    from . import dual_poly

    if args.command == "dual-poly":
        cfg = load_json(args.settings) if args.settings else {}
        if not isinstance(cfg, dict):
            raise ValueError("expected dual settings object")
        if args.split_nonconvex:
            cfg["split_nonconvex"] = True
        row = dual_poly.export(args.source, cfg, args.out, args.fields)
    else:
        row = dual_poly.verify(args.source, args.out, args.fields)
    print(
        f"OK {args.out} | {row['cells']} polyhedra | {row['nonconvex']} nonconvex | {row['interface_faces']} material faces"
    )
    return 0


def _cut(args):
    from . import cut_volume

    if args.command == "cut-volume":
        row = cut_volume.export(args.source, load_json(args.settings), args.out, args.fields)
    else:
        row = cut_volume.verify(args.source, args.out, args.fields)
    print(
        f"OK {args.out} | {row['cells']} cells | {row['fragments']} fragments | max coverage error {max(row['target_coverage_error'], row['source_coverage_error']):.3g}"
    )
    return 0


def _recut(args):
    from . import cut_motion

    if args.command == "moving-cut":
        row = cut_motion.export(args.source, args.motion, load_json(args.settings), args.out)
    else:
        row = cut_motion.verify(args.source, args.motion, args.out)
    print(
        f"OK {args.out} | {len(row['frames'])} frames | {row['frames'][-1]['cells']} cells in final frame"
    )
    return 0


def _fit(args):
    from . import cell_fill

    tet = args.command.startswith("fit-tet")
    if args.command.endswith("-check"):
        row = cell_fill.verify(args.source, args.out, all_tet=tet)
    else:
        row = cell_fill.export(args.source, load_json(args.settings), args.out, all_tet=tet)
    print(
        f"OK {args.out} | {row['hex8']} regular core cells | {row['pyramid5']} Pyramid5 | {row['tet4']} Tet4 | min mean ratio {row['min_tet_mean_ratio']:.6g}"
    )
    return 0


def _march(args):
    from . import tet_march

    if args.command == "advance-tet":
        row = tet_march.export(args.source, load_json(args.settings), args.out)
    else:
        row = tet_march.verify(args.source, args.out)
    print(
        f"OK {args.out} | {row['added_cells']} advanced Tet4 | {row['wall_spacing']['face_coverage']:.2%} spacing coverage"
    )
    return 0


def _recombine(args):
    from . import recombine

    if args.command == "recombine":
        row = recombine.export(args.source, load_json(args.settings), args.out)
    else:
        row = recombine.verify(args.source, args.out)
    print(
        f"OK {args.out} | {row['wedge6']} Wedge6 | {row['pyramid5']} Pyramid5 | {row['tet4']} Tet4 | {row['full_face_coverage']:.2%} full wedge coverage"
    )
    return 0


def _mixed_fe(args):
    from . import mixed_fe

    if args.command == "mixed-fe":
        row = mixed_fe.export(
            args.source, load_json(args.settings) if args.settings else {}, args.out
        )
    else:
        row = mixed_fe.verify(args.source, args.out)
    print(
        f"OK {args.out} | {row['cells']} elements | flux error {row['flux_error']:.3g} | {row['unresolved_quadrature']} unresolved quadratures"
    )
    return 0


def _cad_sweep(args):
    from . import cad_sweep

    row = (
        cad_sweep.export(args.source, load_json(args.settings), args.out)
        if args.command == "cad-sweep"
        else cad_sweep.verify(args.source, args.out)
    )
    print(
        f"OK {args.out} | {row['hex8']} Hex8 | {row['wedge6']} Wedge6 | {row.get('tet4', 0)} companion Tet4 | "
        f"maximum CAD volume discrepancy {row['max_volume_error']:.4%}"
    )
    return 0


def _image(args):
    from . import image_tet

    if args.command == "image-tet":
        row = image_tet.export(
            args.image, load_json(args.settings) if args.settings else {}, args.out
        )
    else:
        row = image_tet.verify(args.image, args.out)
    print(
        f"OK {args.out} | {row['tet4']} Tet4 | {row['components']} materials/components | "
        f"shift {row['max_shift_vox']:.5g} vox | volume error {row['max_component_volume_error']:.3g}"
    )
    return 0


def register(commands):
    def pair(
        name,
        handler,
        description,
        *,
        inputs=("source",),
        settings="required",
        fields=None,
        option=None,
        flag=None,
        strict=False,
    ):
        """Generator/replay pairs use the same input order and archive their settings."""
        for check in (False, True):
            cmd = commands.add_parser(
                name + ("-check" if check else ""), help=("replay " if check else "") + description
            )
            for key in inputs:
                cmd.add_argument(key, type=Path)
            if fields:
                cmd.add_argument("--fields", type=Path, required=fields == "required")
            if option:
                cmd.add_argument("--" + option, type=Path)
            if check:
                cmd.add_argument("out", type=Path)
            else:
                if settings == "positional":
                    cmd.add_argument("settings", type=Path)
                elif settings:
                    cmd.add_argument("--settings", type=Path, required=settings == "required")
                if flag:
                    cmd.add_argument("--" + flag, action="store_true")
                cmd.add_argument("-o", "--out", type=Path, required=True)
            if strict:
                cmd.add_argument("--strict", action="store_true")
            cmd.set_defaults(advanced=handler)

    pair(
        "cad-sweep",
        _cad_sweep,
        "automatically partition translational CAD regions and sweep compatible profiles",
    )
    pair(
        "image-tet",
        _image,
        "conforming material tetrahedra from a labelled 3D image",
        inputs=("image",),
        settings="optional",
    )
    pair("advance-tet", _march, "advance anisotropic tetrahedra from the tagged fluid wall")
    pair(
        "quad-surface",
        _quad,
        "pair tagged wall triangles with protected edges",
        settings="optional",
    )
    pair("quad-layers", _quad, "grow quad-dominant layers with conforming pyramid transitions")
    pair(
        "recombine",
        _recombine,
        "recover conforming Wedge6 and Pyramid5 groups from anisotropic Tet4",
    )
    pair(
        "mixed-fe",
        _mixed_fe,
        "mixed-element mass, diffusion, quadrature and affine patch tests",
        settings="optional",
    )
    pair("fit-tet", _fit, "fill a clipped volume with conforming Tet4 elements")
    pair("cartesian-core", _fit, "preserve a Cartesian core with Pyramid5 and Tet4 transitions")
    pair(
        "moving-cut",
        _recut,
        "cut a moving tagged Tet4 domain on a spatial background",
        inputs=("source", "motion"),
    )
    pair(
        "cut-volume",
        _cut,
        "clip a tagged Tet4 domain to Cartesian, octree or Voronoi regions",
        fields="optional",
    )
    pair(
        "dual-poly",
        _dual,
        "material-separated barycentric dual polyhedra",
        fields="optional",
        settings="optional",
        flag="split-nonconvex",
    )
    for name in ("profile-sweep", "profile-tet"):
        pair(
            name,
            _profile,
            "mesh a thin strip or closed profile and optionally sweep it",
            inputs=(),
            settings="positional",
        )
    pair(
        "hanging-tet",
        _hanging,
        "local Tet4 refinement with midpoint constraints and a reduced P1 operator",
        fields="required",
        settings="optional",
    )
    pair(
        "subdivide-tet",
        _subdivide,
        "conforming all-edge or recursive longest-edge subdivision",
        fields="optional",
        settings="optional",
    )
    pair(
        "adaptive-tet10",
        _adaptive_order,
        "elevate by geometry error and constrain Tet4/Tet10 transitions",
        option="prescription",
    )
    pair(
        "adaptive-tet10-report",
        _order_report,
        "inspect radial error on the unwrapped tube and individual Tri6 faces",
        inputs=("source", "archive"),
        settings=None,
    )
    pair(
        "tet10-fe",
        _tet10_fe,
        "assemble P1 or constrained P1/P2 operators on verified Tet4/Tet10 geometry",
        inputs=("source", "archive"),
        settings="optional",
        option="prescription",
    )
    pair(
        "dynamic-layers",
        _dynamic,
        "add or remove layers during prescribed wall motion",
        inputs=("source", "motion"),
    )
    pair(
        "transfer-interface",
        _interface,
        "conservative nonmatching P1 trace motion and load transfer",
        settings=None,
    )
    pair(
        "ale-balance",
        _balance,
        "audit moving Tet4 channels and produce per-cell refinement indicators",
        inputs=("source", "history"),
        settings="optional",
    )
    pair(
        "regrid-tet",
        _regrid,
        "substep and remesh prescribed ALE motion",
        inputs=("source", "motion"),
        settings="optional",
    )
    pair(
        "improve-tet",
        _improve,
        "cycle Tet4 collapse, flip, smoothing and insertion",
        settings="optional",
    )
    pair(
        "mesh-study-trends",
        _trends,
        "analyze unequal-spacing convergence and write a local interactive report",
        settings=None,
    )
    pair(
        "mesh-study-wall",
        _study_wall,
        "compare FSI wall fields on common triangles and mark incident cells",
        settings="optional",
    )
    pair(
        "gap-audit",
        _gap_audit,
        "measure actual wall-to-wall Tet4 intervals along fixed lines",
        settings="positional",
        strict=True,
    )
    pair(
        "inlet-profile",
        _inlet_profile,
        "solve a planar Poisson profile per lumen and write a cyclic EONSim inlet",
        settings="positional",
        option="results",
    )

    cmd = commands.add_parser(
        "insert-layers", help="deform an existing Tet4 core and insert Wedge6 layers"
    )
    cmd.add_argument("source", type=Path)
    cmd.add_argument("settings", type=Path)
    cmd.add_argument("-o", "--out", type=Path, required=True)
    cmd.set_defaults(advanced=_insert)

    cmd = commands.add_parser("interface-example", help="build a nonmatching P1 trace example")
    cmd.add_argument("source", type=Path)
    cmd.add_argument("-o", "--out", type=Path, required=True)
    cmd.set_defaults(advanced=_interface)

    cmd = commands.add_parser("adapt-prisms", help="adapt Wedge6 layers from wall error indicators")
    cmd.add_argument("source", type=Path)
    cmd.add_argument("indicators", type=Path)
    cmd.add_argument("--settings", type=Path)
    cmd.add_argument("-o", "--out", type=Path, required=True)
    cmd.set_defaults(advanced=_prisms)
    cmd = commands.add_parser(
        "mesh-study-run", help="build, solve and measure fixed-step EONSim FSI families"
    )
    cmd.add_argument("settings", type=Path)
    cmd.add_argument("--solver", type=Path, required=True)
    cmd.add_argument("--extend-from", type=Path, help="reuse an audited study and add finer levels")
    cmd.add_argument("--timeout", type=float, default=300.0)
    cmd.add_argument("-o", "--out", type=Path, required=True)
    cmd.add_argument("--strict", action="store_true")
    cmd.set_defaults(advanced=_study)
    cmd = commands.add_parser(
        "mesh-study-check", help="re-evaluate final cycle from saved EONSim fields"
    )
    cmd.add_argument("out", type=Path)
    cmd.add_argument("--strict", action="store_true")
    cmd.set_defaults(advanced=_study)
    cmd = commands.add_parser(
        "mesh-study-time", help="separate period drift from time-step error on one study mesh"
    )
    cmd.add_argument("source", type=Path)
    cmd.add_argument("--direction", choices=("tangential", "normal", "core"), required=True)
    cmd.add_argument("--level", type=int, required=True, help="one-based level in the direction")
    cmd.add_argument("--periods", type=int, required=True)
    cmd.add_argument("--steps-per-period", type=int, nargs="+", metavar="N")
    cmd.add_argument("--solver", type=Path, required=True)
    cmd.add_argument("--timeout", type=float, default=300.0)
    cmd.add_argument("-o", "--out", type=Path, required=True)
    cmd.add_argument("--strict", action="store_true")
    cmd.set_defaults(advanced=_study_time)
    cmd = commands.add_parser(
        "mesh-study-time-check", help="replay temporal comparisons from the original solver fields"
    )
    cmd.add_argument("source", type=Path)
    cmd.add_argument("out", type=Path)
    cmd.add_argument("--strict", action="store_true")
    cmd.set_defaults(advanced=_study_time)


def _study_time(args):
    from . import study_time

    if args.command == "mesh-study-time":
        options = dict(
            direction=args.direction,
            level=args.level,
            periods=args.periods,
            steps_per_period=args.steps_per_period,
        )
        report = study_time.run(args.source, args.out, args.solver, options, timeout=args.timeout)
    else:
        report = study_time.verify(args.source, args.out)
    names = ("source_reproduced", "periods_passed", "refinement_passed", "passed")
    print(json.dumps({key: report[key] for key in names}))
    return int(args.strict and not report["passed"])


def _inlet_profile(args):
    from . import inlet_profile

    if args.command == "inlet-profile":
        result = inlet_profile.export(
            args.source, load_json(args.settings), args.out, results=args.results
        )
    else:
        result = inlet_profile.verify(args.source, args.out, results=args.results)
    print(f"OK {args.out} | {len(result['channels'])} inlet patches | {result['phases']} phases")
    return 0


def _study_wall(args):
    from . import study_wall

    if args.command == "mesh-study-wall":
        options = load_json(args.settings) if args.settings else {}
        report = study_wall.export(args.source, options, args.out)
    else:
        report = study_wall.verify(args.source, args.out)
    print(json.dumps({k: len(v["pairs"]) for k, v in report["families"].items()}))
    return 0


def _trends(args):
    from . import study_trends

    run = study_trends.export if args.command == "mesh-study-trends" else study_trends.verify
    report = run(args.source, args.out)
    print(json.dumps({k: v["observed_passed"] for k, v in report["families"].items()}))
    return 0


def _study(args):
    from . import fsi_study

    if args.command == "mesh-study-run":
        report = fsi_study.run(
            args.settings, args.out, args.solver, timeout=args.timeout, extend_from=args.extend_from
        )
    else:
        report = fsi_study.verify(args.out)
    print(json.dumps({k: v["passed"] for k, v in report["families"].items()}))
    return int(args.strict and not report["passed"])
