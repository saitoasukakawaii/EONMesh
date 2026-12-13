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
    inspect = commands.add_parser("inspect", help="list surface openings or CAD entity IDs")
    inspect.add_argument("path", type=Path)
    inspect.add_argument("--units", choices=SCALES, default="mm", help="input units for CAD")
    generate = commands.add_parser("build", help="generate and verify a new mesh bundle")
    generate.add_argument("recipe", type=Path)
    generate.add_argument("-o", "--out", type=Path, required=True, help="new output directory")
    verify = commands.add_parser("check", help="recheck a generated bundle")
    verify.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    try:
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
        report = build(args.recipe, args.out) if args.command == "build" else check(args.out)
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
