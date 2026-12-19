"""Primitive validators and shared physical tags. No mesher or stage imports."""

import json
import math
from pathlib import Path

import numpy as np

SCALES = {"m": 1.0, "cm": 0.01, "mm": 0.001, "um": 1e-6}
FLUID, SOLID = 10, 20
WALL, INTERFACE, EXTERIOR = 3, 13, 14


def _unique(pairs):
    obj = dict(pairs)
    if len(pairs) != len(obj):
        raise ValueError("duplicate key in JSON")
    return obj


def load_json(path):
    def reject(literal):
        raise ValueError(f"invalid JSON number: {literal}")

    return json.loads(
        Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique, parse_constant=reject
    )


def keys(obj, required, optional=()):
    if not isinstance(obj, dict):
        raise ValueError("expected a JSON object")
    missing = set(required) - obj.keys()
    unknown = obj.keys() - set(required) - set(optional)
    if missing or unknown:
        raise ValueError(f"missing keys {sorted(missing)}, unknown keys {sorted(unknown)}")


def number(x, name, *, positive=True):
    try:
        valid = type(x) in (float, int) and math.isfinite(x) and (not positive or x > 0)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"{name} must be a finite {'positive ' if positive else ''}number")
    return float(x)


def vector(x, name):
    if not isinstance(x, list) or len(x) != 3:
        raise ValueError(f"{name} requires three coordinates")
    return np.array([number(v, name, positive=False) for v in x])


def is_outlet(tag):
    return tag == 2 or 100 <= tag <= 2_147_483_647
