"""Measure actual wall-to-wall resolution of a Tet4 lumen on fixed survey lines."""

import math
from pathlib import Path

import meshio
import numpy as np

from .bundle_io import _hash
from .channel_transfer import identify
from .gap_view import render
from .lumen_path import _boxes, _candidates, _integer, _intersection, _planes
from .mesh_archive import publish, replay
from .partition import _load
from .schema import FLUID, WALL, keys, load_json, number, vector
from .topology import source_components


def settings(raw):
    keys(raw, ("segments_m", "min_spans"), ("max_span_fraction", "expected_chords", "max_pairs"))
    probes = raw["segments_m"]
    if not isinstance(probes, list) or not 1 <= len(probes) <= 100_000:
        raise ValueError("specify one to 100000 gap measurement segments")
    result = []
    for line in probes:
        if not isinstance(line, list) or len(line) != 2:
            raise ValueError("each gap segment needs two 3D endpoints in metres")
        a, b = (vector(p, "segment endpoint") for p in line)
        length = math.dist(a, b)
        if not 0 < length < math.inf:
            raise ValueError("invalid gap measurement length")
        result.append([a.tolist(), b.tolist()])
    count = raw.get("expected_chords", 1)
    spans = raw["min_spans"]
    limit = raw.get("max_pairs", 2_000_000)
    fraction = number(raw.get("max_span_fraction", 1.0), "max_span_fraction")
    if (
        type(count) is not int
        or count < 1
        or type(spans) is not int
        or spans < 1
        or type(limit) is not int
        or not 1 <= limit <= 100_000_000
        or fraction > 1
    ):
        raise ValueError("invalid gap chord count, resolution or pair budget")
    return dict(
        segments_m=result,
        expected_chords=count,
        min_spans=spans,
        max_span_fraction=fraction,
        max_pairs=limit,
    )


def _chords(candidates, intersection, cells, channels, count):
    """Join intervals exactly. A line on a shared face or edge counts just once."""
    spans = {}
    contacts = set()
    for cid in candidates:
        hit = intersection(cid)
        if hit is None:
            continue
        lo, hi, physical = hit
        for tag, a, b in physical:
            if tag != WALL:
                raise ValueError(f"probe hits a port or other non-wall boundary tag {tag}")
            if a != b:
                raise ValueError("probe follows the physical wall")
            contacts.add(a)
        if lo < hi:
            spans.setdefault((lo, hi), []).append(int(cid))
    pieces = []
    for (lo, hi), owners in sorted(spans.items()):
        owners.sort()
        channel = int(channels[owners[0]])
        if not channel or any(channels[i] != channel for i in owners):
            raise ValueError("coincident segments in distinct fluid channels")
        if len(owners) > 1:
            shared = set(cells[owners[0]])
            for i in owners[1:]:
                shared.intersection_update(cells[i])
            if len(shared) < 2:
                raise ValueError("overlap away from a common edge or face")
        if not pieces or lo > pieces[-1][-1][1]:
            pieces.append([])
        elif lo < pieces[-1][-1][1] or channel != pieces[-1][-1][3]:
            raise ValueError("overlapping or pinched fluid intervals")
        pieces[-1].append((lo, hi, owners, channel))
    if len(pieces) != count:
        raise ValueError(f"expected {count} wall-to-wall chords, found {len(pieces)}")
    endpoints = {t for piece in pieces for t in (piece[0][0], piece[-1][1])}
    if endpoints != contacts:
        raise ValueError("incomplete wall-to-wall coverage or a grazing contact")
    return pieces


def _survey(points, cells, channels, boundary, cfg):
    """Clip using exact integers for input floats and rational intersection parameters."""
    ids = np.flatnonzero(channels)
    probes = np.array(cfg["segments_m"])
    scale = max(float(v).as_integer_ratio()[1] for array in (points, probes) for v in array.flat)
    vertices = [_integer(p, scale) for p in points]
    low, high = points[cells[ids]].min(axis=1), points[cells[ids]].max(axis=1)
    tree = _boxes(low, high, np.arange(len(ids)))
    cache = {}
    tested = 0
    for k, (a, b) in enumerate(probes):
        start, end = _integer(a, scale), _integer(b, scale)

        def clip(cid):
            nonlocal tested
            tested += 1
            if tested > cfg["max_pairs"]:
                raise ValueError("gap measurement pair budget exceeded")
            if cid not in cache:
                cache[cid] = tuple(_planes(cells[cid], vertices, boundary))
            return _intersection(cache[cid], start, end)

        candidates = _candidates(tree, np.minimum(a, b), np.maximum(a, b), low, high)
        try:
            pieces = _chords(
                (int(ids[i]) for i in candidates), clip, cells, channels, cfg["expected_chords"]
            )
        except ValueError as exc:
            raise ValueError(f"gap segment {k}: {exc}") from exc
        yield k, a, b, pieces, tested, (start, end, cache, scale)


def wall_boundary(r, analysis, tags):
    physical = (r[analysis.owners] == FLUID) & (tags > 0)
    return {
        tuple(sorted(f)): int(tag)
        for f, tag in zip(analysis.faces[physical].tolist(), tags[physical])
    }


def _compute(source, options):
    source = Path(source)
    cfg = settings(options)
    digest = _hash(source / "manifest.json")
    p, t, r, analysis, tags, _ = _load(source)
    channels = identify(p, t, r, analysis, tags, source_components(source))
    boundary = wall_boundary(r, analysis, tags)
    lines = []
    records = []
    owners = []
    offsets = [0]
    spans = []
    errors = np.zeros(len(t))
    for k, a, b, pieces, tested, (start, end, _, scale) in _survey(p, t, channels, boundary, cfg):
        length = math.dist(a, b)
        for piece in pieces:
            left, right = piece[0][0], piece[-1][1]
            width = right - left
            channel = piece[0][3]
            few = len(piece) < cfg["min_spans"]
            shares = []
            for lo, hi, ids, _ in piece:
                share = (hi - lo) / width
                fraction = float(share)
                spans_m = float(hi - lo) * length
                marked = few or share > cfg["max_span_fraction"]
                if marked:
                    errors[ids] = np.maximum(errors[ids], fraction)
                shares.append(fraction)
                owners.extend(ids)
                offsets.append(len(owners))
                # Round only once when exporting. Subtracting large, nearly
                # equal floats can otherwise erase a short interval near a node.
                line = np.array(
                    [
                        [float((u + s * (v - u)) / scale) for u, v in zip(start, end)]
                        for s in (lo, hi)
                    ]
                )
                if not spans_m > 0 or not np.isfinite(line).all() or np.array_equal(*line):
                    raise ValueError("gap span is not representable in VTU coordinates")
                lines.extend(line)
                spans.append(
                    dict(
                        Probe=k,
                        Chord=len(records),
                        Channel=channel,
                        Length_m=spans_m,
                        SpanFraction=fraction,
                        Owners=len(ids),
                        Marked=int(marked),
                    )
                )
            records.append(
                dict(
                    segment=k,
                    channel=channel,
                    length_m=float(width) * length,
                    spans=len(piece),
                    max_span_fraction=max(shares),
                    effective_spans=1 / math.fsum(f * f for f in shares),
                    passed=not any(s["Marked"] for s in spans[-len(piece) :]),
                )
            )
    if digest != _hash(source / "manifest.json"):
        raise ValueError("source changed during gap measurement")
    view = meshio.Mesh(
        np.array(lines),
        [("line", np.arange(len(lines)).reshape(-1, 2))],
        cell_data={key: [np.array([s[key] for s in spans])] for key in spans[0]},
    )
    mark = meshio.Mesh(p, [("tetra", t)], cell_data={"Channel": [channels], "GapError": [errors]})
    report = dict(
        format=1,
        settings=cfg,
        source_manifest_sha256=digest,
        candidate_pairs=tested,
        chords=records,
        spans=len(spans),
        shared_spans=sum(s["Owners"] > 1 for s in spans),
        marked_cells=int(np.count_nonzero(errors)),
        passed=all(c["passed"] for c in records),
        failed_chords=sum(not c["passed"] for c in records),
        min_spans=min(c["spans"] for c in records),
        max_span_fraction=max(c["max_span_fraction"] for c in records),
    )
    arrays = {
        "owners.npz": dict(
            offsets=np.asarray(offsets, np.int64), cells=np.asarray(owners, np.int64)
        ),
        "indicators.npz": dict(error=errors),
    }
    return {"spans.vtu": view, "cells.vtu": mark}, arrays, report


def _archive(operation, source, options, out):
    meshes, arrays, report = _compute(source, options)
    page = render(report, meshes["spans.vtu"], arrays["owners.npz"])
    return operation(out, "gaps.json", meshes, arrays, report, views={"index.html": page})


def export(source, options, out):
    return _archive(publish, source, options, out)


def verify(source, out):
    cfg = load_json(Path(out) / "gaps.json")["settings"]
    return _archive(replay, source, cfg, out)
