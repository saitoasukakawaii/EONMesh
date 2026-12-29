"""Projected global Q1 mesh optimization. Coordinates are in millimetres.

The low-level routine can also untangle an intermediate grid. Only publish
meshes after rechecking topology and the determinant throughout every cell.
"""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from . import centerline_hex as hx


def compile_optimizer(directory, threads=1, *, repair=False):
    """Build into a private directory. No compiler is needed at package import."""
    cxx = shutil.which(os.environ.get("CXX", "g++"))
    if not cxx:
        raise ValueError("Provide a C++17 compiler via CXX or install g++")
    name = "hex_repair" if repair else "hex_optimize"
    target = Path(directory).resolve() / (name + ".exe")
    command = [cxx, "-std=c++17", "-O3", "-fno-math-errno"]
    if threads > 1:
        command.append("-fopenmp")
    command.extend([str(Path(__file__).with_name(name + ".cpp").resolve()), "-o", str(target)])
    subprocess.run(command, check=True, cwd=directory)
    return target


def relocate(
    v,
    c,
    *,
    levels=None,
    anchors=None,
    planes=None,
    iterations=40,
    threads=1,
    threshold=0.7,
    shape=1.0,
    shear=3.0,
    diagonal=3.0,
    angular=1.0,
    barrier=0.2,
    floor=0.15,
    layer_weight=1.0,
    taper=0.0,
    target_mm=0.0,
    recovery=0.0,
    epsilon=0.0,
    volume=0.04,
    executable=None,
    verbose=False,
    memory=0,
    reference_mm=0.0,
    stretch=0.0,
    feasibility=0.0,
    certificate=0.0,
    depth_bounds_mm=(0.0, 0.0),
    fsi_weight=0.0,
    boundary_fractions=(1.0, 0.0),
    focus=0.0,
    wall_motion_mm=0.0,
    tangent_mm=0.5,
    pitch_weight=0.0,
    corner_mix=0.0,
    det_barrier=0.0,
    pitch_band=0.0,
    size_focus=0.0,
    angle_weight=0.0,
    core_edge_range_mm=(0.0, 0.0),
    edge_weight=0.0,
    include_wall_edges=False,
    target_relaxation=0.0,
    wall_edge_range_mm=(0.0, 0.0),
    wall_edge_weight=0.0,
    defect_weight=0.0,
    defect_target=0.3,
    bounded_focus=False,
    fit=None,
):
    """Return coordinates and [iteration, energy, minimum SJ, step].

    Use -2 for pinned points and -1 for free points. Nonnegative anchors
    reference fixed wall points. Nonzero plane normals constrain displacements.
    Set level > 0 on anisotropic cells to omit the isotropic shape penalty.
    When fit is provided, layers represent full-depth collapsed columns.
    A positive feasibility threshold then also covers those columns.
    In feasibility mode corner_mix varies the margin from a mean-ratio bound
    (0) to a scaled Jacobian bound (1). A positive certificate penalizes Bernstein determinant coefficients below
    certificate times the cube of reference_mm (default RMS edge length).
    For certified starting cells, a positive det_barrier adds a log penalty
    and rejects moves that undermine the interior margin. Set certificate
    to the desired relative margin (e.g. 0.025).
    Optional nonzero depth_bounds_mm replace the exact length constraint with
    quadratic penalties of weight recovery. Nonzero fsi_weight adds skew,
    diagonal ratio, taper, face warpage, shape and core stretch penalties. In a collapsed stack pass
    (first height/depth, 1-last height/depth) to represent both ends.
    A positive focus applies log(1+loss/focus**2) with unit slope at zero.
    bounded_focus replaces that loss with loss/(1+loss/focus**2), useful
    in final passes when the heavily distorted elements are protected
    separately by positive defect_weight.
    Positive wall_motion_mm permits each unpinned anchor to slide within
    its tangent plane. This translates the core endpoint with the wall.
    Project back to the actual reference geometry after a sliding step.
    Use pitch_weight only on collapsed stacks. pitch_band is the allowed
    relative error without penalty, and size_focus can soften outliers.
    Nonzero angle_weight adds face-angle, corner shear, core edge ratio
    and inverse Frobenius condition to the FSI penalty. A nonzero edge_weight penalizes excursions outside
    core_edge_range_mm=(minimum, maximum) on core cells. With a collapsed
    stack include_wall_edges also penalizes the four outer edges. Set a
    positive wall_edge_weight with wall_edge_range_mm to apply a separate
    soft interval to those four edges, overriding include_wall_edges. This
    penalty is independent of the robust pitch objective. Always
    audit the final mesh. target_relaxation in [0,1] interpolates between
    the FSI and general shape targets in the optimization objective. The
    final audit always uses the two original tables without relaxation.
    A positive defect_weight adds a second, unattenuated objective to
    repair the most distorted elements. Its corner SJ goal defect_target
    ranges from 0.235 (severe distortion) to 0.535 (near the general
    thresholds). Neither objective by itself guarantees a passing mesh.
    """
    n, m = len(v), len(c)
    levels = np.zeros(m, "i4") if levels is None else np.asarray(levels)
    anchors = np.full(n, -1, "i4") if anchors is None else np.asarray(anchors)
    planes = np.zeros((n, 3)) if planes is None else np.asarray(planes)
    params = np.array(
        [
            threshold,
            shape,
            shear,
            diagonal,
            angular,
            barrier,
            floor,
            layer_weight,
            taper,
            target_mm,
            recovery,
            epsilon,
            volume,
            reference_mm,
            stretch,
            feasibility,
            certificate,
            *depth_bounds_mm,
            fsi_weight,
            *boundary_fractions,
            focus,
            wall_motion_mm,
            tangent_mm,
            pitch_weight,
            corner_mix,
            det_barrier,
            pitch_band,
            size_focus,
            angle_weight,
            *core_edge_range_mm,
            edge_weight,
            float(include_wall_edges),
            target_relaxation,
            *wall_edge_range_mm,
            wall_edge_weight,
            defect_weight,
            defect_target,
            float(bounded_focus),
        ],
        "<f8",
    )
    if (
        not n
        or not m
        or v.shape != (n, 3)
        or c.shape != (m, 8)
        or levels.shape != (m,)
        or anchors.shape != (n,)
        or planes.shape != (n, 3)
        or n >= 2**31
        or m >= 2**28
        or not all(a.dtype.kind in "iu" for a in (anchors, levels, c))
        or min(c.min(), levels.min()) < 0
        or c.max() >= n
        or levels.max() > 128
        or anchors.min() < -2
        or anchors.max() >= n
        or not np.isfinite(v).all()
        or not np.isfinite(planes).all()
        or not np.isfinite(params).all()
        or type(iterations) is not int
        or not 0 <= iterations <= 10000
        or type(threads) is not int
        or not 1 <= threads <= 256
        or type(memory) is not int
        or not 0 <= memory <= 32
        or not 0 < threshold <= 1
        or not 0 < barrier <= 1
        or not -1 <= floor <= 1
        or params.shape != (42,)
        or type(bounded_focus) is not bool
        or (bounded_focus and focus == 0.0)
        or not 0.235 <= defect_target <= 0.535
        or any(
            len(pair) != 2
            for pair in (
                depth_bounds_mm,
                boundary_fractions,
                core_edge_range_mm,
                wall_edge_range_mm,
            )
        )
        or (wall_edge_weight and not 0.0 < params[36] <= params[37])
        or not 0.0 <= target_relaxation <= 1.0
        or (edge_weight and not 0.0 < params[31] <= params[32])
        or pitch_band >= 1.0
        or (det_barrier and not certificate)
        or not 0.0 <= corner_mix <= 1.0
        or tangent_mm <= 0.0
        or params[17] > params[18]
        or not 0.0 < params[20] <= 1.0
        or not 0.0 <= params[21] < 1.0
        or (params[18] > 0.0 and (target_mm != 0.0 or recovery <= 0.0))
        or (params[1:5] < 0).any()
        or (params[7:] < 0).any()
        or layer_weight <= 0
    ):
        raise ValueError("Invalid Hex8 optimizer input")
    on = anchors >= 0
    if on.any():
        delta = v[on] - v[anchors[on]]
        walls = anchors[on]
        sliding = walls[anchors[walls] != -2]
        if len(sliding) and (
            wall_motion_mm <= 0.0
            or params[18] > 0.0
            or np.any(anchors[sliding] != -1)
            or len(np.unique(sliding)) != len(sliding)
            or (fit is None and (hx.norm(planes[sliding]) < 1.0e-12).any())
        ):
            raise ValueError("A sliding anchor requires a unique column and a tangent plane")
        if (hx.norm(delta) <= 1.0e-12).any() or (
            abs((hx.unit(planes[on]) * delta).sum(1)) > 1.0e-8
        ).any():
            raise ValueError("A column requires a distinct, coplanar wall endpoint")
    with tempfile.TemporaryDirectory(prefix="hex8_") as tmp:
        wd = Path(tmp)
        exe = Path(executable).resolve() if executable else compile_optimizer(wd, threads)
        if fit is not None:
            fit.write(wd / "fit.bin", n, m, levels)
        with (wd / "input.bin").open("wb") as stream:
            np.array([n, m, iterations, threads, int(verbose), memory], "<i4").tofile(stream)
            params.tofile(stream)
            for a, kind in (
                (v, "<f8"),
                (c, "<i4"),
                (levels, "<i4"),
                (anchors, "<i4"),
                (planes, "<f8"),
            ):
                a.astype(kind, copy=False).tofile(stream)
        run = subprocess.run([str(exe)], stderr=subprocess.PIPE, cwd=wd)
        if run.returncode:
            raise ValueError(
                "Hex8 optimization failed: " + run.stderr.decode(errors="replace").strip()
            )
        result = np.fromfile(wd / "points.bin", "<f8").reshape(v.shape)
        history = np.loadtxt(wd / "history.dat", ndmin=2)
    h0 = hx.norm(v[on] - v[anchors[on]])
    h1 = hx.norm(result[on] - result[anchors[on]])
    goal = target_mm if target_mm else h0
    if (
        not np.isfinite(result).all()
        or not np.isfinite(history).all()
        or not np.array_equal(v[anchors == -2], result[anchors == -2])
        or (hx.norm(result[anchors[on]] - v[anchors[on]]) > wall_motion_mm + 1.0e-9).any()
        or (
            not params[18]
            and (
                (h1 < np.minimum(h0, goal) - 1.0e-9).any()
                or (h1 > np.maximum(h0, goal) + 1.0e-9).any()
            )
        )
    ):
        raise ValueError("Optimizer violated its constraints")
    return result, history


def polish(
    v,
    c,
    levels,
    planes,
    *,
    target=0.31,
    trust=0.3,
    sweeps=5,
    threads=1,
    executable=None,
    combined=False,
    guard_fsi=False,
    guard_each=False,
    align_columns_mm=None,
    guard_pitch_mm=None,
    wall_motion_mm=0.0,
    pinned=None,
    size_window=None,
    size_weight=1.0,
    projected=False,
):
    """Improve the minimum score of each incident set of Hex8s.

    By default optimize the minimum corner SJ with wall points fixed.
    combined adds centre SJ, diagonal and edge ratios, core stretch,
    face angles and opposing face normals to the local search score.
    guard_fsi uses the applicable FSI limits for a fixed-wall search. It
    protects already passing elements and the initial worst values. It
    also preserves the minimum Bernstein lower bound and prevents a
    first-layer face that was aligned within 10% from losing this margin.
    This mode is separate from combined and ignores the corner target.
    guard_each additionally protects each passing criterion separately
    for both general and FSI limits, including cells with other failures.
    align_columns_mm instead selects a guarded straight-column rotation
    toward the mean inward normal. Specify the desired wall pitch in mm
    to protect the first-cell aspect ratio relative to actual edge height.
    guard_pitch_mm (>0) instead targets a tangential pitch and the implied
    first-layer aspect ratio. Only incident stars entirely passing the FSI
    rules can move. It requires wall_motion_mm>0 and keeps edge lengths
    already within 10 percent of the pitch inside that band.
    Optional whole-column translations are limited to points on adjacent
    wall triangles. The boolean pinned array spans all input nodes and
    prevents translations at its marked wall nodes.

    size_window accepts a hex_fit.Window and activates the fixed-wall
    per-criterion guard. It also retains volume-equivalent length, mean
    edge length, each passing core edge and first-layer normal spacing.
    Positive size_weight balances sizing and shape in the local score.
    projected=True uses a linearized feasible-direction model followed
    by the nonlinear guards. With a positive wall_motion_mm it slides wall
    points in tangent planes, alternating tilt and rigid translation of
    the length-constrained straight columns. Pin all
    geometric features and recheck intersections and surface deviations
    against the original geometry after such a step.
    """
    n, ne = len(v), len(c)
    if not isinstance(guard_each, bool):
        raise ValueError("Invalid individual quality guard")
    if not isinstance(projected, bool) or (projected and size_window is None):
        raise ValueError("Projected optimization requires an explicit size window")
    if size_window is not None:
        from .hex_fit import Window

        if (
            not isinstance(size_window, Window)
            or align_columns_mm is not None
            or guard_pitch_mm is not None
            or not np.isscalar(size_weight)
            or not np.isfinite(size_weight)
            or size_weight <= 0.0
        ):
            raise ValueError("Invalid size window or incompatible column mode")
        guard_each = True
    if align_columns_mm is not None:
        if (
            isinstance(align_columns_mm, bool)
            or not np.isfinite(align_columns_mm)
            or align_columns_mm <= 0.0
        ):
            raise ValueError("Specify a positive wall pitch in mm for column alignment")
        if not np.any(levels == 1):
            raise ValueError("Column alignment requires first-layer cells")
        guard_each = True
    if guard_each:
        guard_fsi = True
    if not isinstance(guard_fsi, bool) or (
        guard_fsi and (combined or (wall_motion_mm and not projected))
    ):
        raise ValueError("The FSI guard uses fixed walls and its own quality objective")
    if projected and wall_motion_mm and not np.any(levels == 1):
        raise ValueError("Projected wall motion requires a first layer")
    if guard_pitch_mm is not None and (
        not np.isfinite(guard_pitch_mm)
        or guard_pitch_mm <= 0.0
        or wall_motion_mm <= 0.0
        or guard_fsi
        or combined
    ):
        raise ValueError("Pitch repair requires an independent positive wall motion and pitch")
    locked = np.zeros(n, bool) if pinned is None else np.asarray(pinned)
    if (
        not n
        or not ne
        or v.shape != (n, 3)
        or c.shape != (ne, 8)
        or levels.shape != (ne,)
        or planes.shape != v.shape
        or not all(a.dtype.kind in "iu" for a in (c, levels))
        or min(c.min(), levels.min()) < 0
        or c.max() >= n
        or levels.max() > 128
        or not np.isfinite(v).all()
        or not np.isfinite(planes).all()
        or type(threads) is not int
        or not 1 <= threads <= 256
        or type(sweeps) is not int
        or not 1 <= sweeps <= 100
        or not 0.0 < target <= 1.0
        or not 0.0 < trust < 1.0
        or not np.isfinite(wall_motion_mm)
        or wall_motion_mm < 0.0
        or locked.shape != (n,)
        or locked.dtype.kind != "b"
    ):
        raise ValueError("Invalid Hex8 repair input")
    with tempfile.TemporaryDirectory(prefix="hex8_repair_") as tmp:
        wd = Path(tmp)
        exe = (
            Path(executable).resolve()
            if executable
            else compile_optimizer(wd, threads, repair=True)
        )
        with (wd / "stars.bin").open("wb") as stream:
            np.array([n, ne, sweeps, threads], "<i4").tofile(stream)
            mode = 4 if guard_each else 2 if guard_fsi else int(bool(combined))
            if align_columns_mm is not None:
                mode, target = 5, align_columns_mm
            if guard_pitch_mm is not None:
                mode, target = 3, guard_pitch_mm
            if size_window is not None:
                mode = 7 if projected else 6
            np.array([target, trust, wall_motion_mm, mode], "<f8").tofile(stream)
            for a, kind in ((v, "<f8"), (c, "<i4"), (levels, "<i4"), (hx.unit(planes), "<f8")):
                a.astype(kind, copy=False).tofile(stream)
            if wall_motion_mm:
                locked.astype("<i4").tofile(stream)
            if size_window is not None:
                bands = [*size_window.core_mm, *size_window.first_mm, size_weight]
                if projected:
                    bands.extend(size_window.tangent_mm)
                np.array(bands, "<f8").tofile(stream)
        run = subprocess.run([str(exe)], stderr=subprocess.PIPE, cwd=wd)
        if run.returncode:
            raise ValueError(
                "Hex8 optimization failed: " + run.stderr.decode(errors="replace").strip()
            )
        result = np.fromfile(wd / "repaired.bin", "<f8").reshape(v.shape)
        history = np.loadtxt(wd / "repair.dat", ndmin=2, dtype=int)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite repaired point")
    if align_columns_mm is not None:
        _check_alignment(v, result, c[levels == 1], align_columns_mm)
    if guard_pitch_mm is not None or (projected and wall_motion_mm):
        wall = np.unique(c[levels == 1, 4:])
        if not len(wall):
            raise ValueError("Pitch repair requires first-layer cells")
        if np.any(hx.norm(result[wall] - v[wall]) > wall_motion_mm + 1.0e-9) or not np.array_equal(
            result[wall[locked[wall]]], v[wall[locked[wall]]]
        ):
            raise ValueError("Wall motion constraints violated during pitch repair")
    return result, history


def _check_alignment(before, after, first, pitch):
    """Double-precision verification on every actual first-layer face."""
    outer = first[:, 4:]
    if not np.array_equal(before[outer], after[outer]):
        raise ValueError("Wall points moved during column alignment")
    p = before[outer]
    n = hx.unit(np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]))
    edges = hx.norm(p - np.roll(p, 1, axis=1))

    def measure(pts):
        q = pts[first[:, :4]]
        height = hx.norm(p - q)
        lengths = np.c_[edges, hx.norm(q - np.roll(q, 1, axis=1)), height]
        err = abs(lengths.max(1) / lengths.min(1) * height.mean(1) / pitch - 1.0)
        projection = np.einsum("ij,ij->i", (p - q).mean(1), n) / height.mean(1)
        return err, projection

    delta, h = measure(before)
    new_delta, new_h = measure(after)
    if np.any(new_delta > np.maximum(delta, 0.1) + 1.0e-9):
        raise ValueError("Column alignment violated the first-layer aspect ratio guard")
    if np.any(new_h < np.minimum(0.955, h) - 1.0e-9):
        raise ValueError("Column alignment violated the wall projection guard")
