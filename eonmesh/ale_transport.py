"""Offline Tet4 face-flux audit and passive transport for a fixed ALE topology.

No recovered quantity is fed back to the momentum solve. Interior changes
minimize sum(delta_f**2 / weight_f) subject to finite-volume balance. The
original port data are immutable. Each cell keeps its reference-volume
fraction of the incompatible flux in its own face-connected channel.
"""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from .ale_motion import segment_minimum
from .swept_contact import check_swept
from .swept_contact import settings as contact_limits


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def area(p):
    return 0.5 * np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])


def volumes(p, cells):
    a, b, c, d = p[cells].transpose(1, 0, 2)
    v = dot(b - a, np.cross(c - a, d - a)) / 6
    if not np.isfinite(v).all() or np.min(v) <= 0:
        raise ValueError("inverted or invalid tetrahedron")
    return v


class FaceBalance:
    """Oriented faces, outward from cell i and inward to j, j=-1 on boundary."""

    def __init__(
        self, points, cells, *, weights="area_over_distance", fluid_components=1, swept_contact=None
    ):
        self.contact_limits = contact_limits({} if swept_contact is None else swept_contact)
        if type(fluid_components) is not int or fluid_components not in (1, 2):
            raise ValueError("expected one or two fluid components")
        p = np.asarray(points, float)
        t = np.asarray(cells)
        if (
            p.ndim != 2
            or p.shape[1] != 3
            or not np.isfinite(p).all()
            or t.ndim != 2
            or t.shape[1] != 4
            or not len(t)
            or t.dtype.kind not in "iu"
            or t.min() < 0
            or t.max() >= len(p)
            or len(np.unique(np.sort(t, axis=1), axis=0)) != len(t)
        ):
            raise ValueError("invalid Tet4 connectivity")
        self.t = t.copy()
        self.nnode = len(p)
        v = volumes(p, t)
        self.reference_volumes = v
        f = t[:, [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]].reshape(-1, 3)
        _, k, mapping, count = np.unique(
            np.sort(f, axis=1), axis=0, return_index=True, return_inverse=True, return_counts=True
        )
        if np.any(count > 2):
            raise ValueError("nonmanifold face")
        last = np.full(len(k), -1)
        np.maximum.at(last, mapping.ravel(), np.arange(len(f)))
        self.i = k // 4
        self.j = np.where(count == 2, last // 4, -1)
        self.face = f[k].copy()
        self.inner = np.flatnonzero(self.j >= 0)
        self.boundary = np.flatnonzero(self.j < 0)
        a, b = self.i[self.inner], self.j[self.inner]
        av = area(p[self.face])
        centers = p[t].mean(axis=1)
        if np.any(dot(av[self.inner], centers[b] - centers[a]) <= 0):
            raise ValueError("inconsistent internal orientation")
        if weights == "area_over_distance":
            w = np.linalg.norm(av[self.inner], axis=1) / np.linalg.norm(
                centers[b] - centers[a], axis=1
            )
        elif weights == "uniform":
            w = np.ones(len(a))
        else:
            raise ValueError("unknown face norm")
        self.weights = w
        self.incidence = sparse.csc_matrix(
            (
                np.r_[np.ones(len(a)), -np.ones(len(a))],
                (np.r_[a, b], np.tile(np.arange(len(a)), 2)),
            ),
            shape=(len(t), len(a)),
        )
        graph = self.incidence @ sparse.diags(w) @ self.incidence.T
        count, component = sparse.csgraph.connected_components(graph, directed=False)
        if count != fluid_components:
            raise ValueError(f"expected {fluid_components} face-connected fluid component(s)")
        if count > 1:
            vertex = np.full(len(p), -1)
            vertex[t] = component[:, None]
            if np.any(vertex[t] != component[:, None]):
                raise ValueError("independent fluid components share nodes")
        self.component = component
        self.share = v / np.bincount(component, weights=v)[component]
        # The graph Laplacian has one constant null mode per channel.
        anchors = np.unique(component, return_index=True)[1]
        self.free = np.setdiff1d(np.arange(len(t)), anchors, assume_unique=True)
        self.solve = splu(graph[self.free][:, self.free].tocsc()).solve if len(self.free) else None

    def geometry(self, old, new, velocity, dt):
        return self.step_geometry(old, new, velocity, dt)[:4]

    def step_geometry(self, old, new, velocity, dt, *, initial_velocity=None, contact_report=None):
        """Evaluate a linear nodal trajectory, retaining the worst interior Jacobian.

        With both endpoint velocities Simpson integration is exact for P1
        velocity linear in time on a moving face. With only the final velocity,
        keep the backward-Euler exchange used by existing callers.
        """
        x, y, u = map(lambda a: np.asarray(a, float), (old, new, velocity))
        if (
            any(a.shape != (self.nnode, 3) or not np.isfinite(a).all() for a in (x, y, u))
            or not np.isfinite(dt)
            or dt <= 0
        ):
            raise ValueError("invalid moving grid or time step")
        before, after = volumes(x, self.t), volumes(y, self.t)
        jacobian, when = segment_minimum(x, y, self.t, self.reference_volumes)
        if jacobian.min() <= 0:
            raise ValueError("inverted swept tetrahedron between frames")
        contact = check_swept(x, y, self.face[self.boundary], "ALE boundary", **self.contact_limits)
        old_area = area(x[self.face])
        mid_area = area(((x + y) / 2)[self.face])
        new_area = area(y[self.face])
        w = (y - x)[self.face].mean(axis=1)
        right = dt * u[self.face].mean(axis=1) - w
        relative = dot(new_area, right)
        if initial_velocity is not None:
            u0 = np.asarray(initial_velocity, float)
            if u0.shape != u.shape or not np.isfinite(u0).all():
                raise ValueError("invalid initial velocity")
            left = dt * u0[self.face].mean(axis=1) - w
            relative = (dot(old_area, left) + 2 * dot(mid_area, left + right) + relative) / 6
        swept = dot(w, (old_area + 4 * mid_area + new_area) / 6)
        if not np.isfinite(relative).all() or not np.isfinite(swept).all():
            raise ValueError("nonfinite face exchange")
        error = abs(self.net(swept) - (after - before))
        scale = np.maximum(before, after)
        # Roundoff also scales with the amount swept by a translating mesh.
        np.maximum.at(scale, self.i, abs(swept))
        np.maximum.at(scale, self.j[self.inner], abs(swept[self.inner]))
        if np.any(error > 5.0e-12 * scale):
            raise ValueError("swept-volume geometry check failed")
        if contact_report is not None:
            contact_report.update(contact)
        return before, after, relative, swept, jacobian, when

    def net(self, q):
        return np.bincount(self.i, weights=q, minlength=len(self.t)) - np.bincount(
            self.j[self.inner], weights=q[self.inner], minlength=len(self.t)
        )

    def recover(self, before, after, raw):
        """Single-channel scalar drift. Dual flows require separate diagnostics."""
        if self.component.max():
            raise ValueError("use recover_components for independent fluid components")
        corrected, defect, error = self.recover_components(before, after, raw)
        return corrected, defect, float(error[0])

    def recover_components(self, before, after, raw):
        """Return corrected exchanges, cell defects and signed per-channel drifts."""
        before, after, raw = (np.asarray(a, float) for a in (before, after, raw))
        if (
            raw.shape != self.i.shape
            or before.shape != self.share.shape
            or after.shape != before.shape
            or not np.isfinite(raw).all()
            or not np.isfinite([before, after]).all()
            or min(before.min(), after.min()) <= 0
        ):
            raise ValueError("invalid step volumes")
        defect = after - before + self.net(raw)
        error = np.bincount(self.component, weights=defect)
        target = self.share * error[self.component]
        corrected = raw.copy()
        if self.solve is not None:
            psi = np.zeros_like(defect)
            psi[self.free] = self.solve((target - defect)[self.free])
            corrected[self.inner] += self.weights * (self.incidence.T @ psi)
        scale = np.zeros(len(error))
        np.maximum.at(scale, self.component, np.maximum(before, after))
        np.maximum.at(scale, self.component[self.i], abs(raw))
        residual = after - before + self.net(corrected) - target
        if not np.isfinite(residual).all() or np.any(
            abs(residual) > 1.0e-10 * scale[self.component]
        ):
            raise ValueError("face balance projection failed")
        return corrected, defect, error

    def section_matrix(self, records):
        index = {tuple(sorted(row)): k for k, row in enumerate(self.face)}
        a, b, c = [], [], []
        seen = set()
        for face, opposite, section in records:
            key = tuple(sorted(face))
            k = index[key]
            if k in seen or opposite in key or not 0 <= section < 4096:
                raise ValueError("invalid or repeated integration face")
            seen.add(k)
            if opposite in self.t[self.i[k]]:
                sign = 1
            elif self.j[k] >= 0 and opposite in self.t[self.j[k]]:
                sign = -1
            else:
                raise ValueError("missing section owner")
            a.append(section)
            b.append(k)
            c.append(sign)
        if not a:
            raise ValueError("no integration sections")
        return sparse.csr_matrix((c, (a, b)), shape=(max(a) + 1, len(self.face)))

    def transport(self, after, flux):
        """Implicit upwind tracer solve. All external inflows carry no tracer."""
        a, b = self.i[self.inner], self.j[self.inner]
        q = flux[self.inner]
        donor = np.where(q >= 0, a, b)
        lost = np.bincount(
            self.i[self.boundary], weights=flux[self.boundary].clip(min=0), minlength=len(self.t)
        )
        matrix = sparse.diags(after + lost) + sparse.csc_matrix(
            (np.r_[q, -q], (np.r_[a, b], np.tile(donor, 2))), shape=(len(self.t), len(self.t))
        )
        return splu(matrix.tocsc()).solve, lost


def pulse_washout(domain, initial, steps, dt, *, periods=100):
    """Repeat one accepted cycle. Stop after 90% FL clearance or right-censor."""
    marked = np.asarray(initial, bool)
    if (
        marked.shape != domain.share.shape
        or not marked.any()
        or not steps
        or dt <= 0
        or periods < 1
    ):
        raise ValueError("invalid tracer initial state")
    # Use the preceding cycle's end as the initial geometry. The last frame of
    # each replay is exactly that same geometry, with no tracer reset.
    mass = steps[-1][0] * marked
    original = mass.sum()
    stages = [(after, *domain.transport(after, q)) for after, q in steps]
    previous = 1.0
    events = {}
    history = []
    worst = outflow = 0.0
    maximum = 1.0
    for k in range(periods * len(steps)):
        after, solve, lost = stages[k % len(stages)]
        u = solve(mass)
        if not np.isfinite(u).all() or u.min() < -1.0e-10:
            raise ValueError("negative or nonfinite tracer")
        maximum = max(maximum, float(u.max()))
        mass = u * after
        outflow += np.dot(lost, u)
        worst = max(worst, abs(mass.sum() + outflow - original) / original)
        remaining = mass[marked].sum() / original
        for key, level in (("half_s", 0.5), ("ninety_percent_removed_s", 0.1)):
            if key not in events and remaining <= level < previous:
                events[key] = float((k + (previous - level) / (previous - remaining)) * dt)
        if (k + 1) % len(steps) == 0:
            history.append([float((k + 1) * dt), float(remaining), float(mass.sum() / original)])
            if len(events) == 2:
                break
        previous = remaining
    if worst > 1.0e-9:
        raise ValueError("tracer inventory not conserved")
    return {
        **events,
        "max_relative_tracer_defect": float(worst),
        "peak_concentration": maximum,
        "end_s": float((k + 1) * dt),
        "right_censored": len(events) != 2,
        "history_t_FL_total": history,
    }
