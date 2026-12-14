"""Reference-only third-layer reconstruction for an accepted BDF2 history.

The extra layer is diagnostic evidence, not a new native checkpoint schema.
Never extrapolate missing states or mutate either accepted target layer.
"""
import numpy as np

from .stabilized_continuity import bdf_rate

_KEYS = ('physical', 'solid_displacement', 'previous_physical', 'previous_displacement')
_WIDTHS = (10, 3, 10, 3)


def validate_chain(states, steps, times, dts):
    """Require three consecutive accepted states and exact linked histories."""
    if len(states) != 3 or len(steps) != 3 or any(type(k) is not int or k <= 0 for k in steps):
        raise ValueError('three consecutive accepted BDF2 states required')
    if tuple(steps) != tuple(range(steps[0], steps[0]+3)):
        raise ValueError('accepted steps are not consecutive')
    times, dts = np.asarray(times, dtype=float), np.asarray(dts, dtype=float)
    if (times.shape != (3,) or dts.shape != (3,) or not np.isfinite(times).all()
            or not np.isfinite(dts).all() or np.any(times <= 0) or np.any(dts <= 0)
            or np.any(np.diff(times) <= 0) or dts[0] > times[0]
            or not np.allclose(np.diff(times), dts[1:], rtol=0,
                               atol=32*np.finfo(float).eps*float(times[-1]))):
        raise ValueError('accepted BDF2 history clock differs')
    n = len(states[0]['physical']) if 'physical' in states[0] else 0
    for state in states:
        if set(state) != set(_KEYS) or not n:
            raise ValueError('invalid BDF2 field schema')
        for k, width in zip(_KEYS, _WIDTHS):
            a = np.asarray(state[k])
            if a.shape != (n, width) or a.dtype.kind != 'f' or not np.isfinite(a).all():
                raise ValueError('invalid accepted BDF2 field '+k)
    for a, b in zip(states, states[1:]):
        for key, previous in (('physical','previous_physical'),('solid_displacement','previous_displacement')):
            if not np.array_equal(a[key], b[previous]):
                raise ValueError('accepted BDF2 history link differs: '+key)
    _, order = bdf_rate(states[2]['physical'], states[1]['physical'], dts[2],
                        older=states[0]['physical'], previous_dt=dts[1])
    if order != 2:
        raise ValueError('endpoint is not BDF2')
    return states[0]


def endpoint_rate(target, older, dt, previous_dt):
    """Compute actual endpoint BDF2 rate from three target layers."""
    if not np.isfinite(previous_dt) or previous_dt <= 0:
        raise ValueError('positive previous dt required for BDF2')
    rate, order = bdf_rate(target['physical'], target['previous_physical'], dt,
                           older=older['physical'], previous_dt=previous_dt)
    if order != 2:
        raise ValueError('endpoint is not BDF2')
    return rate


def project_older(old, new, oldest, evidence, *, tolerance=2e-9,
                  state_tolerance=1e-10, rebuild_if_changed=False):
    """Project only the missing oldest layer with reference cross mass.

    Validate retained maps and recompute each retained block. An authentic
    older operator that differs under a newer geometry implementation
    is rejected by default. Explicit permission allows a fresh bounded
    search for the affected material only; all original gates still apply.
    The caller must authenticate evidence and audit the accepted chain.
    """
    from . import fsi_reference_projection as ref, p1_projection as p1, quality

    if type(rebuild_if_changed) is not bool:
        raise ValueError('invalid rebuild flag')
    controls = ref.settings({'coverage_tolerance': tolerance})
    tol = ref.number(state_tolerance,'state_tolerance')
    if tol > 1e-8:
        raise ValueError('state tolerance exceeds reference transfer bound')
    source = ref._validated_fields(old, {k:oldest[k] for k in _KEYS[:2]},
                                   'backward_euler', tol)
    left, right = ref._domains(old), ref._domains(new)
    result = {k:np.zeros((len(new[0]), width)) for k,width in zip(_KEYS[:2], _WIDTHS[:2])}
    reports, used = {}, {}
    names = ('source_cell','target_cell','blocks','source_coverage','target_coverage')
    for name,a in left.items():
        b = right[name]
        ids, match = ref._fixed(a,b)
        slots = ref._active('backward_euler',name)
        v = np.column_stack([source[k][a.global_ids,slot] for k,slot in slots])
        count = np.asarray(evidence[name+'_candidate_pairs'])
        if count.shape != () or count.dtype.kind not in 'iu' or not 1 <= int(count) <= controls['max_pairs']:
            raise ValueError('invalid saved history candidate count')
        overlap = p1.ProjectionMap(*(evidence[name+'_'+k] for k in names),
                                   tolerance, int(count))
        r, s = np.full(len(a.cells),a.region), np.full(len(b.cells),b.region)
        av = quality.analyze(a.points,a.cells,r).volumes
        bv = quality.analyze(b.points,b.cells,s).volumes
        overlap.validate(av,bv,r,s)
        changed = []
        for i,j,C in zip(overlap.source_cell,overlap.target_cell,overlap.blocks):
            actual = p1.cross_mass(a.points[a.cells[i]], b.points[b.cells[j]])
            if not np.allclose(actual,C,rtol=1e-10,atol=1e-13*float(C.sum())):
                changed.append([int(i),int(j)])
        if changed:
            if not rebuild_if_changed:
                raise ValueError('archived '+name+' cross mass differs from current geometry kernel')
            overlap = p1.build_projection(a.points,a.cells,r,b.points,b.cells,s,
                                         tolerance=tolerance,max_pairs=controls['max_pairs'])
        projected, lam, report = p1.project(a.points,a.cells,r,b.points,b.cells,s,v,
                        fixed_nodes=ids,fixed_values=v[match],overlap=overlap,tolerance=tolerance)
        offset = 0
        for k,slot in slots:
            width = source[k][:,slot].shape[1]
            result[k][b.global_ids,slot] = projected[:,offset:offset+width]
            offset += width
        reports[name] = dict(report, trace_nodes=len(ids),
                             archived_block_mismatches=changed, operator_rebuilt=bool(changed))
        for k in names:
            used[name+'_'+k] = getattr(overlap,k)
        used[name+'_candidate_pairs'] = np.array(overlap.candidate_pairs,dtype=np.int64)
        used[name+'_older_multipliers'] = lam
    ref._validated_fields(new,result,'backward_euler',tol)
    physical = ref._physical_gate(ref._physical(old,source,'backward_euler'),
                                  ref._physical(new,result,'backward_euler'),controls)
    return result, used, dict(domains=reports, physical_integrals=physical)
