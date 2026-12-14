"""Replay accepted CORE-03D operations without repeating candidate search."""
import numpy as np

from .config import number
from .edge_coarsening import _regional_ok
from .edge_contraction import EdgeContraction, _boundary, contract_edge
from .quality import analyze


def _ids(value, n, name):
    if (not isinstance(value, list) or any(type(i) is not int or not 0 <= i < n for i in value)
            or len(set(value)) != len(value)):
        raise ValueError('invalid '+name)
    return value


def verify_coarsening(points, cells, regions, candidate, *, tags=None):
    """Check an array result against its recorded original-ID operations.

    The accepted directed operations are replayed using the existing single
    edge safety gate. Candidate enumeration, ranking and rejected trials
    are not repeated or certified. No field-transfer map is inferred.
    """
    if not isinstance(candidate, EdgeContraction):
        raise ValueError('expected edge coarsening result')
    x, t, r = map(np.asarray, (points, cells, regions))
    if len(t) > 50000:
        raise ValueError('reference replay mesh size exceeded')
    initial = analyze(x, t, r)
    p = x.astype(float, copy=True)
    t, r = t.astype(np.intp, copy=True), r.copy()
    tags = None if tags is None else np.asarray(tags)
    if tags is not None:
        if (tags.shape != (len(initial.faces),) or tags.dtype.kind not in 'iu'
                or np.any(tags <= 0)):
            raise ValueError('invalid source boundary tags')
        tags = tags.copy()
    point_ids, cell_ids = np.arange(len(p)), np.arange(len(t))
    original_boundary = _boundary(initial, r, point_ids, tags)
    rec = candidate.report
    if (not isinstance(rec, dict) or rec.get('format') != 1
            or rec.get('operation') != 'serial-interior-edge-coarsening'
            or rec.get('node_id_base') != 0 or rec.get('cell_id_base') != 0):
        raise ValueError('invalid coarsening receipt')
    cfg = rec.get('settings')
    required = {'max_edge_length', 'target_quality', 'min_quality', 'max_operations',
                'max_attempts', 'max_star_cells', 'protected_nodes'}
    if not isinstance(cfg, dict) or set(cfg) != required:
        raise ValueError('invalid replay settings')
    limit = number(cfg['max_edge_length'], 'maximum contraction edge length')
    target = number(cfg['target_quality'], 'contraction target quality')
    floor = number(cfg['min_quality'], 'contraction minimum quality')
    for key, lo, hi in (('max_operations', 1, 200), ('max_attempts', 1, 200),
                        ('max_star_cells', 4, 100000)):
        if type(cfg[key]) is not int or not lo <= cfg[key] <= hi:
            raise ValueError('invalid replay budget')
    if not 0 < floor <= target <= 1:
        raise ValueError('invalid replay quality controls')
    lock = _ids(cfg['protected_nodes'], len(p), 'original protected nodes')
    ops, attempts = rec.get('operations'), rec.get('attempts')
    rejects = rec.get('rejected')
    if (not isinstance(ops, list) or type(attempts) is not int
            or type(rec.get('accepted_operations')) is not int
            or rec['accepted_operations'] != len(ops)
            or not len(ops) <= attempts <= cfg['max_attempts']
            or len(ops) > cfg['max_operations'] or not isinstance(rejects, dict)
            or any(type(k) is not str or type(v) is not int or v <= 0 for k, v in rejects.items())
            or attempts != len(ops)+sum(rejects.values())):
        raise ValueError('inconsistent replay operation or attempt counts')
    a = initial
    for op in ops:
        expected_keys = {'keep_original_node', 'remove_original_node', 'edge_length',
                         'deleted_original_cells', 'changed_original_cells', 'cavity_min_gain'}
        if not isinstance(op, dict) or set(op) != expected_keys:
            raise ValueError('invalid recorded operation')
        originals = _ids([op['keep_original_node'], op['remove_original_node']],
                         len(x), 'directed original edge')
        u, v = np.searchsorted(point_ids, originals)
        if (max(u, v) >= len(point_ids)
                or not np.array_equal(point_ids[[u, v]], originals)):
            raise ValueError('operation references removed original node')
        edge_cells = np.any(t == u, axis=1)&np.any(t == v, axis=1)
        d = p[u]-p[v]
        length = float(np.hypot(np.hypot(d[0], d[1]), d[2]))
        recorded_length = number(op['edge_length'], 'recorded edge length')
        if (length > limit or not np.isclose(length, recorded_length, rtol=1e-12, atol=0.)
                or not np.any(edge_cells & (a.mean_ratio < target))):
            raise ValueError('recorded edge violates length or quality marking')
        out = contract_edge(p, t, r, (u, v), tags=tags,
                            protected_nodes=np.flatnonzero(np.isin(point_ids, lock)),
                            min_quality=floor, max_star_cells=cfg['max_star_cells'])
        for name in ('deleted', 'changed'):
            key = name+'_original_cells'
            recorded = _ids(op[key], len(cells), key)
            if recorded != cell_ids[out.report[name+'_cells']].tolist():
                raise ValueError('recorded original cell identities differ')
        gain = number(op['cavity_min_gain'], 'recorded quality gain')
        if not np.isclose(gain, out.report['cavity_min_gain'], rtol=1e-12, atol=0.):
            raise ValueError('recorded cavity quality gain differs')
        point_ids, cell_ids = point_ids[out.point_ids], cell_ids[out.cell_ids]
        p, t, r, tags = out.points, out.cells, out.regions, out.tags
        a = analyze(p, t, r)
        if (_boundary(a, r, point_ids, tags) != original_boundary
                or not _regional_ok(initial.report, a.report)):
            raise ValueError('cumulative coarsening geometry audit failed')
    expected = (p, t, r, point_ids, cell_ids)
    actual = (candidate.points, candidate.cells, candidate.regions,
              candidate.point_ids, candidate.cell_ids)
    if (any(not np.array_equal(i, j) for i, j in zip(expected, actual))
            or (tags is None) != (candidate.tags is None)
            or tags is not None and not np.array_equal(tags, candidate.tags)
            or not np.array_equal(p, x[point_ids])
            or rec.get('before') != initial.report or rec.get('after') != a.report):
        raise ValueError('coarsening output differs from recorded replay')
    return dict(accepted_operations=len(ops), source_points=len(x), output_points=len(p),
                output_tetrahedra=len(t), original_ids_verified=True,
                boundary_preserved=True, geometry_replayed=True,
                candidate_search_verified=False, field_transfer_verified=False)
