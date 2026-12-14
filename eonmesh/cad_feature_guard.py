"""Opt-in discrete feature protection for CAD-constrained Tet4 relocation."""
import numpy as np

from .config import keys, number
from .surface_features import classify


def settings(cfg):
    keys(cfg, (), ("sharp_angle_deg", "corner_angle_deg"))
    out = {name: number(cfg.get(name, 30.), "feature_guard."+name)
           for name in ("sharp_angle_deg", "corner_angle_deg")}
    if any(x >= 180 for x in out.values()):
        raise ValueError("feature_guard angles must be in (0,180) degrees")
    return out


def source_features(points, analysis, tags, cfg):
    """Derive source locks from the complete exterior, not selected patches.

    Tags are aligned with the original Analysis.faces, including material
    interface faces. Only exterior triangles enter the feature classifier.
    Existing CAD and material-interface locks remain independently enforced.
    """
    labels = np.asarray(tags)
    if (labels.shape != (len(analysis.faces),) or labels.dtype.kind not in "iu"
            or np.any(labels <= 0)):
        raise ValueError("feature_guard requires physical boundary tags aligned to Analysis.faces")
    exterior = analysis.neighbors < 0
    return classify(points, analysis.faces[exterior], labels[exterior], **settings(cfg))


def audit(old, new, analysis, tags, cfg, candidates):
    """Reconstruct source features and check output locks and new creases.

    This detects new discrete sharp edges outside the original feature
    graph. It is not a CAD curve certificate, a Hausdorff-distance bound,
    or a global collision check.
    """
    source = source_features(old, analysis, tags, cfg)
    fixed = source["protected_nodes"]
    if not np.array_equal(old[fixed], new[fixed]):
        raise ValueError("CAD feature_guard moved a protected feature node")
    result = source_features(new, analysis, tags, cfg)
    original_edges = {tuple(e) for e in source["feature_edges"].tolist()}
    unexpected = {tuple(e) for e in result["sharp_edges"].tolist()}-original_edges
    if unexpected:
        raise ValueError("CAD feature_guard introduced a new sharp edge")
    return dict(settings=settings(cfg),
                source_feature_edges=int(len(source["feature_edges"])),
                source_sharp_edges=int(len(source["sharp_edges"])),
                source_seam_edges=int(len(source["seam_edges"])),
                source_open_edges=int(len(source["open_edges"])),
                source_corner_nodes=int(len(source["corner_nodes"])),
                protected_nodes=int(len(fixed)),
                locked_candidates=len(set(map(int, fixed)) & set(map(int, candidates))),
                new_sharp_edges=0, protected_coordinates_unchanged=True,
                discrete_features_verified=True, cad_trim_certified_offline=False,
                global_intersection_certificate=False)
