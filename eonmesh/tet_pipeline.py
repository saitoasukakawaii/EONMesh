"""Execute and verify the count-preserving Tet4 optimization stages in order.

One nodal tensor field per build or independent check. Never read the
snapshot just written by the builder to reconstruct in-memory state.
"""

from . import cad_patches, layer_opt_audit, spr_audit
from .domains import label_faces
from .tet_evidence import Evidence


def required(cfg):
    files = set()
    if "spr" in cfg:
        files.update((spr_audit.BEFORE, spr_audit.REPORT))
    if "layer_opt" in cfg:
        if "interface" in cfg["layer_opt"]:
            from . import interface_refine

            files.update((interface_refine.BEFORE, interface_refine.REPORT, interface_refine.ORDER))
        files.update((layer_opt_audit.BEFORE, layer_opt_audit.REPORT, layer_opt_audit.ORDER))
    return files


def write(
    directory,
    cfg,
    scale,
    points,
    cells,
    regions,
    analysis,
    tags,
    boundary,
    layer,
    local,
    *,
    samples=None,
):
    def evidence():
        patches = cad_patches.align(local, analysis) if local is not None else None
        return Evidence(directory, cfg, scale, tags, layer, patches)

    field = metric = order = None
    if "spr" in cfg:
        points, cells, analysis, metric, field = spr_audit.write(
            evidence(), points, cells, regions, analysis
        )
        tags = label_faces(analysis, boundary)
    if "layer_opt" in cfg:
        points, cells, analysis, metric, order = layer_opt_audit.write(
            evidence(), points, cells, regions, analysis, metric, field, samples=samples
        )
        tags = label_faces(analysis, boundary)
    return points, cells, analysis, tags, metric, order


def verify(directory, cfg, scale, volume, a, tags, layer, patches):
    ctx = Evidence(directory, cfg, scale, tags, layer, patches)
    field = metric = None
    prior, analysis = volume, a
    if "layer_opt" in cfg:
        if layer is None:
            raise ValueError("missing layer optimization labels")
        prior, analysis = ctx.load(layer_opt_audit.BEFORE, volume, "layer optimization")
    if "spr" in cfg:
        field, metric = spr_audit.verify(ctx, prior, analysis)
    elif "MetricMeanRatio" in volume.cell_data or "MetricMeanRatio" in prior.cell_data:
        raise ValueError("unexpected SPR quality field")
    if "layer_opt" in cfg:
        return layer_opt_audit.verify(ctx, volume, a, prior, analysis, field, metric)
    return None
