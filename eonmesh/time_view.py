"""Local time study report. Native disclosure controls and accessible SVG plots."""

from html import escape

from .study_view import _LABELS, _STYLE, _badge, _fmt

_COLORS = ("#087d73", "#bc5422", "#345ebe", "#94398c", "#99711d", "#344b52")
_CHECKS = dict(observation="周期观测量", wall_rms="逐面均方根", waveform_rms="波形均方根")
_STYLE_TIME = """
h3{margin:10px 0 3px;font-size:15px}.legend{display:flex;gap:14px;flex-wrap:wrap;
font-size:14px;padding:6px 0}.legend span{border-bottom:3px solid;padding:0 2px}
figure{margin:0}figcaption{font-size:14px;color:#47616c;margin-top:6px}
.bad{font-weight:650;color:#983c12}.good{color:#065f53}
section>p{margin:3px 0 13px}.more{margin:12px 0}th{text-align:right}
details{scroll-margin:8px}.scroll{margin-bottom:12px}footer a{text-decoration:underline}
@media(max-width:560px){.legend{gap:9px}summary{font-size:14px}}
"""


def _table(head, rows):
    heads = "".join(f"<th>{v}</th>" for v in head)
    body = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{heads}</tr></thead><tbody>{body}</tbody></table></div>'


def _plot(curves, title, phase=False):
    values = [value for curve in curves for value in curve]
    lo, hi = min(values), max(values)
    if hi - lo < max(abs(lo) * 0.001, 1e-25):
        # Avoid amplifying a constant series or repeating rounded axis labels.
        pad = max(abs(lo) * 0.001, 1e-25)
        lo -= pad
        hi += pad
    start, width = 99, 382

    def x(t):
        return start + width * t

    def y(v):
        return 174 - 148 * (v - lo) / (hi - lo)

    parts = [
        f'<figure><figcaption>{title}</figcaption><svg viewBox="0 0 505 216" role="img" '
        f'aria-label="{title}"><title>{title}</title>'
    ]
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        z = y(v)
        parts.append(
            f'<path d="M{start} {z:g} h{width}" stroke="#dce6ea"/>'
            f'<text x="90" y="{z + 4:g}" text-anchor="end">{v:.5g}</text>'
        )
    n = 4 if phase else len(curves[0]) - 1
    for i in range(n + 1):
        if i not in (0, n) and n > 7 and (i % ((n + 5) // 6) or n - i < n / 10):
            continue
        label = f"{25 * i}%" if phase else str(i + 2)
        parts.append(f'<text x="{x(i / n):g}" y="201" text-anchor="middle">{label}</text>')
    for i, curve in enumerate(curves):
        color = _COLORS[i % len(_COLORS)]
        points = [(x(j / (len(curve) - 1)), y(v)) for j, v in enumerate(curve)]
        coords = " ".join(f"{a:.3f},{b:.3f}" for a, b in points)
        parts.append(
            f'<polyline points="{coords}" fill="none" stroke="{color}" '
            'stroke-width="2" stroke-linejoin="round"/>'
        )
        if len(points) <= 32:
            for (a, b), v in zip(points, curve):
                parts.append(
                    f'<circle cx="{a:.3f}" cy="{b:.3f}" r="3" fill="{color}">'
                    f"<title>{_fmt(v)}</title></circle>"
                )
    return "".join(parts) + "</svg></figure>"


def _ratio(test):
    if not test:
        return "—"
    label = "good" if test["passed"] else "bad"
    value = (
        _fmt(test["error"] / test["limit"])
        if test["limit"]
        else ("0" if test["passed"] else "超零容差")
    )
    return f'<span class="{label}">{value}</span>'


def _quantity(key, report, first, legend):
    grids = report["grids"]
    title = escape(_LABELS.get(key, key))
    last = report["refinements"][-1]["quantities"][key]
    curves = [[p["measurements"]["qoi"][key] for p in g["periods"]] for g in grids]
    charts = _plot(curves, "各周期观测量 · 横轴为周期序号")
    series = "max_wall_displacement_m" if key == "wall_displacement_m" else key
    values = _table(
        ["每周期步数", "起始完整周期", "末周期", "末两周期"],
        [
            (
                g["steps_per_period"],
                _fmt(c[0]),
                _fmt(c[-1]),
                _badge(g["changes"][-1]["quantities"][key]["passed"]),
            )
            for g, c in zip(grids, curves)
        ],
    )
    if series in grids[0]["last_series"][0]:
        waves = [[r[series] for r in g["last_series"]] for g in grids]
        charts += _plot(waves, "末周期瞬时值 · 横轴为周期相位", True)
    else:
        charts += "<div><h3>首末观测</h3>" + values + "</div>"
        values = ""
    rows = []
    for pair in report["refinements"]:
        item = pair["quantities"][key]
        for kind, label in _CHECKS.items():
            if kind not in item:
                continue
            t = item[kind]
            rows.append(
                [
                    f"{pair['coarse_steps']} → {pair['fine_steps']}",
                    label,
                    _fmt(t["error"]),
                    _fmt(t["limit"]),
                    _ratio(t),
                    _badge(t["passed"]),
                ]
            )
        if "validity" in item:
            v = item["validity"]
            rows.append(
                [
                    f"{pair['coarse_steps']} → {pair['fine_steps']}",
                    "OSI 有效区",
                    f"{v['shared_area_fraction']:.3%}",
                    "掩码相同",
                    "—",
                    _badge(v["passed"]),
                ]
            )
    table = _table(["步数", "检验", "差异", "限值", "差异 / 限值", "结果"], rows)
    return (
        f"<details{' open' if first else ''}><summary><b>{title}</b>{_badge(last['passed'])}</summary>"
        f'<div class="legend">{legend}</div><div class="layout">{charts}</div>{values}<h3>相邻时间网格的末周期</h3>{table}</details>'
    )


def render(report):
    cfg = report["settings"]
    grids = report["grids"]
    last = report["refinements"][-1]
    labels = [
        (
            "timing",
            report["source_reproduced"],
            "原算例复现",
            f"第 {report['source_periods']} 周期，原时间步",
        ),
        (
            "timing",
            report["periods_passed"],
            "末两周期",
            f"各组的第 {cfg['periods'] - 1}、{cfg['periods']} 周期",
        ),
        (
            "temporal",
            report["refinement_passed"],
            "时间步加密",
            f"每周期 {last['coarse_steps']} → {last['fine_steps']} 步",
        ),
    ]
    nav = "".join(
        f'<a href="#{url}">{_badge(ok)}<strong>{a}</strong><p>{b}</p></a>'
        for url, ok, a, b in labels
    )
    rows = []
    for g in grids:
        m = g["periods"][-1]["measurements"]
        rows.append(
            [
                g["steps_per_period"],
                _fmt(1000 * g["time_step_s"]),
                _fmt(m["cycle_min_quality"]),
                _fmt(m["min_swept_jacobian"]),
                _badge(g["source_horizon_to_last"]["passed"]),
                _badge(g["final_pair_passed"]),
            ]
        )
    timing = _table(
        [
            "步数",
            "步长 ms",
            "最小质量",
            "最小扫掠 J",
            f"第 {report['source_periods']} → {cfg['periods']} 周期",
            "末两周期",
        ],
        rows,
    )
    ordered = sorted(last["quantities"], key=lambda k: (last["quantities"][k]["passed"], k))
    ratios = _table(
        ["观测量", "周期值", "逐面", "波形", "末两级"],
        [
            [
                escape(_LABELS.get(k, k)),
                *(_ratio(last["quantities"][k].get(kind)) for kind in _CHECKS),
                _badge(last["quantities"][k]["passed"]),
            ]
            for k in ordered
        ],
    )
    legend = "".join(
        f'<span style="border-color:{_COLORS[i % len(_COLORS)]}">{g["steps_per_period"]} 步</span>'
        for i, g in enumerate(grids)
    )
    quantities = "".join(_quantity(k, report, i == 0, legend) for i, k in enumerate(ordered))
    warnings = ""
    if not all(g["final_pair_after_ramp"] for g in grids):
        warnings = '<p class="note">末两周期仍包含入口启动段，暂不能判断周期稳定。</p>'
    return f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FSI 时间步与周期对照 · EONMesh</title>
<style>{_STYLE}{_STYLE_TIME}</style>
<header><div><small>EONMESH / FSI</small><h1>时间步与周期对照</h1>
<p>{_LABELS[cfg["direction"]]}第 {cfg["level"]} 级 · 同一网格 · 周期 {_fmt(report["period_s"] * 1000)} ms · 共 {cfg["periods"]} 个周期</p>
</div></header><main><nav>{nav}</nav>
<section id="timing"><h2>固定步长，检查周期变化</h2>
<p>第 1 周期缺少零时刻，从第 2 周期起比较。质量和扫掠雅可比取末周期的最小值。</p>{warnings}{timing}</section>
<section id="temporal"><h2>固定网格，减小时间步</h2>
<p>表内数字为差异与限值之比。大于 1 表示超差，横线表示不适用。逐面差异按面积加权，波形差异覆盖整个末周期。</p>
{ratios}<p class="note">TAWSS 的波形检验比较随壁面转动的剪切应力向量。OSI 只在双方都有定义的区域比较，并单独检查有效区是否相同。</p>
{quantities}</section>
<footer>本对照只评价所选网格、时长与时间步，不能证明空间离散误差已足够小。<a href="comparison.json">查看逐周期数据</a></footer>
</main></html>"""
