"""Self-contained, script-free SVG and tables for directional study results."""

import math
from html import escape

_LABELS = {
    "tangential": "壁面切向",
    "normal": "近壁法向",
    "core": "核心区",
    "pressure_drop_Pa": "压降 (Pa)",
    "outlet_2_m3_s": "出口 2 流量 (m³/s)",
    "TAWSS_Pa": "时间平均壁面剪切应力 (Pa)",
    "OSI": "振荡剪切指数",
    "wall_displacement_m": "最大壁面位移 (m)",
}
_STATES = {
    "reversal": "变化反向",
    "constant": "观测值相同",
    "plateau": "相邻变化接近舍入误差",
    "no_positive_order": "无法拟合正阶次",
    "unresolved_order": "阶次不可靠",
    "unresolved_spacing": "间距过近",
}
_STYLE = """
:root{font-family:-apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;color:#172c39;
background:#f2f5f6;font-size:15px;line-height:1.6;font-variant-numeric:tabular-nums}
*{box-sizing:border-box}body{margin:0}main,header>div{max-width:1160px;margin:auto;padding:24px}
header{background:#122e3b;color:white;border-top:4px solid #4dd1b4}
header p{color:#cae0ea;margin:6px 0}header small{font-size:12px;color:#7de1c8;letter-spacing:2px}
h1,h2,p{margin:0}h1{font-size:clamp(24px,4vw,33px);font-weight:650}
h2{font-size:22px}a{color:inherit;text-decoration:none}
nav{display:grid;grid-template-columns:repeat(auto-fit,minmax(194px,1fr));gap:14px}
nav a,section{background:white;border:1px solid #d7e1e5;border-radius:12px;padding:19px}
nav a:hover,nav a:focus-visible{border-color:#07856d}
nav a strong{font-size:18px;display:block}nav p,section>p,footer{font-size:14px;color:#526977}
section{margin:22px 0;padding:22px}b{font-weight:630}
.pass,.review{display:inline-block;background:#def5ee;color:#066450;padding:2px 10px;
border-radius:20px;font-size:13px;font-weight:570;white-space:nowrap}
.review{color:#8c4412;background:#fff0dc}nav .pass,nav .review{float:right}
summary{cursor:pointer;display:flex;gap:10px;align-items:center;padding:14px 0;font-size:16px}
summary b{flex:1;overflow-wrap:anywhere}summary::before{content:"＋";color:#007b6b}
details[open] summary::before{content:"−"}
details{border-top:1px solid #dce5ea}summary::-webkit-details-marker{display:none}
.layout{display:grid;grid-template-columns:minmax(260px,1fr) minmax(285px,1fr);gap:20px}
table{width:100%;border-collapse:collapse;font-size:13px;text-align:right;white-space:nowrap}
td,th{padding:5px 10px;border-bottom:1px solid #e6ecee}th{color:#516674;font-weight:500}
td:first-child,th:first-child{text-align:left}tr:last-child td{border:0}
tbody tr:hover{background:#f3f8fa}.scroll{overflow:auto}
.levels{margin:14px 0 20px;padding:8px;background:#f4f8f9;border-radius:8px}
svg{display:block;width:100%;height:auto}svg text{font-size:12px;fill:#576b77}
circle:focus,circle:hover{stroke:#002c3c;stroke-width:3}
.note{padding:10px 14px;margin:5px 0 16px;background:#f2f8f7;font-size:14px;border-left:3px solid #279585}
@media(max-width:820px){.layout{grid-template-columns:1fr;gap:4px}main,header>div,section{padding:14px}
summary{flex-wrap:wrap}summary b{flex-basis:70%}}
@media(max-width:560px){table{font-size:12px}th,td{padding:6px 3px}
.levels{padding:5px}.layout{grid-template-columns:minmax(0,1fr)}
svg text{font-size:15px}main{padding:12px}section{padding:12px}}
@media print{body{background:white}section{break-before:page}details{break-inside:avoid}
details::details-content{content-visibility:visible}header{color:#172c39;background:white}nav{display:none}}
"""


def _fmt(value):
    return "—" if value is None else f"{value:.6g}"


def _badge(ok, yes="通过", no="需复查"):
    return f'<span class="pass">{yes}</span>' if ok else f'<span class="review">{no}</span>'


def _plot(h, record, title):
    values = record["values"]
    lo, hi = min(values), max(values)
    span = hi - lo
    if span == 0:
        span = max(abs(hi) * 0.05, record["limit_at_finest"], 1e-15)
    bottom = lo - 0.15 * span
    height = 1.3 * span
    logs = [math.log(x) for x in h]
    length = logs[0] - logs[-1]
    x = [
        94 + 386 * ((logs[0] - u) / length if length else i / (len(h) - 1))
        for i, u in enumerate(logs)
    ]

    def y(v):
        return 194 - 169 * (v - bottom) / height

    ref = values[-1]
    band = record["limit_at_finest"]
    top = y(min(bottom + height, ref + band))
    low = y(max(bottom, ref - band))
    lines = [
        f'<svg role="img" aria-label="{title}" viewBox="0 0 500 250">',
        f'<rect x="94" y="{top:.3f}" width="386" height="{low - top:.3f}" fill="#daf1ea"/>',
    ]
    for i in range(4):
        val = bottom + height * i / 3
        pos = y(val)
        lines.append(
            f'<path d="M94 {pos:.3f}h386" stroke="#d1dee2"/>'
            f'<text x="86" y="{pos + 4:.3f}" text-anchor="end">{val:.4g}</text>'
        )
    points = " ".join(f"{cx:.3f},{y(v):.3f}" for cx, v in zip(x, values))
    lines.append(
        f'<path d="M94 {y(ref):.3f}h386" stroke="#247560" stroke-dasharray="4 4"/>'
        f'<polyline points="{points}" fill="none" stroke="#126489" stroke-width="2.4"/>'
    )
    for i, (cx, v) in enumerate(zip(x, values)):
        fill = "#00816b" if abs(v - ref) <= band else "#b56221"
        lines.append(
            f'<circle cx="{cx:.3f}" cy="{y(v):.3f}" r="4.5" fill="{fill}" tabindex="0">'
            f"<title>{h[i]:.6g} mm · {v:.8g}</title></circle>"
        )
    lines += [
        f'<text x="94" y="217">{h[0]:.5g} mm</text>',
        f'<text text-anchor="end" x="480" y="217">{h[-1]:.5g} mm</text>',
        '<text x="287" y="240" text-anchor="middle">网格间距（对数刻度，由粗到细）</text></svg>',
    ]
    return "".join(lines)


def _quantity(name, row, h, open_first):
    title = escape(_LABELS.get(name, name))
    last = row["windows"][-1]
    order = last.get("order")
    state = _STATES.get(last["status"], "拟合阶次 " + _fmt(order))
    pair = _badge(row["last_pair_within_limit"], "末两级在容差内", "末两级超差")
    rows = []
    for i, (spacing, v) in enumerate(zip(h, row["values"])):
        delta = None if not i else row["adjacent_change"][i - 1]
        order_cell = None if i < 2 else row["windows"][i - 2].get("order")
        rows.append(
            f"<tr><td>{_fmt(spacing)}</td><td>{_fmt(v)}</td><td>{_fmt(delta)}</td>"
            f"<td>{_fmt(order_cell)}</td></tr>"
        )
    detail = (
        f"末两级差值 {_fmt(abs(row['adjacent_change'][-1]))}，允许 {_fmt(row['limit_at_finest'])}。"
    )
    if "extrapolated" in last:
        detail += (
            f"末三级外推值 {_fmt(last['extrapolated'])}，修正量 {_fmt(last['fine_correction'])}。"
        )
        if not row["correction_within_limit"]:
            detail += "外推修正量超过原容差。"
    if "order_change" in row:
        detail += f"相邻两次拟合的阶次变化 {_fmt(row['order_change'])}。"
    if row["reversals"]:
        detail += f"共检测到 {row['reversals']} 次变化反向。"
    return (
        f"<details{' open' if open_first else ''}><summary><b>{title}</b>{state} {pair}</summary>"
        f'<div class="layout">{_plot(h, row, title)}<div class="scroll">'
        "<table><thead><tr><th>间距 mm</th><th>观测值</th><th>比上一级</th><th>末三级阶次</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div></div>"
        f'<p class="note">{detail}</p></details>'
    )


def render(report):
    """Use native disclosure widgets. All user-provided labels are escaped."""
    nav, sections = [], []
    for axis, group in sorted(
        report["families"].items(), key=lambda item: item[1]["observed_passed"]
    ):
        name = _LABELS[axis]
        h = group["spacing_mm"]
        failed = sum(
            not metric["last_pair_within_limit"] for metric in group["quantities"].values()
        )
        description = f"末两级有 {failed} 项超差" if failed else "末两级观测量在容差内"
        below = group["below_quality_floor"]
        if below:
            description += f"，{len(below)} 级质量偏低"
        nav.append(
            f'<a href="#{axis}">{_badge(group["observed_passed"])}<strong>{name}</strong>'
            f"<p>{len(h)} 级 · {_fmt(h[0])} → {_fmt(h[-1])} mm</p><p>{description}</p></a>"
        )
        rows = []
        for i, v in enumerate(h):
            rows.append(
                f"<tr><td>{i + 1}</td><td>{_fmt(v)}</td><td>{group['cells'][i]:,}</td>"
                f"<td>{_fmt(group['solve_seconds'][i])}</td><td>{_fmt(group['quality'][i])}</td></tr>"
            )
        sections.append(
            f'<section id="{axis}"><h2>{name}</h2>'
            f"<p>周期内最低质量为 {_fmt(group['minimum_quality'])}。"
            f"最细一级的最差质量为最粗一级的 {group['finest_quality_ratio']:.1%}。</p>"
            '<div class="scroll levels"><table><thead><tr><th>级别</th><th>间距 mm</th><th>单元数</th>'
            "<th>求解 s</th><th>最低质量</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table></div>"
        )
        metrics = sorted(
            group["quantities"].items(), key=lambda kv: (kv[1]["last_pair_within_limit"], kv[0])
        )
        for i, (key, metric) in enumerate(metrics):
            sections.append(_quantity(key, metric, h, i == 0))
        sections.append("</section>")
    source = (
        "已复核 EONSim 原始场" if report["source_type"] == "solver_fields" else "来自给定的观测表"
    )
    return (
        '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>EONMesh · 分方向加密</title><style>{_STYLE}</style></head><body>"
        "<header><div><small>EONMESH / 网格研究</small><h1>分方向加密与收敛趋势</h1>"
        f"<p>{source} · 质量下限 {_fmt(report['quality_floor'])} · 绿色区间为相对最细一级的允许范围</p>"
        "</div></header><main><nav>"
        + "".join(nav)
        + "</nav>"
        + "".join(sections)
        + "<footer>展开物理量可查看各级变化。阶次按相邻三级的实际间距拟合。"
        "变化反向或无法识别正阶次时，略去外推。通过条件沿用原观测差值与质量阈值。"
        "单方向的外推不能证明各方向均达到网格无关。</footer></main></body></html>\n"
    )
