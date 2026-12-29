"""Offline strip charts for exact wall-to-wall measurements."""

import numpy as np

from .study_view import _STYLE, _badge, _fmt

_CSS = """
nav>div{background:white;border:1px solid #d3e2e6;padding:13px 19px;border-radius:10px}
nav strong{display:block;font-size:24px;font-weight:620}nav span,section p,small{color:#46616b}
section .hint{margin:8px 0 14px}
summary{display:grid;grid-template-columns:12px 130px 1fr 90px 90px;padding:12px 0;gap:14px}
summary small{font-size:13px;text-align:right}summary>span:last-child{justify-self:end}
.strip{display:flex;gap:1px;height:20px;overflow:hidden;border-radius:4px;background:white}
.strip i{background:#228477;min-width:1px}.strip i:nth-child(even){background:#73bbae}
.strip i.flag{background:#ce5c1d}.strip i.flag:nth-child(even){background:#f3aa59}
p.coords{font-size:13px;overflow-wrap:anywhere}td:last-child{white-space:normal;overflow-wrap:anywhere}
.scroll{max-height:290px;margin-bottom:14px}footer a{text-decoration:underline}
@media(max-width:620px){nav{grid-template-columns:1fr 1fr}nav>div{padding:10px}nav strong{font-size:20px}
summary{grid-template-columns:10px 1fr auto auto;gap:6px;font-size:13px}
.strip{grid-row:2;grid-column:1/-1;height:14px}summary small{font-size:12px}
td:last-child{min-width:80px}summary>span:last-child{font-size:12px;padding:2px 6px}}
"""


def render(report, mesh, mapping):
    """Each bar spans one measured chord independent of its physical length."""
    cfg = report["settings"]
    offsets = mapping["offsets"]
    cells = mapping["cells"]
    data = {k: v[0] for k, v in mesh.cell_data.items()}
    chords = report["chords"]
    # Keep large surveys accessible without rendering the entire volume mesh.
    selected = sorted(range(len(chords)), key=lambda i: (chords[i]["passed"], i))[:200]
    starts = np.cumsum([0] + [c["spans"] for c in chords])
    rows = []
    for idx in sorted(selected):
        c = chords[idx]
        pieces = []
        spans = []
        for j in range(starts[idx], starts[idx + 1]):
            width = data["SpanFraction"][j]
            owners = ", ".join(map(str, cells[offsets[j] : offsets[j + 1]]))
            flag = "flag" if data["Marked"][j] else ""
            pieces.append(
                f'<i class="{flag}" style="flex:{width:.12g}" title="{width:.2%} · Tet4 {owners}"></i>'
            )
            spans.append(
                f"<tr><td>{j}</td><td>{_fmt(data['Length_m'][j] * 1000)}</td>"
                f"<td>{width:.3%}</td><td>{owners}</td></tr>"
            )
        coords = " → ".join(
            "(" + ", ".join(_fmt(x * 1000) for x in p) + ")"
            for p in cfg["segments_m"][c["segment"]]
        )
        status = _badge(c["passed"], "通过", "超限")
        rows.append(
            f"<details><summary><b>测线 {c['segment']} · 腔 {c['channel']}</b>"
            f'<span class="strip">{"".join(pieces)}</span>'
            f"<small>{c['spans']} 段 · {c['max_span_fraction']:.1%}</small>{status}</summary>"
            f'<p class="coords">端点 mm &nbsp; {coords}</p><p class="coords">壁间距 {_fmt(c["length_m"] * 1000)} mm'
            f" · 有效区间数 {_fmt(c['effective_spans'])}</p>"
            '<div class="scroll"><table><thead><tr><th>区间</th><th>长度 mm</th><th>占比</th>'
            f"<th>原始 Tet4 编号</th></tr></thead><tbody>{''.join(spans)}</tbody></table></div></details>"
        )
    summary = (
        ("达标壁间段", f"{len(chords) - report['failed_chords']} / {len(chords)}"),
        ("最少区间数", report["min_spans"]),
        ("最大单段占比", f"{report['max_span_fraction']:.2%}"),
        ("标记四面体", report["marked_cells"]),
    )
    cards = "".join(
        f"<div><span>{name}</span><strong>{value}</strong></div>" for name, value in summary
    )
    note = (
        f"<p>显示 {len(selected)} 个壁间段，优先列入未达标项。</p>"
        if len(chords) > len(selected)
        else ""
    )
    return f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>跨缝分辨率 · EONMesh</title><style>{_STYLE}{_CSS}</style>
<header><div><small>EONMESH / TET4</small><h1>跨缝分辨率</h1>
<p>{len(cfg["segments_m"])} 条测线 · 每段壁间至少 {cfg["min_spans"]} 个区间 · 单个区间不超过 {cfg["max_span_fraction"]:.2%}</p></div></header>
<main><nav>{cards}</nav><section><h2>沿测线的单元分布</h2>
<p class="hint">每条色带按该段壁间距归一化，橙色表示已标记区间。右侧列出区间数和最长区间占比。展开查看端点和单元编号。</p>{note}
{"".join(rows)}</section>
<footer>测线、区间和单元从 0 编号。共享区间只计一次。有效区间数为各区间长度占比平方和的倒数。
本报告仅覆盖指定测线。<a href="gaps.json">完整数据</a></footer></main></html>""".encode()
