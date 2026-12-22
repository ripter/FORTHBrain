#!/usr/bin/env python3
"""R003.F.4D — Generate SVG + PNG whole-model performance chart.

Reads evidence/performance-summary.json (recalculated from raw logs) and
renders 4 panels (27B/0.8B x prefill/decode, log10 tok/s) with exact value
labels for CPU R002, Metal graph=2 (default), Metal graph=3 (rec-deltanet),
and the explicitly historical R003.F.3B llama.cpp Metal context.
"""
from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
EV = EXP / "evidence"

SERIES = [
    ("cpu_r002", "CPU R002", "#64748b", ""),
    ("metal_g3", "Metal graph=3 (rec-deltanet)", "#2563eb", ""),
    ("metal_g4", "Metal graph=4 (attn-full strict exact)", "#dc2626", ""),
    ("llamacpp_hist", "Historical llama.cpp Metal (R003.F.3B, not re-run)", "#c026d3", "4,3"),
]


def esc(s: str) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render_png(svg_path: Path, png_path: Path) -> None:
    txt = svg_path.read_text()
    m = re.search(r'width="(\d+)"\s+height="(\d+)"', txt)
    w, h = (int(m.group(1)), int(m.group(2))) if m else (1800, 1100)
    tmp_svg = png_path.parent / f".tmp-{svg_path.name}"
    inner = re.sub(r'^<svg[^>]*>', '', txt, count=1)
    inner = re.sub(r'</svg>\s*$', '', inner)
    side = max(w, h)
    sq = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{side}" height="{side}" '
        f'viewBox="0 0 {side} {side}" font-family="Helvetica">'
        f'<rect width="{side}" height="{side}" fill="#ffffff"/>{inner}</svg>\n'
    )
    tmp_svg.write_text(sq)
    scale = 2
    size = side * scale
    p = subprocess.run(
        ["qlmanage", "-t", "-s", str(size), "-o", str(png_path.parent), str(tmp_svg)],
        capture_output=True, text=True,
    )
    gen = png_path.parent / f"{tmp_svg.name}.png"
    if p.returncode != 0 or not gen.exists():
        tmp_svg.unlink(missing_ok=True)
        raise RuntimeError(f"qlmanage failed for {svg_path}: {p.stderr or p.stdout}")
    crop_w = w * scale
    crop_h = h * scale
    cp = None
    for tool in ("magick", "convert"):
        cp = subprocess.run([tool, str(gen), "-crop", f"{crop_w}x{crop_h}+0+0", "+repage", str(png_path)],
                            capture_output=True, text=True)
        if cp.returncode == 0:
            break
    if cp is None or cp.returncode != 0:
        # sips fallback: crop centered? use full square resized if crop tool missing
        cp = subprocess.run(["sips", "-c", str(crop_h), str(crop_w), str(gen), "--out", str(png_path)],
                            capture_output=True, text=True)
    gen.unlink(missing_ok=True)
    tmp_svg.unlink(missing_ok=True)
    if cp.returncode != 0:
        raise RuntimeError(f"PNG crop failed for {svg_path}: {cp.stderr or cp.stdout}")


def panel(x0: int, y0: int, w: int, h: int, title: str, subtitle: str,
          workloads: list[tuple[str, dict]], hist_series: dict, metric: str,
          max_label: str) -> list[str]:
    """Render one log-scale grouped bar panel."""
    els = []
    els.append(f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="10" fill="#ffffff" stroke="#cbd5e1"/>')
    els.append(f'<text x="{x0 + w/2:.1f}" y="{y0 + 24}" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">{esc(title)}</text>')
    els.append(f'<text x="{x0 + w/2:.1f}" y="{y0 + 42}" text-anchor="middle" font-size="10" fill="#475569">{esc(subtitle)}</text>')
    plot_x = x0 + 58
    plot_y = y0 + 62
    plot_w = w - 78
    plot_h = h - 122
    # log scale axis
    vmin, vmax = 1.0, 10000.0
    def ypos(v: float) -> float:
        v = max(v, vmin)
        frac = (math.log10(v) - math.log10(vmin)) / (math.log10(vmax) - math.log10(vmin))
        return plot_y + plot_h * (1.0 - frac)
    for tick in (1, 10, 100, 1000, 10000):
        yy = ypos(tick)
        els.append(f'<line x1="{plot_x}" y1="{yy:.1f}" x2="{plot_x + plot_w}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        els.append(f'<text x="{plot_x - 8}" y="{yy + 3:.1f}" text-anchor="end" font-size="8.5" fill="#64748b">{tick}</text>')
    els.append(f'<line x1="{plot_x}" y1="{plot_y}" x2="{plot_x}" y2="{plot_y + plot_h}" stroke="#94a3b8" stroke-width="1"/>')
    els.append(f'<line x1="{plot_x}" y1="{plot_y + plot_h}" x2="{plot_x + plot_w}" y2="{plot_y + plot_h}" stroke="#94a3b8" stroke-width="1"/>')
    els.append(f'<text x="{x0 + 18}" y="{plot_y + plot_h/2:.1f}" font-size="9.5" fill="#475569" transform="rotate(-90 {x0 + 18} {plot_y + plot_h/2:.1f})" text-anchor="middle">log10 throughput (tok/s)</text>')
    n = len(workloads)
    group_w = plot_w / max(1, n)
    bar_w = min(46.0, group_w * 0.19)
    for gi, (wl, table) in enumerate(workloads):
        gx = plot_x + gi * group_w + (group_w - 4 * bar_w) / 2
        hist_val = None
        if hist_series:
            hist_val = hist_series.get(wl, {}).get(f"internal_{metric}_tps_median")
        vals = []
        for si, (key, label, color, dash) in enumerate(SERIES):
            if key == "llamacpp_hist":
                val = hist_val
            else:
                st = table.get(key)
                fb_metric = metric + "_tps"
                if not st or not st.get(fb_metric):
                    val = None
                else:
                    val = st[fb_metric]["median"]
            vals.append((si, key, label, color, dash, val))
        for si, key, label, color, dash, val in vals:
            bx = gx + si * bar_w + 2
            bw = bar_w - 4
            if val is None:
                els.append(f'<text x="{bx + bw/2:.1f}" y="{plot_y + plot_h - 4}" text-anchor="middle" font-size="7.5" fill="#94a3b8">n/a</text>')
                continue
            yy = ypos(val)
            bh = plot_y + plot_h - yy
            da = f' stroke-dasharray="{dash}"' if dash else ""
            op = ' fill-opacity="0.55"' if key == "llamacpp_hist" else ""
            els.append(f'<rect x="{bx:.1f}" y="{yy:.1f}" width="{bw:.1f}" height="{max(bh,1.0):.1f}" fill="{color}"{op} stroke="#ffffff" stroke-width="0.5"{da}/>')
            els.append(f'<rect x="{bx:.1f}" y="{yy:.1f}" width="{bw:.1f}" height="{max(bh,1.0):.1f}" fill="none" stroke="{color}" stroke-width="0.8"{da}/>')
            label_txt = f"{val:.2f}"
            els.append(f'<text x="{bx + bw/2:.1f}" y="{yy - 3:.1f}" text-anchor="middle" font-size="7.6" font-weight="600" fill="#0f172a">{esc(label_txt)}</text>')
        pn = None
        for k in ("metal_g2", "metal_g3", "metal_g4", "cpu_r002"):
            if table.get(k) and table[k].get("prompt_n"):
                pn = table[k]["prompt_n"]
                break
        wl_label = f"{max_label} {wl} ({pn}t)" if pn else f"{max_label} {wl}"
        els.append(f'<text x="{plot_x + gi * group_w + group_w/2:.1f}" y="{plot_y + plot_h + 16}" text-anchor="middle" font-size="9.5" font-weight="600" fill="#334155">{esc(wl_label)}</text>')
    return els



def write_sync_chart() -> None:
    W, H = 1500, 760
    b = []
    b.append(f'<rect width="{W}" height="{H}" fill="#f8fafc"/>')
    b.append(f'<text x="{W/2}" y="34" text-anchor="middle" font-size="20" font-weight="700" fill="#0f172a">R003.F.4D — Blocking Metal Synchronization History (waits per forward and on 166-token / 48-new workload)</text>')
    b.append(f'<text x="{W/2}" y="56" text-anchor="middle" font-size="11" fill="#475569">Graph=2 and graph=3 values from archived R003.F.4C.3 evidence; graph=4 values recalculated from raw R003.F.4D logs. 166t workload: ceil(166/32)+47 = 53 forwards.</text>')
    panels = [
        (40, 110, 690, 500, "Qwen3.8-27B — waits per forward", {"graph2": 65, "graph3": 17, "graph4": 1}),
        (770, 110, 690, 500, "Qwen3.5-0.8B — waits per forward", {"graph2": 27, "graph3": 61, "graph4": 58}),
    ]
    colors = [("#64748b", "graph2 (R4C3 default)"), ("#2563eb", "graph3 (R4C3 rec-deltanet)"), ("#dc2626", "graph4 (R4D attn-full)")]
    for x0, y0, w, h, title, vals in panels:
        b.append(f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="10" fill="#ffffff" stroke="#cbd5e1"/>')
        b.append(f'<text x="{x0+w/2:.1f}" y="{y0+28}" text-anchor="middle" font-size="15" font-weight="700" fill="#0f172a">{esc(title)}</text>')
        px, py = x0 + 75, y0 + 65
        pw, ph = w - 110, h - 150
        maxv = 70.0
        for tick in (0, 10, 20, 30, 40, 50, 60, 70):
            yy = py + ph * (1 - tick / maxv)
            b.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px+pw}" y2="{yy:.1f}" stroke="#e2e8f0"/>')
            b.append(f'<text x="{px-8}" y="{yy+3:.1f}" text-anchor="end" font-size="9" fill="#64748b">{tick}</text>')
        b.append(f'<line x1="{px}" y1="{py}" x2="{px}" y2="{py+ph}" stroke="#94a3b8"/>')
        b.append(f'<line x1="{px}" y1="{py+ph}" x2="{px+pw}" y2="{py+ph}" stroke="#94a3b8"/>')
        keys = ["graph2", "graph3", "graph4"]
        bw = pw / 3 * 0.55
        for i, k in enumerate(keys):
            cx = px + pw / 3 * (i + 0.5)
            val = vals[k]
            yy = py + ph * (1 - val / maxv)
            color, label = colors[i]
            b.append(f'<rect x="{cx-bw/2:.1f}" y="{yy:.1f}" width="{bw:.1f}" height="{max(py+ph-yy,1):.1f}" fill="{color}" rx="3"/>')
            b.append(f'<text x="{cx:.1f}" y="{yy-8:.1f}" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">{val}</text>')
            b.append(f'<text x="{cx:.1f}" y="{py+ph+20}" text-anchor="middle" font-size="10" font-weight="600" fill="#334155">{esc(label)}</text>')
            b.append(f'<text x="{cx:.1f}" y="{py+ph+38}" text-anchor="middle" font-size="9" fill="#475569">166t/48new total: {val*53} waits</text>')
        b.append(f'<text x="{x0+22}" y="{py+ph/2:.1f}" font-size="10" fill="#475569" transform="rotate(-90 {x0+22} {py+ph/2:.1f})" text-anchor="middle">blocking waits per forward</text>')
    b.append(f'<text x="40" y="660" font-size="10.5" fill="#475569">27B: graph=4 collapses the 16 full-attention CPU islands and final host boundary into 1 wait per forward (17 -> 1; 65 -> 17 in R4C3; 53 waits on 166t/48new). 0.8B: F16 full-attention blocks remain CPU fallbacks, so graph=4 reduces 61 -> 58 waits/forward (3 fewer).</text>')
    b.append(f'<text x="40" y="684" font-size="10.5" fill="#475569">Wait cadence formula: forward_calls = ceil(prompt_n/eff_b) + decode_steps; 27B g4 = 1/forward, 27B g3 = 17/forward, 0.8B g4 = 58/forward, 0.8B g3 = 61/forward. Raw evidence: evidence/bench-*.log and archived R4C3 REPORT.md.</text>')
    svg = "\n".join([f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Helvetica">', *b, '</svg>\n'])
    svg_path = EV / "sync-history-chart.svg"
    png_path = EV / "sync-history-chart.png"
    svg_path.write_text(svg)
    render_png(svg_path, png_path)
    print(f"Wrote {svg_path} and {png_path}")


def main() -> int:
    summ = json.loads((EV / "performance-summary.json").read_text())
    hist = summ.get("historical_context", {})
    W, H = 1800, 1160
    b = []
    b.append(f'<rect width="{W}" height="{H}" fill="#f8fafc"/>')
    b.append(f'<text x="{W/2}" y="34" text-anchor="middle" font-size="20" font-weight="700" fill="#0f172a">R003.F.4D — Whole-Model Throughput: CPU R002 vs Metal graph=2 vs graph=3 (and historical llama.cpp context)</text>')
    b.append(f'<text x="{W/2}" y="56" text-anchor="middle" font-size="11" fill="#475569">Apple M3 Max (128 GB unified) · Median of 3 rotated sequential reps · greedy · ctx=4096 · B=32 · 48 new tokens (47 committed decode steps) · log10 scale</text>')
    # legend
    lx = 60
    for key, label, color, dash in SERIES:
        b.append(f'<rect x="{lx}" y="72" width="18" height="12" fill="{color}" fill-opacity="{0.55 if key == "llamacpp_hist" else 1}" stroke="{color}" stroke-width="1"/>')
        if dash:
            b.append(f'<line x1="{lx}" y1="72" x2="{lx+18}" y2="84" stroke="{color}" stroke-width="1" stroke-dasharray="{dash}"/>')
        b.append(f'<text x="{lx + 24}" y="82" font-size="10.5" fill="#0f172a">{esc(label)}</text>')
        lx += 32 + max(120, int(len(label) * 5.7))
    px = 40
    pw = 850
    ph = 445
    # 27B panels
    m27 = summ["models"].get("27b", {}).get("table", {})
    wl27 = [(w, m27.get(w, {})) for w in ("w3_short", "card185", "long512", "long1200")]
    b += panel(px, 110, pw, ph, "Qwen3.8-27B — Prefill (tok/s)", "prompt tokens: 55 / 166 / 547 / 1352; nw=10",
               wl27, hist.get("27b", {}), "prefill", "27B prefill:")
    b += panel(px + pw + 20, 110, pw, ph, "Qwen3.8-27B — Decode (tok/s)", "47 committed decode steps; nw=10",
               wl27, hist.get("27b", {}), "decode", "27B decode:")
    m08 = summ["models"].get("08b", {}).get("table", {})
    wl08 = [(w, m08.get(w, {})) for w in ("w3_short", "card185", "long512")]
    b += panel(px, 575, pw, ph, "Qwen3.5-0.8B — Prefill (tok/s)", "prompt tokens: 55 / 166 / 547; nw=8",
               wl08, hist.get("08b", {}), "prefill", "0.8B prefill:")
    b += panel(px + pw + 20, 575, pw, ph, "Qwen3.5-0.8B — Decode (tok/s)", "47 committed decode steps; nw=8",
               wl08, hist.get("08b", {}), "decode", "0.8B decode:")
    b.append(f'<text x="40" y="1052" font-size="9.5" fill="#475569">Solid bars: FORTHBrain engine-internal medians recalculated by tools/recalc_summary.py from raw evidence/bench-*.log (3 rotated reps; no-op warmup excluded). Labels rounded to 2 decimals; exact values in evidence/performance-summary.json.</text>')
    b.append(f'<text x="40" y="1070" font-size="9.5" fill="#475569">Hatched/purple bars: HISTORICAL R003.F.3B llama.cpp Metal context, NOT re-run here; full GPU attention/DeltaNet/KV, relaxed arithmetic, different client/SSE timing class. Do not merge into same-configuration claims.</text>')
    b.append(f'<text x="40" y="1088" font-size="9.5" fill="#475569">Graph=4 strict exact attention/KV is qualified bit-exact against graph=3/CPU in ATTENTION-NUMERICAL-CONTRACT.md; historical llama.cpp is a different engine/timing class and is not merged into current claims.</text>')
    svg = "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Helvetica">',
        *b,
        '</svg>\n',
    ])
    svg_path = EV / "performance-chart.svg"
    png_path = EV / "performance-chart.png"
    svg_path.write_text(svg)
    render_png(svg_path, png_path)
    print(f"Wrote {svg_path} and {png_path}")
    write_sync_chart()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
