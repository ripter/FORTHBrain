#!/usr/bin/env python3
"""R003.G.2C — performance charts (SVG + PNG) from evidence/performance-analysis.json.

A  isolated-bf16-decode          incumbent vs a7 kernel time at B=1 (Q/K/V)
B  isolated-bf16-prefill         incumbent vs a7 kernel time at B=8/16/32
C  whole-engine-before-after     27B graph=2/graph=4 prefill and decode tok/s
D  remaining-bottlenecks         modeled decode category shares before/after
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EV = EXP / "evidence"
LLAMA = {55: (96.20, 9.34), 166: (135.47, 8.97), 547: (171.17, 9.07)}  # archived R003.G.1
COL = {"inc": "#8a94a6", "a7": "#1f6fb2", "g2_inc": "#b9c2cf", "g2_a7": "#1f6fb2",
       "g4_inc": "#d9b48a", "g4_a7": "#c0621a", "before": "#b9c2cf", "after": "#1f6fb2"}


def esc(s) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render_png(svg_path: Path, png_path: Path) -> None:
    txt = svg_path.read_text()
    m = re.search(r'width="(\d+)"\s+height="(\d+)"', txt)
    w, h = (int(m.group(1)), int(m.group(2))) if m else (1600, 1000)
    tmp_svg = png_path.parent / f".tmp-{svg_path.name}"
    inner = re.sub(r"^<svg[^>]*>", "", txt, count=1)
    inner = re.sub(r"</svg>\s*$", "", inner)
    side = max(w, h)
    sq = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{side}" height="{side}" '
          f'viewBox="0 0 {side} {side}" font-family="Helvetica">'
          f'<rect width="{side}" height="{side}" fill="#ffffff"/>{inner}</svg>\n')
    tmp_svg.write_text(sq)
    size = side * 2
    p = subprocess.run(["qlmanage", "-t", "-s", str(size), "-o", str(png_path.parent), str(tmp_svg)],
                       capture_output=True, text=True)
    gen = png_path.parent / f"{tmp_svg.name}.png"
    if p.returncode != 0 or not gen.exists():
        tmp_svg.unlink(missing_ok=True)
        raise RuntimeError(f"qlmanage failed: {p.stderr or p.stdout}")
    cp = subprocess.run(["magick", str(gen), "-crop", f"{w*2}x{h*2}+0+0", "+repage", str(png_path)],
                        capture_output=True, text=True)
    if cp.returncode != 0:
        cp = subprocess.run(["sips", "-c", str(h * 2), str(w * 2), str(gen), "--out", str(png_path)],
                            capture_output=True, text=True)
    gen.unlink(missing_ok=True)
    tmp_svg.unlink(missing_ok=True)
    if cp.returncode != 0:
        raise RuntimeError(f"PNG crop failed: {cp.stderr or cp.stdout}")


class Svg:
    def __init__(self, w: int, h: int):
        self.w, self.h, self.b = w, h, []

    def text(self, x, y, s, size=14, anchor="start", weight="normal", fill="#111", rotate=None):
        tr = f' transform="rotate({rotate} {x} {y})"' if rotate else ""
        self.b.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" '
                      f'font-weight="{weight}" fill="{fill}"{tr}>{esc(s)}</text>')

    def rect(self, x, y, w, h, fill, stroke="none"):
        self.b.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(0, w):.1f}" height="{max(0, h):.1f}" '
                      f'fill="{fill}" stroke="{stroke}"/>')

    def line(self, x1, y1, x2, y2, stroke="#444", width=1):
        self.b.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                      f'stroke="{stroke}" stroke-width="{width}"/>')

    def save(self, name: str) -> None:
        p = EV / f"{name}.svg"
        p.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
                     f'viewBox="0 0 {self.w} {self.h}" font-family="Helvetica">\n'
                     f'<rect width="{self.w}" height="{self.h}" fill="#ffffff"/>\n'
                     + "\n".join(self.b) + "\n</svg>\n")
        render_png(p, EV / f"{name}.png")
        print("wrote", p.name, p.with_suffix(".png").name)


def header(s: Svg, title: str, sub: str, note: str):
    s.text(40, 44, title, 24, weight="bold")
    s.text(40, 70, sub, 14, fill="#333")
    s.text(40, 90, note, 12, fill="#555")


def legend(s: Svg, x, y, items):
    for i, (label, col) in enumerate(items):
        s.rect(x + i * 230, y - 11, 16, 12, col)
        s.text(x + i * 230 + 22, y, label, 13)


def bar_groups(s: Svg, x0, y0, pw, ph, groups, series, ymax, unit, fmt="{:.0f}", ticks=5):
    """groups: list of (label, [values per series])."""
    gw = pw / max(1, len(groups))
    bw = gw / (len(series) + 1.2)
    for t in range(ticks + 1):
        v = ymax * t / ticks
        y = y0 + ph - ph * t / ticks
        s.line(x0, y, x0 + pw, y, "#e3e6ea", 1)
        s.text(x0 - 8, y + 4, fmt.format(v), 12, anchor="end", fill="#444")
    s.text(x0 - 60, y0 - 14, unit, 12, fill="#444")
    for gi, (label, vals) in enumerate(groups):
        gx = x0 + gi * gw
        for si, v in enumerate(vals):
            if v is None:
                continue
            bh = ph * min(1.0, v / ymax)
            s.rect(gx + gw * 0.12 + si * bw, y0 + ph - bh, bw * 0.9, bh, COL[series[si][0]])
            s.text(gx + gw * 0.12 + si * bw + bw * 0.45, y0 + ph - bh - 6, fmt.format(v), 11,
                   anchor="middle", fill="#222")
        s.text(gx + gw / 2, y0 + ph + 20, label, 13, anchor="middle")
    s.line(x0, y0 + ph, x0 + pw, y0 + ph, "#333", 1.5)


def chart_a(doc) -> None:
    rows = {r["shape"]: r for r in doc["isolated"]["rows"] if r["B"] == 1}
    s = Svg(1400, 760)
    header(s, "A. Isolated strict BF16 decode projection (B=1): incumbent a6 vs a7",
           "Qwen3.8-27B real GGUF weights (blk.3 attn_q/k/v), Apple M3 Max 128 GB, deterministic identical activations; "
           "TIER-FUSED2 strict contract, 0 bit differences",
           "Kernel GPU time of grouped repeated dispatches (paired A/B medians). Isolated kernel measurement, not whole-engine; "
           "not DRAM traffic.")
    legend(s, 80, 125, [("incumbent a6", "inc"), ("a7 (L1/L2/L3 cascade)", "a7")])
    groups = []
    for sh, lbl in (("attn_q", "Q 12288x5120"), ("attn_k", "K 1024x5120"), ("attn_v", "V 1024x5120")):
        r = rows.get(sh)
        if r:
            groups.append((f"{lbl}  ({r['speedup']:.2f}x)", [r["inc_ms"] * 1000, r["a7_ms"] * 1000]))
    ymax = max(max(g[1]) for g in groups) * 1.15
    bar_groups(s, 120, 160, 1180, 470, groups, [("inc", "incumbent a6"), ("a7", "a7")], ymax, "microseconds", "{:.0f}")
    for gi, (lbl, vals) in enumerate(groups):
        sh = ("attn_q", "attn_k", "attn_v")[gi]
        r = rows[sh]
        s.text(120 + gi * (1180 / 3) + 590 / 3, 690, f"L2 rows {r['a7_l2_rows']}  L3 rows {r['a7_l3_rows']}  "
               f"a7 {r['a7_gb_s']:.0f} GB/s logical", 12, anchor="middle", fill="#333")
    s.save("chart-a-isolated-bf16-decode")


def chart_b(doc) -> None:
    rows = {(r["shape"], r["B"]): r for r in doc["isolated"]["rows"]}
    s = Svg(1600, 800)
    header(s, "B. Isolated strict BF16 batched prefill projections: production incumbent vs a7",
           "Qwen3.8-27B real GGUF weights, Apple M3 Max 128 GB, identical activations, 0 bit differences; "
           "incumbent = a6 (B<16) / a6b4 (B>=16) per production dispatch",
           "Kernel GPU time of grouped repeated dispatches (paired A/B medians). Isolated kernel measurement, not whole-engine.")
    legend(s, 80, 125, [("production incumbent (a6 / a6b4)", "inc"), ("a7 (L1/L2/L3 cascade)", "a7")])
    groups = []
    notes = []
    for sh, nm in (("attn_q", "Q"), ("attn_k", "K"), ("attn_v", "V")):
        for B in (8, 16, 32):
            r = rows.get((sh, B))
            if r:
                groups.append((f"{nm} B={B} ({r['speedup']:.2f}x)", [r["inc_ms"] * 1000, r["a7_ms"] * 1000]))
                notes.append(f"L2 {r['a7_l2_rows']}/L3 {r['a7_l3_rows']}")
    ymax = max(max(g[1]) for g in groups) * 1.15
    bar_groups(s, 120, 160, 1420, 450, groups, [("inc", "incumbent"), ("a7", "a7")], ymax, "microseconds", "{:.0f}")
    for i, n in enumerate(notes):
        s.text(120 + i * (1420 / len(groups)) + 710 / len(groups), 690, n, 11, anchor="middle", fill="#333")
    s.text(40, 740, "R003.G.2B point of reference: Q8_0 B=32 large shapes 1.04-1.07x; "
           "a7 gains are larger because the strict BF16 incumbents pay for per-row integer fallbacks.",
           12, fill="#555")
    s.save("chart-b-isolated-bf16-prefill")


def chart_c(doc) -> None:
    we = doc.get("whole_engine") or {}
    s = Svg(1700, 880)
    header(s, "C. Qwen3.8-27B whole engine before/after the strict BF16 a7 selector",
           "graph=2 and graph=4, BF16 selector inc vs a7, Q8 q8opt + optimized vsum fixed; 48 new tokens; "
           "Apple M3 Max 128 GB, shared host (owner llama-server active)",
           "Engine-internal timers, medians of rotated repetitions (raw samples in evidence/whole-engine-bench.json). "
           "llama.cpp values are archived R003.G.1 context, different timing class.")
    if not we:
        s.text(40, 200, "whole-engine data not available", 18)
        s.save("chart-c-whole-engine-before-after")
        return
    wls = [(55, "w3_short"), (166, "card185"), (547, "long512")]
    wls = [(n, w) for n, w in wls if w in we]
    series = [("g2_inc", "graph=2 inc"), ("g2_a7", "graph=2 a7"), ("g4_inc", "graph=4 inc"), ("g4_a7", "graph=4 a7")]
    for pi, (metric, title, idx, scalemax) in enumerate((("prefill_tps_median", "Prefill tokens/s", 0, None),
                                                         ("decode_tps_median", "Committed decode tokens/s", 1, None))):
        groups = []
        for n, w in wls:
            vals = [we[w].get(c, {}).get(metric) for c, _ in series]
            groups.append((f"{n} prompt tokens", vals))
        allv = [v for g in groups for v in g[1] if v]
        ymax = (scalemax or max(allv) * 1.2)
        x0 = 90 + pi * 830
        s.text(x0, 150, title, 17, weight="bold")
        bar_groups(s, x0, 180, 720, 480, groups, series, ymax, "tok/s", "{:.1f}")
        for gi, (n, w) in enumerate(wls):
            ll = LLAMA.get(n)
            if ll:
                s.text(x0 + gi * (720 / len(wls)) + 360 / len(wls), 740,
                       f"llama.cpp hist. {ll[idx]:.2f}", 11, anchor="middle", fill="#7a3")
    legend(s, 90, 810, [(c[1], COL[c[0]]) for c in series])
    s.text(1020, 810, "hist. llama.cpp R003.G.1 (context only)", 12, fill="#7a3")
    s.save("chart-c-whole-engine-before-after")


def chart_d(doc) -> None:
    pm = (doc.get("profile_model") or {}).get("decode")
    s = Svg(1500, 900)
    header(s, "D. Modeled 27B graph=4 decode operation categories before/after (card185 profile)",
           "Archived R003.G.2B category model with the BF16 Q/K/V category replaced by the measured isolated "
           "a7 dispatch ratio under the default selector; Apple M3 Max 128 GB",
           "Modeled attribution (KPROF counts x isolated kernel times), not hardware counters; share of modeled GPU-active decode time.")
    if not pm:
        s.text(40, 200, "profile model not available", 18)
        s.save("chart-d-remaining-bottlenecks")
        return
    rows = sorted(pm["rows"], key=lambda r: -r["gpu_ms_estimate"])[:12]
    ymax = max(r["gpu_ms_estimate"] for r in rows) * 1.1
    x0, y0, pw = 520, 130, 880
    rh = 54
    for i, r in enumerate(rows):
        y = y0 + i * rh
        s.text(x0 - 12, y + 20, r["label"], 12, anchor="end")
        s.rect(x0, y, pw * r["gpu_ms_estimate"] / ymax, 14, COL["before"])
        s.rect(x0, y + 18, pw * r["ms_after_policy"] / ymax, 14, COL["after"])
        s.text(x0 + pw * r["gpu_ms_estimate"] / ymax + 6, y + 12,
               f"{r['gpu_ms_estimate']:.0f} ms ({r['share_before_pct']:.1f}%)", 11, fill="#444")
        s.text(x0 + pw * r["ms_after_policy"] / ymax + 6, y + 30,
               f"{r['ms_after_policy']:.0f} ms ({r['share_after_policy_pct']:.1f}%)", 11, fill="#0b4b80")
    legend(s, 520, 815, [("before (R003.G.2B model)", "before"), ("after (a7 default policy)", "after")])
    top = pm["top_after_policy"][:3]
    s.text(40, 850, "Three largest after: " + "; ".join(f"{t['label']} {t['share_after_policy_pct']:.1f}%" for t in top), 13, weight="bold")
    s.save("chart-d-remaining-bottlenecks")


def main() -> int:
    doc = json.loads((EV / "performance-analysis.json").read_text())
    chart_a(doc)
    chart_b(doc)
    chart_c(doc)
    chart_d(doc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
