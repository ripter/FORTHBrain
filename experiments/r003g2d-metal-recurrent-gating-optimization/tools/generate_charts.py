#!/usr/bin/env python3
"""R003.G.2D — performance charts SVG+PNG from evidence/performance-analysis.json."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parent.parent
EV = EXP / "evidence"
COL = {"before": "#9aa6b5", "inc": "#d09a5c", "opt": "#1f6fb2",
       "fast": "#1f6fb2", "fallback": "#c0621a"}


def esc(s):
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
    gen.unlink(missing_ok=True); tmp_svg.unlink(missing_ok=True)
    if cp.returncode != 0:
        raise RuntimeError(f"PNG crop failed: {cp.stderr or cp.stdout}")


class Svg:
    def __init__(self, w, h):
        self.w, self.h, self.b = w, h, []
    def text(self, x, y, s, size=14, anchor="start", weight="normal", fill="#111"):
        self.b.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" '
                      f'font-weight="{weight}" fill="{fill}">{esc(s)}</text>')
    def rect(self, x, y, w, h, fill, stroke="none"):
        self.b.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(0,w):.1f}" height="{max(0,h):.1f}" '
                      f'fill="{fill}" stroke="{stroke}"/>')
    def line(self, x1, y1, x2, y2, stroke="#444", width=1):
        self.b.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                      f'stroke="{stroke}" stroke-width="{width}"/>')
    def save(self, name):
        p = EV / f"{name}.svg"
        p.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
                     f'viewBox="0 0 {self.w} {self.h}" font-family="Helvetica">\n'
                     f'<rect width="{self.w}" height="{self.h}" fill="#ffffff"/>\n'
                     + "\n".join(self.b) + "\n</svg>\n")
        render_png(p, EV / f"{name}.png")
        print("wrote", p.name, p.with_suffix(".png").name)


def header(s, title, sub, note):
    s.text(40, 42, title, 23, weight="bold")
    s.text(40, 68, sub, 13, fill="#333")
    s.text(40, 88, note, 11, fill="#555")


def legend(s, x, y, items):
    for i, (label, col) in enumerate(items):
        s.rect(x + i * 260, y - 11, 15, 12, COL.get(col, col))
        s.text(x + i * 260 + 21, y, label, 12)


def bar_groups(s, x0, y0, pw, ph, groups, series, ymax, unit, fmt="{:.1f}", ticks=5):
    gw = pw / max(1, len(groups)); bw = gw / (len(series) + 1.2)
    for t in range(ticks + 1):
        v = ymax * t / ticks; y = y0 + ph - ph * t / ticks
        s.line(x0, y, x0 + pw, y, "#e3e6ea")
        s.text(x0 - 8, y + 4, fmt.format(v), 11, anchor="end", fill="#444")
    s.text(x0 - 65, y0 - 14, unit, 11, fill="#444")
    for gi, (label, vals) in enumerate(groups):
        gx = x0 + gi * gw
        for si, v in enumerate(vals):
            if v is None: continue
            bh = ph * min(1.0, v / ymax)
            s.rect(gx + gw * 0.12 + si * bw, y0 + ph - bh, bw * 0.88, bh, COL[series[si][0]])
            s.text(gx + gw * 0.12 + si * bw + bw * 0.44, y0 + ph - bh - 5, fmt.format(v), 10,
                   anchor="middle", fill="#222")
        s.text(gx + gw / 2, y0 + ph + 19, label, 12, anchor="middle")
    s.line(x0, y0 + ph, x0 + pw, y0 + ph, "#333", 1.5)


def main() -> int:
    doc = json.loads((EV / "performance-analysis.json").read_text())
    iso = doc.get("isolated", [])
    base = {r["key"]: r for r in doc.get("baseline_archived_rows", [])}
    # Chart A: isolated gate/decay + sigmoid
    s = Svg(1500, 980)
    header(s, "R003.G.2D Isolated recurrent gating/decay/sigmoid kernel time",
           "Apple M3 Max 128 GB; isolated GPUStart/GPUEnd medians; identical inputs; paired A/B where shown",
           "Numerical contract: bit-exact vs Gforth binary64 incumbent (strict); 0 bit differences all measured shapes")
    legend(s, 60, 118, [("Archived R003.G.2C incumbent", "before"),
                        ("Corrected exact reference (inc)", "inc"), ("Optimized (opt)", "opt")])
    gate = {(r["model"], r["B"]): r for r in iso if r["kind"] == "gate_decay"}
    sig = {(r["model"], r["B"]): r for r in iso if r["kind"] == "sigmoid"}
    groups = []; vals = []
    for model, B in (("27b", 1), ("27b", 32), ("08b", 1), ("08b", 32)):
        r = gate.get((model, B)); bkey = f"{model}_gate_decay_B{B}"
        b = base.get(bkey, {}).get("gpu_us_median")
        groups.append((f"{model.upper()} gate B={B}", [b, r["incumbent_gpu_us_median"], r["optimized_gpu_us_median"]]))
        vals += [b or 0, r["incumbent_gpu_us_median"], r["optimized_gpu_us_median"]]
    bar_groups(s, 90, 160, 1340, 320, groups, [("before",), ("inc",), ("opt",)], max(vals) * 1.12,
               "µs per layer call", fmt="{:.0f}")
    s.text(60, 540, "Sigmoid (B=1 and B=32)", 16, weight="bold")
    groups2 = []; vals2 = []
    for model, B in (("27b", 1), ("27b", 32), ("08b", 1), ("08b", 32)):
        r = sig.get((model, B)); bkey = f"{model}_sigmoid_B{B}"
        b = base.get(bkey, {}).get("gpu_us_median")
        groups2.append((f"{model.upper()} sig B={B}", [b, r["incumbent_gpu_us_median"], r["optimized_gpu_us_median"]]))
        vals2 += [b or 0, r["incumbent_gpu_us_median"], r["optimized_gpu_us_median"]]
    bar_groups(s, 90, 600, 1340, 280, groups2, [("before",), ("inc",), ("opt",)], max(vals2) * 1.12,
               "µs per layer call", fmt="{:.0f}")
    s.save("chart-a-isolated-recurrent")

    # Chart B: device-observed fast path acceptance / fallback
    s = Svg(1500, 800)
    header(s, "R003.G.2D Device-observed fast-path acceptance and exact fallback",
           "Apple M3 Max; counters written by kernels into device stats buffer and read at quiescent boundaries",
           "Strict bit-exact contract; gate/decay and sigmoid opt counters; fixture categories from kernel-qualification.json")
    legend(s, 60, 118, [("Fast certified", "fast"), ("Exact fallback", "fallback")])
    dc = doc.get("device_counters", {})
    names = [("real_27b", "27B real activations"), ("real_08b", "0.8B real activations"),
             ("model_shapes_batches", "model shapes B=1..32"), ("wide_boundary", "wide/boundary/special"),
             ("near_midpoint", "near-FP32-midpoint"), ("sigmoid", "sigmoid fixture")]
    groups = []
    for key, label in names:
        v = dc.get(key)
        if not v: continue
        tot = v[0] or 1; fb = v[1]
        groups.append((label, [100.0 * (tot - fb) / tot, 100.0 * fb / tot]))
    bar_groups(s, 90, 165, 1330, 520, groups, [("fast",), ("fallback",)], 100.0, "% of elements",
               fmt="{:.2f}")
    s.save("chart-b-fastpath-fallback")

    # Chart C: whole-engine graph=4 before/after
    s = Svg(1500, 900)
    header(s, "R003.G.2D Qwen3.8-27B graph=4 whole-engine throughput",
           "Apple M3 Max 128 GB; 48 new tokens; q8opt + optimized vsum + BF16 a7; shared host (owner llama-server untouched)",
           "Strict bit-exact contract; isolated vs whole-engine distinguished; paired same-process ratios robust to host drift")
    arch = doc.get("archived_g4_a7_before", {})
    we = doc.get("whole_engine_primary", {})
    paired = doc.get("paired_whole_engine", {})
    wls = [("w3_short", 55), ("card185", 166), ("long512", 547)]
    legend(s, 60, 118, [("Archived R003.G.2C before", "before"),
                        ("Fresh corrected exact inc", "inc"), ("Fresh opt", "opt")])
    groups = []; vals = []
    for wl, nt in wls:
        a = (arch.get(wl) or {}).get("prefill_tps_median")
        ir = ((we.get(wl) or {}).get("g4_recinc") or {}).get("prefill_tps_median")
        op = ((we.get(wl) or {}).get("g4_recopt") or {}).get("prefill_tps_median")
        groups.append((f"prefill {nt}t", [a, ir, op])); vals += [a or 0, ir or 0, op or 0]
    bar_groups(s, 90, 165, 1330, 260, groups, [("before",), ("inc",), ("opt",)], max(vals) * 1.15,
               "tokens/s (prefill)", fmt="{:.1f}")
    s.text(60, 480, "Decode (committed, 47 steps)", 15, weight="bold")
    groups = []; vals = []
    for wl, nt in wls:
        a = (arch.get(wl) or {}).get("decode_tps_median")
        ir = ((we.get(wl) or {}).get("g4_recinc") or {}).get("decode_tps_median")
        op = ((we.get(wl) or {}).get("g4_recopt") or {}).get("decode_tps_median")
        groups.append((f"decode {nt}t", [a, ir, op])); vals += [a or 0, ir or 0, op or 0]
    bar_groups(s, 90, 520, 1330, 260, groups, [("before",), ("inc",), ("opt",)], max(vals) * 1.18,
               "tokens/s (decode)", fmt="{:.2f}")
    if paired:
        y = 835
        for wl, _ in wls:
            p = paired.get(wl, {}).get("pairs", {})
            rat = p.get("ratios", {})
            if rat:
                s.text(60, y, f"paired same-process {wl}: prefill ratio {rat['prefill_us']['median']:.4f}, "
                             f"decode ratio {rat['decode_us']['median']:.4f}", 11)
                y += 18
    s.save("chart-c-whole-engine-before-after")

    # Chart D: updated remaining bottlenecks (modeled)
    s = Svg(1500, 980)
    header(s, "R003.G.2D Remaining Qwen3.8-27B graph=4 decode bottlenecks (modeled)",
           "Apple M3 Max; card185 decode category model (archived KPROF dispatch counts × isolated kernel times)",
           "Strict contract; MODELED shares, not hardware counters; recurrent_gating updated with measured isolated opt times")
    upd = doc.get("updated_profile_model", {}).get("decode", {})
    rows_after = [(r["label"], r["share_before_pct"], r["share_after_pct"]) for r in upd.get("rows", [])]
    total_before = upd.get("total_g2c_ms", 0.0)
    total_after = upd.get("total_after_ms", 0.0)
    top = rows_after[:9]
    legend(s, 60, 118, [("Before G2D (R003.G.2C production model)", "before"),
                        ("After G2D (modeled with opt)", "opt")])
    y = 160
    maxv = max(max(a, b) for _, a, b in top) * 1.15
    for label, a, b in top:
        s.text(400, y + 14, label[:44], 11, anchor="end")
        w1 = 900 * a / maxv; w2 = 900 * b / maxv
        s.rect(410, y, w1, 12, COL["before"])
        s.rect(410, y + 15, w2, 12, COL["opt"])
        s.text(415 + max(w1, w2) + 6, y + 12, f"{a:.1f}% -> {b:.1f}%", 11)
        y += 42
    s.text(60, y + 30, f"Modeled GPU ms before G2D {total_before:.1f}; after {total_after:.1f}; "
                       f"conditional speedup {total_before/total_after:.3f}x (model-derived, not measured)",
           13, weight="bold")
    s.save("chart-d-remaining-bottlenecks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
