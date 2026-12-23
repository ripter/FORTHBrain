#!/usr/bin/env python3
"""R003.G.2A — Owner-readable SVG + PNG charts (A: isolated vsum kernel,
B: whole-engine progress, C: before/after bottlenecks)."""
from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EV = EXP / "evidence"
ARCH_EV = ROOT / "experiments/r003g1-metal-performance-characterization/evidence"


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
    scale = 2
    size = side * scale
    p = subprocess.run(["qlmanage", "-t", "-s", str(size), "-o", str(png_path.parent), str(tmp_svg)],
                       capture_output=True, text=True)
    gen = png_path.parent / f"{tmp_svg.name}.png"
    if p.returncode != 0 or not gen.exists():
        tmp_svg.unlink(missing_ok=True)
        raise RuntimeError(f"qlmanage failed: {p.stderr or p.stdout}")
    cp = subprocess.run(["magick", str(gen), "-crop", f"{w*scale}x{h*scale}+0+0",
                         "+repage", str(png_path)], capture_output=True, text=True)
    if cp.returncode != 0:
        cp = subprocess.run(["sips", "-c", str(h*scale), str(w*scale), str(gen),
                             "--out", str(png_path)], capture_output=True, text=True)
    gen.unlink(missing_ok=True)
    tmp_svg.unlink(missing_ok=True)
    if cp.returncode != 0:
        raise RuntimeError(f"PNG crop failed: {cp.stderr or cp.stdout}")


def write_svg(name: str, w: int, h: int, body: list[str]) -> Path:
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
           f'viewBox="0 0 {w} {h}" font-family="Helvetica">\n'
           + "\n".join(body) + "\n</svg>\n")
    p = EV / f"{name}.svg"
    p.write_text(svg)
    render_png(p, EV / f"{name}.png")
    return p


def chart_a() -> None:
    iso = json.loads((EV / "isolated-vsum-bench.json").read_text())
    perf = json.loads((EV / "performance-analysis.json").read_text()) if (EV / "performance-analysis.json").exists() else {}
    cases = {c["name"]: c for c in iso["cases"]}
    W, H = 1700, 980
    b = [f'<rect width="{W}" height="{H}" fill="#f8fafc"/>']
    b.append(f'<text x="{W/2}" y="32" text-anchor="middle" font-size="21" font-weight="700" fill="#0f172a">Chart A — Attention Value Accumulation: Production Incumbent vs Output-Parallel Strict Kernel</text>')
    b.append(f'<text x="{W/2}" y="55" text-anchor="middle" font-size="11.5" fill="#475569">Isolated production kernel measurements on real 27B / 0.8B head shapes (B=1 decode, identical inputs, buffers, parameters, timing boundary; group-encoded GPU ms per dispatch; NOT complete-model times). Strict bit-identical outputs (0 diffs).</text>')
    panels = [
        ("27b", "Qwen3.8-27B (nh=24, nkv=4, hd=256)", 30),
        ("08b", "Qwen3.5-0.8B (nh=8, nkv=2, hd=256)", 860),
    ]
    Ls = [55, 166, 547, 1352, 2048]
    for tag, title, x0 in panels:
        y0, pw, ph = 85, 810, 790
        b.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" rx="10" fill="#ffffff" stroke="#cbd5e1"/>')
        b.append(f'<text x="{x0+pw/2}" y="{y0+28}" text-anchor="middle" font-size="15" font-weight="700" fill="#0f172a">{esc(title)}</text>')
        px, py = x0 + 85, y0 + 70
        plot_w, plot_h = pw - 120, ph - 220
        vals = []
        rows = []
        for L in Ls:
            c = cases.get(f"{tag}_decode_L{L}")
            if not c:
                continue
            inc = c["timings"]["group_incumbent"]["gpu_ms_per_dispatch_median"]
            opt = c["timings"]["group_optimized"]["gpu_ms_per_dispatch_median"]
            sync_inc = c["timings"]["incumbent"]["gpu_ms_median"]
            sync_opt = c["timings"]["optimized"]["gpu_ms_median"]
            sp = c["speedup_group_gpu_median"]
            rows.append((L, inc, opt, sp, sync_inc, sync_opt))
            vals += [inc, opt]
        # log scale y with min/max
        vmin = max(0.005, min(vals) * 0.5)
        vmax = max(vals) * 1.6
        def yof(v):
            return py + plot_h * (1 - (math.log10(max(v, vmin)) - math.log10(vmin)) / (math.log10(vmax) - math.log10(vmin)))
        for k in range(0, 6):
            tick = 10 ** (math.log10(vmin) + k * (math.log10(vmax) - math.log10(vmin)) / 5)
            yy = yof(tick)
            b.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px+plot_w}" y2="{yy:.1f}" stroke="#e2e8f0"/>')
            lab = f"{tick:.3f}" if tick < 0.1 else (f"{tick:.2f}" if tick < 10 else f"{tick:.0f}")
            b.append(f'<text x="{px-8}" y="{yy+3:.1f}" text-anchor="end" font-size="9" fill="#64748b">{lab}</text>')
        b.append(f'<text x="{x0+20}" y="{py+plot_h/2:.1f}" font-size="10" fill="#475569" transform="rotate(-90 {x0+20} {py+plot_h/2:.1f})" text-anchor="middle">GPU ms / dispatch (log scale)</text>')
        group_w = plot_w / len(rows)
        bar_w = min(46, group_w * 0.22)
        for gi, (L, inc, opt, sp, sinc, sopt) in enumerate(rows):
            gx = px + gi * group_w + (group_w - 2 * bar_w) / 2
            for si, (v, col) in enumerate(((inc, "#dc2626"), (opt, "#16a34a"))):
                bx = gx + si * (bar_w + 2)
                y = yof(v)
                bh = py + plot_h - y
                b.append(f'<rect x="{bx:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{max(bh,1):.1f}" fill="{col}"/>')
                lab = f"{v:.3f}" if v < 1 else f"{v:.2f}"
                b.append(f'<text x="{bx+bar_w/2:.1f}" y="{y-4:.1f}" text-anchor="middle" font-size="7.5" font-weight="600" fill="#0f172a">{lab}</text>')
            yy_s = yof(max(inc, opt) * 1.8)
            b.append(f'<text x="{px+gi*group_w+group_w/2:.1f}" y="{yy_s:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="#15803d">{sp:.1f}×</text>')
            b.append(f'<text x="{px+gi*group_w+group_w/2:.1f}" y="{py+plot_h+20}" text-anchor="middle" font-size="11" font-weight="600" fill="#334155">L={L}</text>')
            b.append(f'<text x="{px+gi*group_w+group_w/2:.1f}" y="{py+plot_h+36}" text-anchor="middle" font-size="8.5" fill="#64748b">sync {sinc:.2f}→{sopt:.2f} ms</text>')
        # legend
        lx, ly = x0 + 60, y0 + ph - 70
        b.append(f'<rect x="{lx}" y="{ly}" width="14" height="10" fill="#dc2626"/>')
        b.append(f'<text x="{lx+19}" y="{ly+9}" font-size="10" fill="#334155">Incumbent: one thread / 64-dim group (grid = ceil(hd/64) × nh, 32×1 threads)</text>')
        b.append(f'<rect x="{lx}" y="{ly+20}" width="14" height="10" fill="#16a34a"/>')
        b.append(f'<text x="{lx+19}" y="{ly+29}" font-size="10" fill="#334155">Optimized: one thread / output element (grid = hd × nh, 32×1 threads)</text>')
    # whole-model distinction footnote using observed 27B long512 decode if available
    fn = "Whole-model results are deliberately NOT plotted here; see Chart B. " \
         "This panel isolates kernel GPU time across populated context lengths."
    if perf.get("whole_engine", {}).get("primary"):
        p = perf["whole_engine"]["primary"].get("27b/long512")
        if p:
            fn += f" Observed complete-model 27B long512 decode: {p['incumbent']['decode_tps']['median']:.2f}→{p['optimized']['decode_tps']['median']:.2f} tok/s ({p['decode_speedup_pct']:+.1f}%)."
    b.append(f'<text x="{W/2}" y="{H-14}" text-anchor="middle" font-size="9.8" fill="#475569">{esc(fn)}</text>')
    write_svg("chart-a-attention-value-accumulation", W, H, b)


def chart_b() -> None:
    bench = json.loads((EV / "whole-engine-bench.json").read_text())
    r1 = json.loads((ARCH_EV / "performance-summary.json").read_text())
    summary = bench.get("summary", {})
    W, H = 1750, 1050
    b = [f'<rect width="{W}" height="{H}" fill="#f8fafc"/>']
    b.append(f'<text x="{W/2}" y="32" text-anchor="middle" font-size="21" font-weight="700" fill="#0f172a">Chart B — Qwen3.8-27B Whole-Engine Progress (Shared Host, Fresh Rotated Samples)</text>')
    b.append(f'<text x="{W/2}" y="55" text-anchor="middle" font-size="11.2" fill="#475569">Prompt token lengths 55 / 166 / 547 / 1352; batch 32, ctx 4096, greedy, 48 new tokens (47 committed decode steps); 27B workers=10. Meta vars: graph=2 default; graph=4 opt vs orig primary 3 rotated reps; other configs 1 fresh rep; llama.cpp Metal latest R003.G.1 historical (not remeasured).</text>')
    wls = [("w3_short", "55 tokens"), ("card185", "166 tokens"), ("long512", "547 tokens"), ("long1200", "1352 tokens")]
    series = [
        ("cpu_r002", "Native CPU R002", "#64748b"),
        ("metal_g2", "Metal graph=2", "#0ea5e9"),
        ("metal_g3", "Metal graph=3", "#2563eb"),
        ("metal_g4_inc", "Metal graph=4 original vsum", "#dc2626"),
        ("metal_g4_opt", "Metal graph=4 optimized vsum", "#16a34a"),
        ("llamacpp", "llama.cpp Metal (historical R003.G.1)", "#9333ea"),
    ]
    panels = [
        (30, 88, 825, 850, "Prefill throughput (tok/s)", "prefill"),
        (885, 88, 825, 850, "Committed decode throughput (tok/s)", "decode"),
    ]
    for x0, y0, pw, ph, title, mode in panels:
        b.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" rx="10" fill="#ffffff" stroke="#cbd5e1"/>')
        b.append(f'<text x="{x0+pw/2}" y="{y0+28}" text-anchor="middle" font-size="15" font-weight="700" fill="#0f172a">{esc(title)}</text>')
        px, py = x0 + 75, y0 + 75
        plot_w, plot_h = pw - 110, ph - 235
        vals_all = []
        data = []
        for wl, label in wls:
            row = []
            for key, lab, col in series:
                v = None
                if key == "llamacpp":
                    try:
                        blk = r1["llamacpp"]["27b"]["workloads"][wl]
                        v = blk["internal_prefill_tps" if mode == "prefill" else "sse_committed_decode_tps"]["median"]
                    except Exception:
                        v = None
                else:
                    k = f"27b/{wl}/{key}"
                    if k in summary:
                        v = summary[k][mode + "_tps"]["median"]
                if v is not None:
                    vals_all.append(v)
                row.append((key, lab, col, v))
            data.append((wl, label, row))
        vmax = max(vals_all) * 1.2 if vals_all else 1.0
        step = max(1, int(math.ceil(vmax / 6)))
        for tick in range(0, int(vmax) + step, step):
            yy = py + plot_h * (1 - tick / vmax)
            b.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px+plot_w}" y2="{yy:.1f}" stroke="#e2e8f0"/>')
            b.append(f'<text x="{px-8}" y="{yy+3:.1f}" text-anchor="end" font-size="9" fill="#64748b">{tick}</text>')
        b.append(f'<text x="{x0+20}" y="{py+plot_h/2:.1f}" font-size="10" fill="#475569" transform="rotate(-90 {x0+20} {py+plot_h/2:.1f})" text-anchor="middle">tokens / second</text>')
        group_w = plot_w / len(data)
        bar_w = min(26, group_w * 0.145)
        for gi, (wl, label, row) in enumerate(data):
            gx = px + gi * group_w + (group_w - len(row) * bar_w) / 2
            for si, (key, lab, col, v) in enumerate(row):
                bx = gx + si * bar_w
                if v is None:
                    b.append(f'<text x="{bx+bar_w/2:.1f}" y="{py+plot_h-6:.1f}" text-anchor="middle" font-size="7" fill="#94a3b8">n/a</text>')
                    continue
                bh = plot_h * v / vmax
                yy = py + plot_h - bh
                fill = col
                op = "0.55" if key == "llamacpp" else "1"
                b.append(f'<rect x="{bx:.1f}" y="{yy:.1f}" width="{bar_w-2:.1f}" height="{max(bh,1):.1f}" fill="{fill}" fill-opacity="{op}"/>')
                b.append(f'<text x="{bx+(bar_w-2)/2:.1f}" y="{yy-3:.1f}" text-anchor="middle" font-size="6.8" font-weight="600" fill="#0f172a">{v:.1f}</text>')
            b.append(f'<text x="{px+gi*group_w+group_w/2:.1f}" y="{py+plot_h+20}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#334155">{esc(label)}</text>')
        lx, ly = x0 + 30, y0 + ph - 82
        for i, (key, lab, col) in enumerate(series):
            xx = lx + (i % 3) * 260
            yy = ly + (i // 3) * 20
            b.append(f'<rect x="{xx}" y="{yy}" width="14" height="10" fill="{col}" fill-opacity="{0.55 if key == "llamacpp" else 1}"/>')
            b.append(f'<text x="{xx+19}" y="{yy+9}" font-size="9.2" fill="#334155">{esc(lab)}</text>')
    b.append(f'<text x="{W/2}" y="{H-45}" text-anchor="middle" font-size="9.5" fill="#475569">Engine-internal warm timings (after 2-token warmup + reset) on shared host with owner llama-server running; values are measured, not guaranteed. 1352-token panel has fresh graph=4 pair only; other configs not rerun there (n/a).</text>')
    b.append(f'<text x="{W/2}" y="{H-24}" text-anchor="middle" font-size="9.5" fill="#475569">llama.cpp values are historical latest matched-model Metal numbers from R003.G.1 (not remeasured); cross-engine timing classes differ (internal vs SSE committed decode); see PERFORMANCE-ANALYSIS.md.</text>')
    write_svg("chart-b-whole-engine-progress", W, H, b)


def chart_c() -> None:
    prof = json.loads((EV / "profile-categories.json").read_text())
    cases = prof.get("cases", {})
    inc = cases.get("27b/card185/incumbent")
    opt = cases.get("27b/card185/optimized")
    if not inc or not opt:
        raise RuntimeError("profile-categories.json missing card185 cases")
    W, H = 1700, 1080
    b = [f'<rect width="{W}" height="{H}" fill="#f8fafc"/>']
    b.append(f'<text x="{W/2}" y="32" text-anchor="middle" font-size="21" font-weight="700" fill="#0f172a">Chart C — Remaining Graph=4 Decode Bottlenecks (27B card185, 47 committed decode steps)</text>')
    b.append(f'<text x="{W/2}" y="55" text-anchor="middle" font-size="11.2" fill="#475569">Modeled category GPU time = isolated production kernel timings × KPROF measured dispatch counts; vsum uses exact R003.G.2A shape schedule. Measured GPU active from command-buffer timeline; blocking waits excluded (never added to GPU active). No overlapping intervals double-counted.</text>')
    # build category totals
    def rows(case):
        return {r["key"]: r for r in case["decode"]["rows"]}
    ri, ro = rows(inc), rows(opt)
    keys = sorted(ri.keys(), key=lambda k: -(max(ri[k]["gpu_ms_estimate"], ro[k]["gpu_ms_estimate"])))
    top = [k for k in keys if max(ri[k]["gpu_ms_estimate"], ro[k]["gpu_ms_estimate"]) >= 40.0][:14]
    # panel left: before/after horizontal grouped bars
    x0, y0, pw, ph = 30, 85, 900, 900
    b.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" rx="10" fill="#ffffff" stroke="#cbd5e1"/>')
    b.append(f'<text x="{x0+pw/2}" y="{y0+28}" text-anchor="middle" font-size="15" font-weight="700" fill="#0f172a">Decode GPU time by operation category (modeled ms)</text>')
    px, py = x0 + 250, y0 + 65
    plot_w, plot_h = pw - 290, ph - 215
    vmax = max(max(ri[k]["gpu_ms_estimate"], ro[k]["gpu_ms_estimate"]) for k in top) * 1.2
    rh = plot_h / max(1, len(top))
    for gi, k in enumerate(top):
        yy = py + gi * rh
        vi = ri[k]["gpu_ms_estimate"]
        vo = ro[k]["gpu_ms_estimate"]
        bh = min(15, rh * 0.36)
        w_i = plot_w * vi / vmax
        w_o = plot_w * vo / vmax
        col = "#16a34a" if k == "attention_value_accum" else "#2563eb"
        b.append(f'<text x="{px-8}" y="{yy+rh/2+3:.1f}" text-anchor="end" font-size="9.5" fill="#334155">{esc(ri[k]["label"])}</text>')
        b.append(f'<rect x="{px}" y="{yy+rh*0.14:.1f}" width="{max(w_i,1):.1f}" height="{bh:.1f}" fill="#dc2626"/>')
        b.append(f'<text x="{px+w_i+4:.1f}" y="{yy+rh*0.14+bh-2:.1f}" font-size="8.2" fill="#7f1d1d">{vi:.1f}</text>')
        b.append(f'<rect x="{px}" y="{yy+rh*0.52:.1f}" width="{max(w_o,1):.1f}" height="{bh:.1f}" fill="{col}"/>')
        b.append(f'<text x="{px+w_o+4:.1f}" y="{yy+rh*0.52+bh-2:.1f}" font-size="8.2" fill="#14532d">{vo:.1f}</text>')
    b.append(f'<text x="{px+plot_w/2}" y="{py+plot_h+20}" text-anchor="middle" font-size="10" fill="#475569">GPU ms (modeled, linear scale)</text>')
    lx, ly = x0 + 50, y0 + ph - 55
    b.append(f'<rect x="{lx}" y="{ly}" width="14" height="10" fill="#dc2626"/><text x="{lx+19}" y="{ly+9}" font-size="10" fill="#334155">Before: original vsum</text>')
    b.append(f'<rect x="{lx+240}" y="{ly}" width="14" height="10" fill="#16a34a"/><text x="{lx+259}" y="{ly+9}" font-size="10" fill="#334155">After: optimized vsum</text>')
    b.append(f'<rect x="{lx+500}" y="{ly}" width="14" height="10" fill="#2563eb"/><text x="{lx+519}" y="{ly+9}" font-size="10" fill="#334155">After: other categories</text>')
    # panel right: summary and top remaining
    rx, ry, rw, rh2 = 960, 85, 710, 900
    b.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh2}" rx="10" fill="#ffffff" stroke="#cbd5e1"/>')
    b.append(f'<text x="{rx+rw/2}" y="{ry+28}" text-anchor="middle" font-size="15" font-weight="700" fill="#0f172a">What changed and what remains</text>')
    vi = ri["attention_value_accum"]["gpu_ms_estimate"]
    vo = ro["attention_value_accum"]["gpu_ms_estimate"]
    mi = inc["decode"]["measured_gpu_active_ms"]
    mo = opt["decode"]["measured_gpu_active_ms"]
    si = inc["decode"]["modeled_gpu_ms_sum"]
    so = opt["decode"]["modeled_gpu_ms_sum"]
    lines = [
        f"Measured decode GPU active (timeline): {mi:.1f} ms → {mo:.1f} ms ({100*(1-mo/mi):+.1f}%).",
        f"Modeled category sum: {si:.1f} ms → {so:.1f} ms; unaccounted: {inc['decode']['unaccounted_ms']:.1f} → {opt['decode']['unaccounted_ms']:.1f} ms.",
        f"Value accumulation: {vi:.1f} ms → {vo:.1f} ms (removed {vi-vo:.1f} ms, {100*(vi-vo)/max(vi,1e-9):.1f}% of its time; {100*(vi-vo)/mi:.1f}% of before GPU active).",
        f"Vsum share of modeled decode GPU: {100*vi/si:.1f}% → {100*vo/so:.1f}%; of measured GPU active: {100*vi/mi:.1f}% → {100*vo/mo:.1f}%.",
        "",
        "Remaining categories after integration (modeled %, measured GPU active):",
    ]
    after_rows = sorted(ro.values(), key=lambda r: -r["gpu_ms_estimate"])
    for r in after_rows[:8]:
        lines.append(f"  • {r['label']}: {r['gpu_ms_estimate']:.1f} ms  ({r['pct_of_measured_gpu']:.1f}% of measured GPU active)")
    lines += [
        "",
        "Note: modeled category sums are estimates from isolated kernels × measured dispatch counts;",
        "unaccounted is intra-command-buffer dispatch/barrier gaps, cache/data-dependent effects and interpolation.",
        "The three largest remaining decode categories above identify the next optimization target;",
        "blocking waits are overlapped GPU work and are not added to GPU active time.",
    ]
    yy = ry + 70
    for ln in lines:
        if not ln:
            yy += 12
            continue
        weight = "700" if ln.startswith(("Remaining", "Value accumulation", "Measured")) else "400"
        size = 12.5 if ln.startswith(("Remaining", "Value accumulation")) else 10.5
        col = "#0f172a" if weight == "700" else "#334155"
        b.append(f'<text x="{rx+24}" y="{yy}" font-size="{size}" font-weight="{weight}" fill="{col}">{esc(ln)}</text>')
        yy += 22 if size > 11 else 18
    write_svg("chart-c-remaining-bottlenecks", W, H, b)


def main() -> int:
    EV.mkdir(parents=True, exist_ok=True)
    chart_a()
    chart_b()
    chart_c()
    print("wrote charts A/B/C SVG+PNG")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
