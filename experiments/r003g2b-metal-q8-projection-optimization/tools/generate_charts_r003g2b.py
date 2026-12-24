#!/usr/bin/env python3
"""R003.G.2B — SVG + PNG charts A/B/C/D.

Chart A: isolated Q8_0 decode effective logical bandwidth (incumbent vs
optimized) with contextual streaming reference.
Chart B: batched prefill GEMM timing/throughput vs batch and B=32 shapes.
Chart C: whole-engine 27B before/after graph=2/graph=4 plus historical
llama.cpp context (actual vs historical clearly separated).
Chart D: remaining modeled 27B decode operation-category breakdown before/after.
"""
from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parent.parent
EV = EXP / "evidence"
ARCH_G2A = ROOT / "experiments/r003g2a-metal-parallel-vsum"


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
        cp = subprocess.run(["sips", "-c", str(h * scale), str(w * scale), str(gen),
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
    fin = json.loads((EV / "final-isolated-bench.json").read_text())
    base = json.loads((EV / "baseline-q8.json").read_text())
    rows = [r for r in fin["rows"] if r["model"] == "27b" and r["suite"] == "gemv" and r["B"] == 1]
    order = ["linear_attn_qkv", "linear_attn_gate", "linear_ssm_beta", "linear_ssm_alpha",
             "linear_ssm_out", "linear_ffn_up", "linear_ffn_gate", "linear_ffn_down",
             "full_attn_output"]
    rows = sorted(rows, key=lambda r: order.index(r["label"]))
    stream = base["stream_read_reference"]["logical_gb_s"]
    W, H = 1700, 940
    b = [f'<rect width="{W}" height="{H}" fill="#f8fafc"/>']
    b.append(f'<text x="{W/2}" y="32" text-anchor="middle" font-size="21" font-weight="700" fill="#0f172a">Chart A — Q8_0 Decode GEMV: Effective Logical Bandwidth (27B B=1, isolated kernels)</text>')
    b.append(f'<text x="{W/2}" y="55" text-anchor="middle" font-size="11.2" fill="#475569">Real GGUF tensor slices, identical Q8_0 activations/buffers, paired repeated grouped GPU time (~12 ms commands, barriers) on shared host; 0 bit differences. Logical weight bytes / GPU time, NOT hardware DRAM counters or complete-model throughput. Streaming reference is contextual, not an assumed projection ceiling.</text>')
    x0, y0, pw, ph = 110, 395, 1500, 420
    # Legend / reference lines
    for val, col, lbl in ((stream, "#0ea5e9", f"same-host streaming read {stream:.1f} GB/s (logical)"),
                          (378.9, "#64748b", "R003.G.1 streaming read 378.9 GB/s (historical)")):
        yy = y0 + ph - (val / 420.0) * ph
        b.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="{col}" stroke-dasharray="7 5" stroke-width="1.5"/>')
        b.append(f'<text x="{x0+pw-4}" y="{yy-5:.1f}" text-anchor="end" font-size="10.5" fill="{col}">{esc(lbl)}</text>')
    # axes
    for tick in range(0, 401, 50):
        yy = y0 + ph - (tick / 420.0) * ph
        b.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="#e2e8f0"/>')
        b.append(f'<text x="{x0-8}" y="{yy+3:.1f}" text-anchor="end" font-size="10" fill="#64748b">{tick}</text>')
    b.append(f'<text x="30" y="{y0+ph/2:.1f}" font-size="11" fill="#475569" transform="rotate(-90 30 {y0+ph/2:.1f})" text-anchor="middle">Effective logical GB/s</text>')
    gw = pw / len(rows)
    bw = min(44, gw * 0.24)
    for i, r in enumerate(rows):
        gx = x0 + i * gw + (gw - 2 * bw) / 2
        vals = [("incumbent", r["incumbent"]["group_gb_s"], "#dc2626"),
                ("optimized", r["optimized"]["group_gb_s"], "#16a34a")]
        for j, (tag, v, col) in enumerate(vals):
            bh = (v / 420.0) * ph
            bx = gx + j * (bw + 2)
            b.append(f'<rect x="{bx:.1f}" y="{y0+ph-bh:.1f}" width="{bw:.1f}" height="{max(bh,1):.1f}" fill="{col}"/>')
            b.append(f'<text x="{bx+bw/2:.1f}" y="{y0+ph-bh-4:.1f}" text-anchor="middle" font-size="8" font-weight="600" fill="#0f172a">{v:.0f}</text>')
        short = r["label"].replace("linear_", "").replace("full_", "").replace("_", " ")
        b.append(f'<text x="{x0+i*gw+gw/2:.1f}" y="{y0+ph+18}" text-anchor="middle" font-size="9.5" fill="#334155">{esc(short)}</text>')
        b.append(f'<text x="{x0+i*gw+gw/2:.1f}" y="{y0+ph+32}" text-anchor="middle" font-size="8.5" fill="#64748b">{r["M"]}×{r["K"]}</text>')
        b.append(f'<text x="{x0+i*gw+gw/2:.1f}" y="{y0+ph+47}" text-anchor="middle" font-size="9" font-weight="700" fill="#15803d">{r["speedup_paired_median"]:.3f}×</text>')
    # legend
    b.append(f'<rect x="{x0}" y="80" width="14" height="11" fill="#dc2626"/><text x="{x0+20}" y="90" font-size="11" fill="#334155">Incumbent s32_r1 (8 blocks/iter, strict fused2)</text>')
    b.append(f'<rect x="{x0+360}" y="80" width="14" height="11" fill="#16a34a"/><text x="{x0+380}" y="90" font-size="11" fill="#334155">Optimized s32_r1_u16 (16 blocks/iter, strict fused2)</text>')
    ws = fin["weighted_summary"]["27b_decode_b1"]
    b.append(f'<text x="{W/2}" y="130" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">Weighted 448-call 27B B=1 total: {ws["inc_gb_s"]:.1f} → {ws["opt_gb_s"]:.1f} GB/s ({ws["speedup"]:.3f}×; {ws["inc_ms"]:.2f} → {ws["opt_ms"]:.2f} ms/token), 0 output bit diffs</text>')
    b.append(f'<text x="{W/2}" y="{H-30}" text-anchor="middle" font-size="10" fill="#475569">Shared-host GPU state varied between sessions: reproduced slow-state incumbent was ~212 GB/s (see BASELINE-KERNEL-PROFILE.md); paired fast-state values are shown above. Tiny M=48 shapes are latency/occupancy limited; large shapes reach 313–328 GB/s.</text>')
    b.append(f'<text x="{W/2}" y="{H-12}" text-anchor="middle" font-size="10" fill="#475569">Actual measurements (isolated kernels), not projections. Output canaries/guards intact; qualification 320/320 exact.</text>')
    write_svg("chart-a-q8-decode-bandwidth", W, H, b)


def chart_b() -> None:
    fin = json.loads((EV / "final-isolated-bench.json").read_text())
    rows = fin["rows"]
    W, H = 1750, 1020
    b = [f'<rect width="{W}" height="{H}" fill="#f8fafc"/>']
    b.append(f'<text x="{W/2}" y="32" text-anchor="middle" font-size="21" font-weight="700" fill="#0f172a">Chart B — Q8_0 Batched Prefill GEMM: Incumbent vs Optimized Production Dispatch</text>')
    b.append(f'<text x="{W/2}" y="55" text-anchor="middle" font-size="11.2" fill="#475569">Isolated kernels on real 27B GGUF weights, identical activations/buffers, paired grouped GPU time, 0 bit differences. q8opt selects r4_b8 only for B=32 &amp; M≥1024 &amp; K≥4096; all other batch/shape domains keep incumbent kernels (0.8B unchanged).</text>')
    # Left panel: timing vs B for ffn_up
    x0, y0, pw, ph = 90, 300, 760, 470
    b.append(f'<rect x="{x0-20}" y="110" width="{pw+40}" height="760" rx="10" fill="#ffffff" stroke="#cbd5e1"/>')
    b.append(f'<text x="{x0+pw/2}" y="150" text-anchor="middle" font-size="15" font-weight="700" fill="#0f172a">27B ffn_up (17408×5120): GPU ms vs batch B</text>')
    bs = [2, 4, 7, 8, 16, 19, 32]
    sel = [r for r in rows if r["model"] == "27b" and r["suite"] == "gemm"
           and r["label"] == "linear_ffn_up"]
    by_b = {r["B"]: r for r in sel}
    inc_vals = [by_b[B]["incumbent"]["group_ms"] for B in bs]
    opt_vals = [by_b[B]["optimized"]["group_ms"] for B in bs]
    vmax = max(inc_vals + opt_vals) * 1.15
    def yof(v): return y0 + ph - (v / vmax) * ph
    for tick in range(0, int(vmax * 1000) + 1, 500):
        v = tick / 1000.0
        if v > vmax:
            break
        yy = yof(v)
        b.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="#e2e8f0"/>')
        b.append(f'<text x="{x0-8}" y="{yy+3:.1f}" text-anchor="end" font-size="10" fill="#64748b">{v:.1f}</text>')
    b.append(f'<text x="{x0-50}" y="{y0+ph/2:.1f}" font-size="11" fill="#475569" transform="rotate(-90 {x0-50} {y0+ph/2:.1f})" text-anchor="middle">GPU ms / call</text>')
    xpos = {B: x0 + (i + 0.5) * pw / len(bs) for i, B in enumerate(bs)}
    for vals, col, lbl in ((inc_vals, "#dc2626", "incumbent dispatch"),
                           (opt_vals, "#16a34a", "q8opt dispatch")):
        pts = " ".join(f"{xpos[B]:.1f},{yof(v):.1f}" for B, v in zip(bs, vals))
        b.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.5"/>')
        for B, v in zip(bs, vals):
            b.append(f'<circle cx="{xpos[B]:.1f}" cy="{yof(v):.1f}" r="4.5" fill="{col}"/>')
            b.append(f'<text x="{xpos[B]:.1f}" y="{yof(v)-9:.1f}" text-anchor="middle" font-size="8.5" font-weight="600" fill="{col}">{v*1000:.0f}µs</text>')
    for B in bs:
        b.append(f'<text x="{xpos[B]:.1f}" y="{y0+ph+20}" text-anchor="middle" font-size="11" fill="#334155">B={B}</text>')
    b.append(f'<rect x="{x0+120}" y="{y0+ph+40}" width="14" height="10" fill="#dc2626"/><text x="{x0+140}" y="{y0+ph+49}" font-size="10" fill="#334155">incumbent (s32_r1/r2_b8/r4_b4)</text>')
    b.append(f'<rect x="{x0+400}" y="{y0+ph+40}" width="14" height="10" fill="#16a34a"/><text x="{x0+420}" y="{y0+ph+49}" font-size="10" fill="#334155">optimized q8opt (u16 decode; r4_b8 B=32)</text>')
    b.append(f'<text x="{x0+150}" y="{y0+ph+75}" font-size="10.5" fill="#475569">No change B=2..19 (speedup 0.995–1.010×); B=32 switches to r4_b8 (+6.6% ffn_up). Logical throughput ffn_up B=32: 1.63 → 1.74 TFLOP/s.</text>')
    # Right panel: B=32 shapes bars
    x0, y0, pw, ph = 950, 300, 740, 470
    b.append(f'<rect x="{x0-20}" y="110" width="{pw+40}" height="760" rx="10" fill="#ffffff" stroke="#cbd5e1"/>')
    b.append(f'<text x="{x0+pw/2}" y="150" text-anchor="middle" font-size="15" font-weight="700" fill="#0f172a">27B B=32 shapes: GPU ms (incumbent vs q8opt)</text>')
    shapes = ["linear_attn_qkv", "linear_ssm_out", "linear_ffn_up", "linear_ffn_down", "linear_ssm_alpha"]
    rows32 = [next(r for r in rows if r["model"] == "27b" and r["suite"] == "gemm"
                   and r["B"] == 32 and r["label"] == s) for s in shapes]
    vmax = max(max(r["incumbent"]["group_ms"], r["optimized"]["group_ms"]) for r in rows32) * 1.15
    def y32(v): return y0 + ph - (v / vmax) * ph
    for tick in range(0, int(vmax * 1000) + 1, 500):
        v = tick / 1000.0
        if v > vmax:
            break
        yy = y32(v)
        b.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="#e2e8f0"/>')
        b.append(f'<text x="{x0-8}" y="{yy+3:.1f}" text-anchor="end" font-size="10" fill="#64748b">{v:.1f}</text>')
    b.append(f'<text x="{x0-50}" y="{y0+ph/2:.1f}" font-size="11" fill="#475569" transform="rotate(-90 {x0-50} {y0+ph/2:.1f})" text-anchor="middle">GPU ms / call</text>')
    gw = pw / len(rows32)
    bw = min(36, gw * 0.25)
    for i, r in enumerate(rows32):
        gx = x0 + i * gw + (gw - 2 * bw) / 2
        for j, (tag, col) in enumerate((("incumbent", "#dc2626"), ("optimized", "#16a34a"))):
            v = r[tag]["group_ms"]
            bh = (v / vmax) * ph
            bx = gx + j * (bw + 2)
            b.append(f'<rect x="{bx:.1f}" y="{y0+ph-bh:.1f}" width="{bw:.1f}" height="{max(bh,1):.1f}" fill="{col}"/>')
            b.append(f'<text x="{bx+bw/2:.1f}" y="{y0+ph-bh-4:.1f}" text-anchor="middle" font-size="8" font-weight="600" fill="#0f172a">{v*1000:.0f}</text>')
        short = r["label"].replace("linear_", "").replace("_", " ")
        b.append(f'<text x="{x0+i*gw+gw/2:.1f}" y="{y0+ph+18}" text-anchor="middle" font-size="9.5" fill="#334155">{esc(short)}</text>')
        b.append(f'<text x="{x0+i*gw+gw/2:.1f}" y="{y0+ph+32}" text-anchor="middle" font-size="8.5" fill="#64748b">{r["M"]}×{r["K"]}</text>')
        b.append(f'<text x="{x0+i*gw+gw/2:.1f}" y="{y0+ph+47}" text-anchor="middle" font-size="9" font-weight="700" fill="#15803d">{r["speedup_paired_median"]:.3f}×</text>')
    b.append(f'<text x="{x0+20}" y="{y0+ph+75}" font-size="10.5" fill="#475569">Tiny M=48 excluded from r4_b8 (+1.000× policy); all 0.8B B=32 shapes unchanged (0.997–1.001×); r4_b8 policy gated by M/K.</text>')
    b.append(f'<text x="{W/2}" y="{H-30}" text-anchor="middle" font-size="10" fill="#475569">Actual isolated measurements (paired grouped GPU time, shared host); not complete-model prefill throughput and not hardware DRAM traffic.</text>')
    write_svg("chart-b-q8-batched-prefill", W, H, b)


def chart_c() -> None:
    bench = json.loads((EV / "whole-engine-bench.json").read_text())
    summary = bench.get("summary", {})
    W, H = 1800, 1080
    b = [f'<rect width="{W}" height="{H}" fill="#f8fafc"/>']
    b.append(f'<text x="{W/2}" y="32" text-anchor="middle" font-size="21" font-weight="700" fill="#0f172a">Chart C — Qwen3.8-27B Whole-Engine Before/After (graph=2 &amp; graph=4, shared host)</text>')
    b.append(f'<text x="{W/2}" y="55" text-anchor="middle" font-size="11.2" fill="#475569">Actual measured engine-internal prefill and committed decode (47 steps, 48 new tokens; batch 32, ctx 4096, greedy, BF16 auto, q8 opt vs q8opt; graph=4 uses optimized exact vsum). 55/166/547 tokens: 3 rotated reps (median); 1352: 1 rep each. Purple = historical R003.G.1 llama.cpp Metal (not remeasured; different timing class).</text>')
    wls = [("w3_short", "55 tokens"), ("card185", "166 tokens"),
           ("long512", "547 tokens"), ("long1200", "1352 tokens")]
    # llama historical values verified from R003.G.1 llamacpp-current-27b.log / baseline table
    llama_pf = {"w3_short": 96.20, "card185": 135.47, "long512": 171.17, "long1200": 184.05}
    llama_dc = {"w3_short": 9.34, "card185": 8.97, "long512": 9.07, "long1200": 9.21}
    confs = [("metal_g2_inc", "g2 incumbent", "#94a3b8"),
             ("metal_g2_q8opt", "g2 q8opt", "#0ea5e9"),
             ("metal_g4_inc", "g4 incumbent q8 (vsum opt)", "#fca5a5"),
             ("metal_g4_q8opt", "g4 q8opt (vsum opt)", "#16a34a")]
    panels = [(40, "Prefill throughput (tok/s, log scale)", "prefill_tps", llama_pf, True),
              (920, "Committed decode throughput (tok/s)", "decode_tps", llama_dc, False)]
    for x0, title, field, llama, use_log in panels:
        y0, pw, ph = 310, 820, 620
        b.append(f'<rect x="{x0-20}" y="110" width="{pw+40}" height="850" rx="10" fill="#ffffff" stroke="#cbd5e1"/>')
        b.append(f'<text x="{x0+pw/2}" y="150" text-anchor="middle" font-size="15" font-weight="700" fill="#0f172a">{esc(title)}</text>')
        vals = []
        for wl, _ in wls:
            for eng, _, _ in confs:
                blk = summary.get(f"27b/{wl}/{eng}", {})
                med = blk.get(field, {}).get("median")
                if med:
                    vals.append(med)
        if use_log:
            mn, mx = 5.0, max(vals + list(llama.values())) * 1.6
        else:
            mn, mx = 0.0, max(vals + list(llama.values())) * 1.25
        def yof(v):
            if use_log:
                return y0 + ph - ph * (math.log10(max(v, mn)) - math.log10(mn)) / (math.log10(mx) - math.log10(mn))
            return y0 + ph - (v / mx) * ph
        ticks = [10, 20, 50, 100, 200] if use_log else [0, 2, 4, 6, 8, 10, 12]
        for t in ticks:
            if t < mn or t > mx:
                continue
            yy = yof(t)
            b.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="#e2e8f0"/>')
            b.append(f'<text x="{x0-8}" y="{yy+3:.1f}" text-anchor="end" font-size="10" fill="#64748b">{t}</text>')
        gw = pw / len(wls)
        bw = min(34, gw * 0.18)
        for wi, (wl, wlbl) in enumerate(wls):
            gx = x0 + wi * gw + (gw - len(confs) * (bw + 2)) / 2
            for j, (eng, _, col) in enumerate(confs):
                blk = summary.get(f"27b/{wl}/{eng}", {})
                med = blk.get(field, {}).get("median")
                if not med:
                    continue
                bh = y0 + ph - yof(med)
                bx = gx + j * (bw + 2)
                b.append(f'<rect x="{bx:.1f}" y="{yof(med):.1f}" width="{bw:.1f}" height="{max(bh,1):.1f}" fill="{col}"/>')
                b.append(f'<text x="{bx+bw/2:.1f}" y="{yof(med)-4:.1f}" text-anchor="middle" font-size="7.5" font-weight="600" fill="#0f172a">{med:.2f}</text>')
            yy = yof(llama[wl])
            b.append(f'<line x1="{x0+wi*gw+8:.1f}" y1="{yy:.1f}" x2="{x0+(wi+1)*gw-8:.1f}" y2="{yy:.1f}" stroke="#9333ea" stroke-width="2" stroke-dasharray="6 4"/>')
            b.append(f'<text x="{x0+(wi+1)*gw-12:.1f}" y="{yy-6:.1f}" text-anchor="end" font-size="9" font-weight="600" fill="#7e22ce">llama.cpp hist {llama[wl]:.2f}</text>')
            b.append(f'<text x="{x0+wi*gw+gw/2:.1f}" y="{y0+ph+24}" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">{wlbl}</text>')
            # paired gain annotation
            a = summary.get(f"27b/{wl}/metal_g2_q8opt", {}).get(field, {}).get("median")
            b0 = summary.get(f"27b/{wl}/metal_g2_inc", {}).get(field, {}).get("median")
            c0 = summary.get(f"27b/{wl}/metal_g4_q8opt", {}).get(field, {}).get("median")
            d0 = summary.get(f"27b/{wl}/metal_g4_inc", {}).get(field, {}).get("median")
            if b0 and a:
                b.append(f'<text x="{x0+wi*gw+gw/2:.1f}" y="{y0+ph+42}" text-anchor="middle" font-size="9" fill="#0f172a">g2 {(a/b0-1)*100:+.1f}%</text>')
            if d0 and c0:
                b.append(f'<text x="{x0+wi*gw+gw/2:.1f}" y="{y0+ph+56}" text-anchor="middle" font-size="9" fill="#0f172a">g4 {(c0/d0-1)*100:+.1f}%</text>')
        ly = y0 + ph + 85
        lx = x0 + 40
        for i, (eng, lbl, col) in enumerate(confs):
            xx = lx + (i % 2) * 380
            yy = ly + (i // 2) * 18
            b.append(f'<rect x="{xx}" y="{yy-9}" width="13" height="10" fill="{col}"/>')
            b.append(f'<text x="{xx+18}" y="{yy}" font-size="9.5" fill="#334155">{esc(lbl)}</text>')
        b.append(f'<rect x="{lx}" y="{ly+40}" width="26" height="3" fill="#9333ea"/><text x="{lx+32}" y="{ly+45}" font-size="9.5" fill="#334155">llama.cpp Metal historical (R003.G.1, engine-internal prompt / SSE internal predicted)</text>')
    b.append(f'<text x="{W/2}" y="{H-48}" text-anchor="middle" font-size="10" fill="#475569">Bars = actual measured FORTHBrain throughput (shared host; rotated medians); orange/red = graph=4 with incumbent Q8 and optimized vsum; green = graph=4 with q8opt and optimized vsum.</text>')
    b.append(f'<text x="{W/2}" y="{H-30}" text-anchor="middle" font-size="10" fill="#475569">Prompt processing and committed generation are separate phases; prefill log scale. Cross-engine comparison is contextual, not bitwise-equal or universal-superiority evidence.</text>')
    b.append(f'<text x="{W/2}" y="{H-12}" text-anchor="middle" font-size="10" fill="#475569">Whole-model benchmark host conditions/caveats: see BENCHMARK-METHODOLOGY.md; contaminated/spread runs preserved in raw JSON.</text>')
    write_svg("chart-c-whole-engine-before-after", W, H, b)


def chart_d() -> None:
    new = json.loads((EV / "profile-categories.json").read_text())
    old = json.loads((ARCH_G2A / "evidence/profile-categories.json").read_text())["cases"]["27b/card185/optimized"]
    # build old/new category maps by key
    new_rows = {r["key"]: r for r in new["decode"]["rows"]}
    old_rows = {r["key"]: r for r in old["decode"]["rows"]}
    CATS = [
        ("q8_projection", "Q8_0 projections (incl. ssm_out)", ["projection_q8", "recurrent_output_projection"]),
        ("recurrent_gating", "Recurrent: gating/decay/sigmoid", ["recurrent_gating"]),
        ("projection_bf16_qkv", "BF16 Q/K/V projections", ["projection_bf16_qkv"]),
        ("recurrent_delta", "DeltaNet state update", ["recurrent_delta"]),
        ("recurrent_conv1d", "Conv1D + history commit", ["recurrent_conv1d"]),
        ("projection_bf16_output", "BF16 output projection", ["projection_bf16_output"]),
        ("attention_softmax", "Attention softmax (max/exp/norm)", ["attention_softmax"]),
        ("shared_rmsnorm", "Shared RMSNorm", ["shared_rmsnorm"]),
        ("shared_swiglu", "SwiGLU", ["shared_swiglu"]),
        ("projection_activation_quant", "Activation quantization", ["projection_activation_quant"]),
    ]
    def pick(rows, keys):
        return sum(rows[k]["gpu_ms_estimate"] for k in keys if k in rows)
    old_total = sum(r["gpu_ms_estimate"] for r in old["decode"]["rows"])
    new_total = sum(r["gpu_ms_estimate"] for r in new["decode"]["rows"])
    data = []
    for key, label, keys in CATS:
        om, nm = pick(old_rows, keys), pick(new_rows, keys)
        data.append((key, label, om, nm, 100.0 * om / old_total, 100.0 * nm / new_total))
    data.sort(key=lambda x: -x[3])
    W, H = 1750, 1020
    b = [f'<rect width="{W}" height="{H}" fill="#f8fafc"/>']
    b.append(f'<text x="{W/2}" y="32" text-anchor="middle" font-size="21" font-weight="700" fill="#0f172a">Chart D — Remaining 27B Decode Bottlenecks: Modeled Category Breakdown (card185, 47 decode steps)</text>')
    b.append(f'<text x="{W/2}" y="55" text-anchor="middle" font-size="11.2" fill="#475569">Modeled category GPU ms = isolated production kernel timings × measured KPROF dispatch counts; NOT hardware counters. Before = R003.G.2A optimized vsum profile model ({old_total:.0f} ms); After = R003.G.2B q8opt profile model ({new_total:.0f} ms) using fast-state paired Q8 timings + optimized vsum schedule. Measured GPU active in new profile run was {new["decode"]["measured_gpu_active_ms"]:.0f} ms under shared-host contention (profile subtraction valid; see PERFORMANCE-ANALYSIS.md).</text>')
    x0, y0, pw = 420, 250, 1150
    row_h = 64
    # scale
    mx = max(max(d[2], d[3]) for d in data) * 1.12
    bar_max = 560
    def xof(v): return x0 + (v / mx) * bar_max
    for tick in range(0, int(mx) + 1, 500):
        xx = xof(tick)
        b.append(f'<line x1="{xx:.1f}" y1="{y0-20}" x2="{xx:.1f}" y2="{y0+row_h*len(data)-12}" stroke="#e2e8f0"/>')
        b.append(f'<text x="{xx:.1f}" y="{y0+row_h*len(data)+4}" text-anchor="middle" font-size="9.5" fill="#64748b">{tick}</text>')
    b.append(f'<text x="{x0+bar_max/2:.1f}" y="{y0+row_h*len(data)+24}" text-anchor="middle" font-size="11" fill="#475569">Modeled decode GPU ms (47 steps)</text>')
    for i, (key, label, om, nm, opct, npct) in enumerate(data):
        yy = y0 + i * row_h
        b.append(f'<text x="{x0-16}" y="{yy+18}" text-anchor="end" font-size="11.5" font-weight="600" fill="#0f172a">{esc(label)}</text>')
        # old bar thin top, new bar thicker below
        b.append(f'<rect x="{x0}" y="{yy+4}" width="{max(xof(om)-x0,1):.1f}" height="15" fill="#94a3b8"/>')
        b.append(f'<rect x="{x0}" y="{yy+24}" width="{max(xof(nm)-x0,1):.1f}" height="26" fill="#16a34a"/>')
        b.append(f'<text x="{xof(om)+5:.1f}" y="{yy+15}" font-size="9" fill="#475569">before {om:.1f} ms ({opct:.1f}%)</text>')
        b.append(f'<text x="{xof(nm)+5:.1f}" y="{yy+34}" font-size="9.5" font-weight="700" fill="#0f172a">after {nm:.1f} ms ({npct:.1f}%)</text>')
        if key == "q8_projection":
            b.append(f'<text x="{xof(nm)+190:.1f}" y="{yy+34}" font-size="9.5" font-weight="700" fill="#15803d">−{om-nm:.1f} ms (−{(1-nm/om)*100:.1f}%)</text>')
    # legend
    b.append(f'<rect x="{x0}" y="115" width="14" height="11" fill="#94a3b8"/><text x="{x0+20}" y="125" font-size="10.5" fill="#334155">before (R003.G.2A model)</text>')
    b.append(f'<rect x="{x0+240}" y="115" width="14" height="11" fill="#16a34a"/><text x="{x0+260}" y="125" font-size="10.5" fill="#334155">after q8opt (R003.G.2B model)</text>')
    b.append(f'<text x="{W/2}" y="{H-52}" text-anchor="middle" font-size="10.5" fill="#475569">Q8 projection share reduced from 39.5% to 38.6% modeled; recurrent gating (17.2%) and BF16 Q/K/V (15.6%) now are the #2/#3 remaining categories; Q8 remains #1 in modeled GPU time despite the measured 4–7% kernel gains.</text>')
    b.append(f'<text x="{W/2}" y="{H-32}" text-anchor="middle" font-size="10.5" fill="#475569">Actual measured Q8 isolated gains: 27B B=1 weighted 309.6→322.1 GB/s (+4.0%); B=32 large shapes +4.0–6.6%; profile run host state differed from fast-state isolated timings — see PERFORMANCE-ANALYSIS.md.</text>')
    b.append(f'<text x="{W/2}" y="{H-12}" text-anchor="middle" font-size="10" fill="#475569">Charts distinguish modeled category times from measured GPU active and isolated kernel measurements; blocking waits excluded from GPU active.</text>')
    write_svg("chart-d-remaining-bottlenecks", W, H, b)


def main() -> int:
    EV.mkdir(parents=True, exist_ok=True)
    chart_a()
    chart_b()
    chart_c()
    chart_d()
    print("charts written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
