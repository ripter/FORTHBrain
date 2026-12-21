#!/usr/bin/env python3
"""R003.F.3B Milestone 7 — Generate 4 polished SVG + PNG charts in evidence/."""
from __future__ import annotations
import json
import subprocess
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"


def esc(s: str) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render_png(svg_path: Path, png_path: Path) -> None:
    import re
    txt = svg_path.read_text()
    m = re.search(r'width="(\d+)"\s+height="(\d+)"', txt)
    w, h = (int(m.group(1)), int(m.group(2))) if m else (1180, 520)
    # qlmanage thumbnails square canvases without clipping; pad height to w, render 2x, then crop with magick.
    tmp_svg = png_path.parent / f".tmp-{svg_path.name}"
    inner = re.sub(r'^<svg[^>]*>', '', txt, count=1)
    inner = re.sub(r'</svg>\s*$', '', inner)
    sq = f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{w}" viewBox="0 0 {w} {w}" font-family="Helvetica"><rect width="{w}" height="{w}" fill="#ffffff"/>{inner}</svg>\n'
    tmp_svg.write_text(sq)
    scale = 2
    size = w * scale
    try:
        p = subprocess.run(["qlmanage", "-t", "-s", str(size), "-o", str(png_path.parent), str(tmp_svg)], capture_output=True, text=True)
        gen = png_path.parent / f"{tmp_svg.name}.png"
        if p.returncode != 0 or not gen.exists():
            raise RuntimeError(f"qlmanage failed for {svg_path}: {p.stderr or p.stdout}")
        crop_h = h * scale
        cp = subprocess.run(["magick", str(gen), "-crop", f"{size}x{crop_h}+0+0", "+repage", str(png_path)], capture_output=True, text=True)
        gen.unlink(missing_ok=True)
        if cp.returncode != 0:
            raise RuntimeError(f"magick crop failed for {svg_path}: {cp.stderr}")
    finally:
        tmp_svg.unlink(missing_ok=True)
    print(f"Wrote {svg_path.name} and {png_path.name}")


def svg_wrap(W: int, H: int, title: str, subtitle: str, body: list[str], legend: list[tuple[str, str, bool]] | None = None) -> str:
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Helvetica">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{W/2:.1f}" y="28" text-anchor="middle" font-size="17" font-weight="700" fill="#0f172a">{esc(title)}</text>',
        f'<text x="{W/2:.1f}" y="47" text-anchor="middle" font-size="10.2" fill="#475569">{esc(subtitle)}</text>',
    ]
    if legend:
        x = 60.0
        y = 66.0
        for lbl, col, dashed in legend:
            if dashed:
                lines.append(f'<rect x="{x:.1f}" y="{y-9:.1f}" width="12" height="10" rx="2" fill="{col}" fill-opacity="0.28" stroke="{col}" stroke-width="1.5" stroke-dasharray="3,2"/>')
            else:
                lines.append(f'<rect x="{x:.1f}" y="{y-9:.1f}" width="12" height="10" rx="2" fill="{col}"/>')
            lines.append(f'<text x="{x+16:.1f}" y="{y:.1f}" font-size="10" fill="#1e293b">{esc(lbl)}</text>')
            x += max(125.0, len(lbl) * 6.1 + 30.0)
    lines.extend(body)
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def draw_grouped_bars(body: list[str], x0: float, y0: float, w: float, h: float,
                      title: str, unit: str, groups: list[str],
                      series: list[tuple[str, str, list[float], bool]],
                      max_val: float, note: str = "", fmt: str = "auto") -> None:
    body.append(f'<text x="{x0 + w/2:.1f}" y="{y0 - 16:.1f}" text-anchor="middle" font-size="12.5" font-weight="650" fill="#0f172a">{esc(title)}</text>')
    ticks = 5
    for i in range(ticks + 1):
        val = max_val * i / ticks
        yy = y0 + h - (h * i / ticks)
        stroke = "#94a3b8" if i == 0 else "#e2e8f0"
        body.append(f'<line x1="{x0:.1f}" y1="{yy:.1f}" x2="{x0 + w:.1f}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="1"/>')
        lbl = f"{val:.1f}" if max_val <= 15 else f"{val:.0f}"
        body.append(f'<text x="{x0 - 7:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" font-size="9.5" fill="#475569">{lbl}</text>')
    body.append(f'<text x="{x0 - 38:.1f}" y="{y0 + h/2:.1f}" transform="rotate(-90 {x0 - 38:.1f} {y0 + h/2:.1f})" text-anchor="middle" font-size="9.8" fill="#475569">{esc(unit)}</text>')
    ng = len(groups)
    ns = len(series)
    gw = w / ng
    pad = gw * 0.09
    bw = (gw - 2 * pad) / ns
    for gi, gname in enumerate(groups):
        gx = x0 + gi * gw + pad
        for si, (sname, color, vals, dashed) in enumerate(series):
            val = vals[gi]
            bh = max(0.0, min(h, (val / max_val) * h)) if max_val > 0 else 0.0
            bx = gx + si * bw + 0.8
            by = y0 + h - bh
            if dashed:
                body.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{max(2.0, bw - 1.6):.1f}" height="{bh:.1f}" rx="2" fill="{color}" fill-opacity="0.28" stroke="{color}" stroke-width="1.5" stroke-dasharray="4,2"/>')
            else:
                body.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{max(2.0, bw - 1.6):.1f}" height="{bh:.1f}" rx="2" fill="{color}"/>')
            if fmt == "auto":
                vtxt = f"{val:.2f}" if val < 15 else (f"{val:.1f}" if val < 100 else f"{val:.0f}")
            else:
                vtxt = fmt.format(val)
            fs = 7.6 if ns >= 5 else 8.4
            body.append(f'<text x="{bx + (bw - 1.6)/2:.1f}" y="{by - 3.5:.1f}" text-anchor="middle" font-size="{fs}" font-weight="600" fill="#1e293b">{vtxt}</text>')
        body.append(f'<text x="{x0 + (gi + 0.5) * gw:.1f}" y="{y0 + h + 15:.1f}" text-anchor="middle" font-size="9.5" fill="#334155">{esc(gname)}</text>')
    if note:
        body.append(f'<text x="{x0 + w/2:.1f}" y="{y0 + h + 32:.1f}" text-anchor="middle" font-size="8.6" fill="#64748b">{esc(note)}</text>')


def chart1_vs_llamacpp(summ: dict) -> None:
    t27 = summ["27b"]["table"]
    ll = summ.get("llamacpp", {}).get("27b", {})
    wls = ["w3_short", "card185", "long512"]
    lbls = ["w3_short (55t)", "card185 (166t)", "long512 (547t)"]
    c_cpu = "#475569"
    c_f2 = "#3b82f6"
    c_auto = "#059669"
    c_strict = "#0d9488"
    c_ll = "#dc2626"

    pf_series = [
        ("FB CPU R002", c_cpu, [t27[f"{w}:fb-cpu-r002"]["prefill_tps"]["median"] for w in wls], False),
        ("FB Metal F2 (bf16=off)", c_f2, [t27[f"{w}:fb-metal-f2-b32"]["prefill_tps"]["median"] for w in wls], False),
        ("FB Metal BF16 auto", c_auto, [t27[f"{w}:fb-metal-bf16-auto-b32"]["prefill_tps"]["median"] for w in wls], False),
        ("FB Metal BF16 strict", c_strict, [t27[f"{w}:fb-metal-bf16-strict-b32"]["prefill_tps"]["median"] for w in wls], False),
        ("llama.cpp Metal (fresh)", c_ll, [ll.get(w, {}).get("internal_prefill_tps_median", 0.0) for w in wls], True),
    ]
    dc_series = [
        ("FB CPU R002", c_cpu, [t27[f"{w}:fb-cpu-r002"]["decode_tps"]["median"] for w in wls], False),
        ("FB Metal F2 (bf16=off)", c_f2, [t27[f"{w}:fb-metal-f2-b32"]["decode_tps"]["median"] for w in wls], False),
        ("FB Metal BF16 auto", c_auto, [t27[f"{w}:fb-metal-bf16-auto-b32"]["decode_tps"]["median"] for w in wls], False),
        ("FB Metal BF16 strict", c_strict, [t27[f"{w}:fb-metal-bf16-strict-b32"]["decode_tps"]["median"] for w in wls], False),
        ("llama.cpp Metal (SSE 47-step)", c_ll, [ll.get(w, {}).get("sse_committed_decode_tps_median", 0.0) for w in wls], True),
    ]
    pf_max = max(max(s[2]) for s in pf_series) * 1.15
    dc_max = max(max(s[2]) for s in dc_series) * 1.18
    body = []
    draw_grouped_bars(body, 75, 118, 490, 310, "Prefill Throughput (Qwen3.8-27B)", "tokens / sec", lbls, pf_series, pf_max, "Same GGUF & raw token IDs; llama.cpp uses FP32/BF16 GPU-resident graph")
    draw_grouped_bars(body, 645, 118, 490, 310, "Committed Decode Throughput (47 steps)", "tokens / sec", lbls, dc_series, dc_max, "FORTHBrain uses strict TIER-FUSED2; llama.cpp SSE matched 47-step window")
    leg = [
        ("FB CPU R002", c_cpu, False),
        ("FB Metal F2 (bf16=off)", c_f2, False),
        ("FB Metal BF16 auto (default)", c_auto, False),
        ("FB Metal BF16 strict (all 49)", c_strict, False),
        ("llama.cpp Metal (fresh, dashed)", c_ll, True),
    ]
    svg = svg_wrap(1180, 500, "FORTHBrain CPU & Metal vs. Fresh llama.cpp Metal (Qwen3.8-27B)", "Apple M3 Max 128 GiB — 3-rep rotated sequential medians, quiet host (OrbStack stopped; 1 unrelated grep process disclosed)", body, leg)
    sp = EVIDENCE / "chart1-forthbrain-vs-llamacpp.svg"
    pp = EVIDENCE / "chart1-forthbrain-vs-llamacpp.png"
    sp.write_text(svg)
    render_png(sp, pp)


def chart2_progression(summ: dict) -> None:
    t27 = summ["27b"]["table"]
    hist = summ["historical_reference"]
    auto_w = t27["w3_short:fb-metal-bf16-auto-b32"]
    auto_c = t27["card185:fb-metal-bf16-auto-b32"]
    f2_w = t27["w3_short:fb-metal-f2-b32"]
    cpu_w = t27["w3_short:fb-cpu-r002"]

    stages = [
        "R003.E Init\n(hist.)",
        "R003.F.1 Opt\n(hist.)",
        "R003.F.2 Tiled\n(hist.)",
        "F.3B CPU\n(fresh)",
        "F.3B F2 off\n(fresh)",
        "F.3B Auto w3\n(fresh)",
        "F.3B Auto c185\n(fresh)",
    ]
    short_labels = ["R003.E (hist)", "R003.F.1 (hist)", "R003.F.2 (hist)", "CPU (fresh)", "F2 off (fresh)", "Auto w3 (fresh)", "Auto c185 (fresh)"]
    pf_vals = [
        hist["r003e_initial_metal"]["prefill_tps"],
        hist["r003f1_opt_metal"]["prefill_tps"],
        hist["r003f2_tiled_metal"]["prefill_tps"],
        cpu_w["prefill_tps"]["median"],
        f2_w["prefill_tps"]["median"],
        auto_w["prefill_tps"]["median"],
        auto_c["prefill_tps"]["median"],
    ]
    dc_vals = [
        hist["r003e_initial_metal"]["decode_tps"],
        hist["r003f1_opt_metal"]["decode_tps"],
        hist["r003f2_tiled_metal"]["decode_tps"],
        cpu_w["decode_tps"]["median"],
        f2_w["decode_tps"]["median"],
        auto_w["decode_tps"]["median"],
        auto_c["decode_tps"]["median"],
    ]
    body = []
    # Color bars by historical vs fresh
    def draw_stage_bars(x0, y0, w, h, title, unit, vals, max_v, note):
        body.append(f'<text x="{x0+w/2:.1f}" y="{y0-16:.1f}" text-anchor="middle" font-size="12.5" font-weight="650" fill="#0f172a">{esc(title)}</text>')
        for i in range(6):
            v = max_v * i / 5
            yy = y0 + h - h * i / 5
            body.append(f'<line x1="{x0:.1f}" y1="{yy:.1f}" x2="{x0+w:.1f}" y2="{yy:.1f}" stroke="{"#94a3b8" if i==0 else "#e2e8f0"}" stroke-width="1"/>')
            body.append(f'<text x="{x0-7:.1f}" y="{yy+3.5:.1f}" text-anchor="end" font-size="9.5" fill="#475569">{v:.1f}</text>')
        body.append(f'<text x="{x0-38:.1f}" y="{y0+h/2:.1f}" transform="rotate(-90 {x0-38:.1f} {y0+h/2:.1f})" text-anchor="middle" font-size="9.8" fill="#475569">{esc(unit)}</text>')
        gw = w / len(vals)
        bw = gw * 0.64
        colors = ["#f59e0b", "#f59e0b", "#f59e0b", "#475569", "#3b82f6", "#059669", "#059669"]
        dashed = [True, True, True, False, False, False, False]
        for i, v in enumerate(vals):
            bx = x0 + i * gw + (gw - bw) / 2
            bh = max(0.0, min(h, (v / max_v) * h))
            by = y0 + h - bh
            c = colors[i]
            if dashed[i]:
                body.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="{c}" fill-opacity="0.30" stroke="{c}" stroke-width="1.6" stroke-dasharray="4,2"/>')
            else:
                body.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="{c}"/>')
            body.append(f'<text x="{bx+bw/2:.1f}" y="{by-4:.1f}" text-anchor="middle" font-size="8.8" font-weight="650" fill="#1e293b">{v:.2f}</text>')
            body.append(f'<text x="{bx+bw/2:.1f}" y="{y0+h+14:.1f}" text-anchor="middle" font-size="8.3" fill="#334155">{esc(short_labels[i])}</text>')
        body.append(f'<text x="{x0+w/2:.1f}" y="{y0+h+32:.1f}" text-anchor="middle" font-size="8.6" fill="#64748b">{esc(note)}</text>')

    draw_stage_bars(70, 118, 500, 310, "Prefill Progression (tok/s)", "tokens / sec", pf_vals, max(pf_vals) * 1.18, "Dashed = historical separate campaigns; solid = fresh R003.F.3B 3-rep medians")
    draw_stage_bars(640, 118, 500, 310, "Decode Progression (tok/s)", "tokens / sec", dc_vals, max(dc_vals) * 1.20, "Target projection from R003.F.3A: ~5.46-5.56 decode tok/s")
    leg = [
        ("Historical Metal snapshot (R003.E/F.1/F.2)", "#f59e0b", True),
        ("Fresh CPU R002", "#475569", False),
        ("Fresh Metal F2 (bf16=off)", "#3b82f6", False),
        ("Fresh Metal BF16 auto (TIER-FUSED2)", "#059669", False),
    ]
    svg = svg_wrap(1180, 500, "FORTHBrain Metal Progression: R003.E through R003.F.3B (Qwen3.8-27B)", "Strict TIER-FUSED2 parity preserved throughout R003.F.3B production configurations", body, leg)
    sp = EVIDENCE / "chart2-metal-progression.svg"
    pp = EVIDENCE / "chart2-metal-progression.png"
    sp.write_text(svg)
    render_png(sp, pp)


def chart3_precision_tradeoffs() -> None:
    mb = json.loads((EVIDENCE / "microbench-bf16.json").read_text())["rows"]
    pq = json.loads((EVIDENCE / "projection-qual-summary.json").read_text())["by_kernel"]

    def pick(tensor, B, kernel):
        for r in mb:
            if r["tensor"] == tensor and r["B"] == B and r["kernel"] == kernel:
                return r["e2e_ms"]
        return 0.0

    k_out = [
        ("cpu_r002_nw10", "CPU R002\n(strict)", "#475569", False),
        ("bf16_a0_emu64_ref", "a0 ref\n(strict)", "#0d9488", False),
        ("bf16_a5_strict_s8_u32", "a5 u32\n(strict)", "#0d9488", False),
        ("bf16_a6_strict_dd_cert_s8", "a6 cert\n(strict*)", "#059669", False),
        ("bf16_b1_dd_tree_s8", "b1 dd\n(approx)", "#f59e0b", True),
        ("bf16_c1_f32_gemv_s32", "c1 f32\n(approx)", "#dc2626", True),
    ]
    k_q32 = [
        ("cpu_r002_nw10", "CPU R002\n(strict)", "#475569", False),
        ("bf16_a5_strict_s8_u32", "a5 u32\n(strict)", "#0d9488", False),
        ("bf16_a6_strict_dd_cert_s8_b4", "a6 b4\n(strict*)", "#059669", False),
        ("bf16_b1_dd_tree_s8_b4", "b1 dd b4\n(approx)", "#f59e0b", True),
        ("bf16_c3_sgmm_f32", "c3 sgmm\n(approx)", "#dc2626", True),
        ("bf16_c2_f32_gemm_t8_r4_b4", "c2 gemm\n(approx)", "#dc2626", True),
    ]
    body = []

    def draw_lat_panel(x0, y0, w, h, title, items, tensor, B, max_v, note):
        body.append(f'<text x="{x0+w/2:.1f}" y="{y0-16:.1f}" text-anchor="middle" font-size="12.5" font-weight="650" fill="#0f172a">{esc(title)}</text>')
        for i in range(6):
            v = max_v * i / 5
            yy = y0 + h - h * i / 5
            body.append(f'<line x1="{x0:.1f}" y1="{yy:.1f}" x2="{x0+w:.1f}" y2="{yy:.1f}" stroke="{"#94a3b8" if i==0 else "#e2e8f0"}" stroke-width="1"/>')
            body.append(f'<text x="{x0-7:.1f}" y="{yy+3.5:.1f}" text-anchor="end" font-size="9.5" fill="#475569">{v:.0f}</text>')
        body.append(f'<text x="{x0-36:.1f}" y="{y0+h/2:.1f}" transform="rotate(-90 {x0-36:.1f} {y0+h/2:.1f})" text-anchor="middle" font-size="9.8" fill="#475569">E2E Latency (ms, lower is better)</text>')
        gw = w / len(items)
        bw = gw * 0.62
        for i, (kern, lbl, col, dashed) in enumerate(items):
            val = pick(tensor, B, kern)
            bx = x0 + i * gw + (gw - bw) / 2
            bh = max(0.0, min(h, (val / max_v) * h))
            by = y0 + h - bh
            if dashed:
                body.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="{col}" fill-opacity="0.28" stroke="{col}" stroke-width="1.5" stroke-dasharray="4,2"/>')
            else:
                body.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="{col}"/>')
            body.append(f'<text x="{bx+bw/2:.1f}" y="{by-4:.1f}" text-anchor="middle" font-size="8.6" font-weight="650" fill="#1e293b">{val:.1f}</text>')
            qtxt = "exact"
            if kern in pq:
                info = pq[kern]
                qtxt = "exact" if info["diff_elems"] == 0 else f'{info["exact_rows"]}/{info["rows"]}'
            for li, ln in enumerate(lbl.split("\n")):
                body.append(f'<text x="{bx+bw/2:.1f}" y="{y0+h+14+li*10:.1f}" text-anchor="middle" font-size="8.1" fill="#334155">{esc(ln)}</text>')
            body.append(f'<text x="{bx+bw/2:.1f}" y="{y0+h+36:.1f}" text-anchor="middle" font-size="7.8" fill="{"#059669" if qtxt=="exact" else "#b91c1c"}">{esc(qtxt)}</text>')
        body.append(f'<text x="{x0+w/2:.1f}" y="{y0+h+52:.1f}" text-anchor="middle" font-size="8.5" fill="#64748b">{esc(note)}</text>')

    draw_lat_panel(72, 118, 490, 290, "output.weight (248,320 x 5,120, B=1)", k_out, "output.weight", 1, 86.0, "Strict a6 (9.6 ms) is 2.15x faster than CPU & 1.41x vs FP32 ceiling")
    draw_lat_panel(642, 118, 490, 290, "attn_q (12,288 x 5,120, B=32)", k_q32, "blk.3.attn_q.weight", 32, 102.0, "Unqualified c2/c3 hit 1.39-1.48 ms (9.3-9.9x faster than strict a6_b4)")
    leg = [
        ("CPU R002 incumbent (strict)", "#475569", False),
        ("Track A pure-int strict", "#0d9488", False),
        ("Track A Certified-EFT strict (default*)", "#059669", False),
        ("Track B DD (unqualified research)", "#f59e0b", True),
        ("Track C FP32/SGMM (unqualified research)", "#dc2626", True),
    ]
    svg = svg_wrap(1180, 515, "Strict vs. Intermediate vs. Hardware-Native BF16 Tradeoffs (Qwen3.8-27B)", "Zero-copy mmap weights; green/red labels under bars show projection-qualification exact row counts (evidence/projection-qual-summary.json)", body, leg)
    sp = EVIDENCE / "chart3-bf16-precision-tradeoffs.svg"
    pp = EVIDENCE / "chart3-bf16-precision-tradeoffs.png"
    sp.write_text(svg)
    render_png(sp, pp)


def chart4_time_breakdown() -> None:
    pf = json.loads((EVIDENCE / "profile-27b-r003f3b.json").read_text())["rows"]
    # Pick prefill176 for off, auto, strict, dd_exp, f32_exp
    order = [("off", 1, "off\n(CPU BF16)"), ("auto", 1, "auto\n(default)"), ("output", 1, "output\nonly"), ("strict", 1, "strict\n(grp=1)"), ("strict", 0, "strict\n(grp=0)")]
    cats = [
        ("Q8_0 (GPU)", "#2563eb", lambda r: (r["q8_mv_us"] + r["q8_mm_us"]) / 1000.0),
        ("BF16 Out+QKV+MM", "#059669", lambda r: (r["bf16_out_us"] + r["bf16_qkv_us"] + r["bf16_mm_us"]) / 1000.0),
        ("DeltaNet+Conv", "#d97706", lambda r: (r["delta_us"] + r["conv_us"]) / 1000.0),
        ("Attn+RMS+Elem+Quant", "#7c3aed", lambda r: (r["attn_us"] + r["rms_us"] + r["silu_us"] + r["sigmul_us"] + r["add_us"] + r["quant_us"] + r["quant_b_us"]) / 1000.0),
        ("Other/Wait/Unacct", "#94a3b8", lambda r: max(0.0, (r["wall_us"] - (r["q8_mv_us"] + r["q8_mm_us"] + r["bf16_out_us"] + r["bf16_qkv_us"] + r["bf16_mm_us"] + r["delta_us"] + r["conv_us"] + r["attn_us"] + r["rms_us"] + r["silu_us"] + r["sigmul_us"] + r["add_us"] + r["quant_us"] + r["quant_b_us"])) / 1000.0)),
    ]

    def find_row(bf16, grp, label):
        for r in pf:
            if r["bf16"] == bf16 and r["grp"] == grp and r["label"] == label:
                return r
        return None

    body = []

    def draw_stacked(x0, y0, w, h, title, rows_spec, max_v, note):
        body.append(f'<text x="{x0+w/2:.1f}" y="{y0-16:.1f}" text-anchor="middle" font-size="12.5" font-weight="650" fill="#0f172a">{esc(title)}</text>')
        for i in range(6):
            v = max_v * i / 5
            yy = y0 + h - h * i / 5
            body.append(f'<line x1="{x0:.1f}" y1="{yy:.1f}" x2="{x0+w:.1f}" y2="{yy:.1f}" stroke="{"#94a3b8" if i==0 else "#e2e8f0"}" stroke-width="1"/>')
            body.append(f'<text x="{x0-7:.1f}" y="{yy+3.5:.1f}" text-anchor="end" font-size="9.5" fill="#475569">{v:.0f}</text>')
        body.append(f'<text x="{x0-42:.1f}" y="{y0+h/2:.1f}" transform="rotate(-90 {x0-42:.1f} {y0+h/2:.1f})" text-anchor="middle" font-size="9.8" fill="#475569">Wall Time (ms)</text>')
        gw = w / len(rows_spec)
        bw = gw * 0.58
        for gi, (lbl, r) in enumerate(rows_spec):
            if r is None:
                continue
            bx = x0 + gi * gw + (gw - bw) / 2
            cur_y = y0 + h
            tot = 0.0
            for cname, col, fn in cats:
                val = max(0.0, fn(r))
                bh = (val / max_v) * h if max_v > 0 else 0.0
                if bh > 0.3:
                    body.append(f'<rect x="{bx:.1f}" y="{cur_y - bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{col}"/>')
                cur_y -= bh
                tot += val
            body.append(f'<text x="{bx+bw/2:.1f}" y="{cur_y-4:.1f}" text-anchor="middle" font-size="8.6" font-weight="650" fill="#1e293b">{tot:.0f} ms</text>')
            for li, ln in enumerate(lbl.split("\n")):
                body.append(f'<text x="{bx+bw/2:.1f}" y="{y0+h+14+li*10:.1f}" text-anchor="middle" font-size="8.4" fill="#334155">{esc(ln)}</text>')
        body.append(f'<text x="{x0+w/2:.1f}" y="{y0+h+38:.1f}" text-anchor="middle" font-size="8.4" fill="#64748b">{esc(note)}</text>')

    pref_rows = [(lbl, find_row(b, g, "prefill176")) for b, g, lbl in order]
    max_pref = max((r["wall_us"] / 1000.0 for _, r in pref_rows if r), default=1000.0) * 1.15

    # Compute pure 16-step decode deltas: p16_plus_d16 - p16_only
    dec_rows = []
    for b, g, lbl in order:
        rp = find_row(b, g, "p16_only")
        rpd = find_row(b, g, "p16_plus_d16")
        if rp and rpd:
            diff = dict(rpd)
            for k in ("q8_mv_us", "q8_mm_us", "bf16_out_us", "bf16_qkv_us", "bf16_mm_us", "attn_us", "delta_us", "conv_us", "rms_us", "silu_us", "sigmul_us", "add_us", "quant_us", "quant_b_us"):
                diff[k] = max(0, rpd[k] - rp[k])
            dec_rows.append((lbl, diff))
    max_dec = max((r["wall_us"] / 1000.0 for _, r in dec_rows if r), default=1000.0) * 1.15

    draw_stacked(75, 118, 490, 300, "Prefill 176 Tokens (B=1 prof. wrap)", pref_rows, max_pref, "pf-install wraps op-matmul-q8_0 (B=1 fallback); includes wait inside bars")
    draw_stacked(645, 118, 490, 300, "Decode 16 Steps (delta p16_plus_d16 - p16_only)", dec_rows, max_dec, "Pure 16-step decode breakdown across strict BF16 modes")
    leg = [(c[0], c[1], False) for c in cats]
    svg = svg_wrap(1180, 505, "Remaining Time Breakdown: GPU Projections, BF16, CPU Ops & Wait (Qwen3.8-27B)", "Per-operation instrumentation from profile-27b-r003f3b.fs (evidence/profile-27b-r003f3b.json)", body, leg)
    sp = EVIDENCE / "chart4-time-breakdown.svg"
    pp = EVIDENCE / "chart4-time-breakdown.png"
    sp.write_text(svg)
    render_png(sp, pp)


def main() -> int:
    summ = json.loads((EVIDENCE / "performance-summary.json").read_text())
    chart1_vs_llamacpp(summ)
    chart2_progression(summ)
    chart3_precision_tradeoffs()
    if (EVIDENCE / "profile-27b-r003f3b.json").exists():
        chart4_time_breakdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
