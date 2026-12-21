#!/usr/bin/env python3
"""Generate shareable 3-panel SVG + PNG FORTHBrain performance progression chart."""
from __future__ import annotations
import json
from pathlib import Path
import subprocess

EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"
SVG_PATH = EVIDENCE / "forthbrain-performance-progression.svg"
PNG_PATH = EVIDENCE / "forthbrain-performance-progression.png"


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def draw_grouped_bars(lines: list[str], x0: float, y0: float, w: float, h: float,
                      title: str, unit: str, groups: list[str],
                      series: list[tuple[str, str, list[float], bool]],
                      max_val: float, note: str = "") -> None:
    lines.append(f'<text x="{x0 + w/2:.1f}" y="{y0 - 20:.1f}" text-anchor="middle" font-size="13" font-weight="650" fill="#0f172a">{esc(title)}</text>')
    ticks = 5
    for i in range(ticks + 1):
        val = max_val * i / ticks
        yy = y0 + h - (h * i / ticks)
        stroke = "#cbd5e1" if i == 0 else "#e2e8f0"
        lines.append(f'<line x1="{x0:.1f}" y1="{yy:.1f}" x2="{x0 + w:.1f}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="1"/>')
        lbl = f"{val:.1f}" if max_val <= 15 else f"{val:.0f}"
        lines.append(f'<text x="{x0 - 7:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" font-size="10" fill="#475569">{lbl}</text>')
    lines.append(f'<text x="{x0 - 36:.1f}" y="{y0 + h/2:.1f}" transform="rotate(-90 {x0 - 36:.1f} {y0 + h/2:.1f})" text-anchor="middle" font-size="10" fill="#475569">{esc(unit)}</text>')

    ng = len(groups)
    ns = len(series)
    gw = w / ng
    pad = gw * 0.08
    bw = (gw - 2 * pad) / ns
    for gi, gname in enumerate(groups):
        gx = x0 + gi * gw + pad
        for si, (sname, color, vals, dashed) in enumerate(series):
            val = vals[gi]
            bh = max(0.0, min(h, (val / max_val) * h))
            bx = gx + si * bw + 0.8
            by = y0 + h - bh
            if dashed:
                lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{max(2.0, bw - 1.6):.1f}" height="{bh:.1f}" rx="2" fill="{color}" fill-opacity="0.28" stroke="{color}" stroke-width="1.6" stroke-dasharray="4,2"/>')
            else:
                lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{max(2.0, bw - 1.6):.1f}" height="{bh:.1f}" rx="2" fill="{color}"/>')
            if max_val <= 15:
                vtxt = f"{val:.1f}" if ns >= 5 else f"{val:.2f}"
            else:
                vtxt = f"{val:.1f}"
            if val >= 100:
                vtxt = f"{val:.0f}"
            fs = 7.8 if ns >= 5 else 8.6
            lines.append(f'<text x="{bx + (bw - 1.6)/2:.1f}" y="{by - 4:.1f}" text-anchor="middle" font-size="{fs}" font-weight="600" fill="#1e293b">{vtxt}</text>')
        lines.append(f'<text x="{x0 + (gi + 0.5) * gw:.1f}" y="{y0 + h + 16:.1f}" text-anchor="middle" font-size="9.8" fill="#334155">{esc(gname)}</text>')
    if note:
        lines.append(f'<text x="{x0 + w/2:.1f}" y="{y0 + h + 34:.1f}" text-anchor="middle" font-size="8.8" fill="#64748b">{esc(note)}</text>')


def main() -> int:
    summ = json.loads((EVIDENCE / "performance-summary.json").read_text())
    t27 = summ["27b"]["table"]
    prof = summ.get("profile_27b", {})

    # Panel 1: Historical 011A CPU-only campaign (uncontended, Qwen3.8-27B, M3 Max)
    p1_groups = ["W3 55t\nPrefill", "CARD 185t\nPrefill", "W3 55t\nDecode", "CARD 185t\nDecode"]
    p1_groups = ["W3 Prefill", "CARD Prefill", "W3 Decode", "CARD Decode"]
    p1_fb_pre = [20.43, 19.25]
    p1_lc_pre = [10.82, 11.58]
    p1_fb_dec = [4.04, 4.00]
    p1_lc_dec = [2.73, 2.73]

    # Panel 2: 27B Prefill Progression (Hybrid Metal vs CPU; separate campaigns clearly labeled!)
    wls = ["w3_short", "card185", "long512"]
    wl_lbls = ["w3_short (55t)", "card185 (166t)", "long512 (547t)"]
    r003e_b1_pre = [10.25, 10.09, 9.65]  # Historical R003.E uncontended Metal b1 + R002 overlay
    fresh_cpu_pre = [t27[f"{w}:fb-cpu-r002"]["prefill_tps"]["median"] for w in wls]
    fresh_f1_pre = [t27[f"{w}:fb-metal-r002-b16-f1"]["prefill_tps"]["median"] for w in wls]
    fresh_b16_pre = [t27[f"{w}:fb-metal-r002-b16-opt"]["prefill_tps"]["median"] for w in wls]
    fresh_b32_pre = [t27[f"{w}:fb-metal-r002-b32-opt"]["prefill_tps"]["median"] for w in wls]

    # Panel 3: 27B Decode & Full-GPU llama.cpp Metal Context
    fresh_cpu_dec = [t27[f"{w}:fb-cpu-r002"]["decode_tps"]["median"] for w in wls]
    fresh_f1_dec = [t27[f"{w}:fb-metal-r002-b16-f1"]["decode_tps"]["median"] for w in wls]
    fresh_b16_dec = [t27[f"{w}:fb-metal-r002-b16-opt"]["decode_tps"]["median"] for w in wls]
    fresh_b32_dec = [t27[f"{w}:fb-metal-r002-b32-opt"]["decode_tps"]["median"] for w in wls]
    lc_metal_dec = [11.00, 11.07, 11.02]  # Historical R003.E full-GPU llama.cpp Metal

    p_f1 = prof.get("opt_f1_b16", {}).get("prefill_176tok", {}).get("gpu_exec_ms_per_tok", 0.0)
    p_b16 = prof.get("opt_b16", {}).get("prefill_176tok", {}).get("gpu_exec_ms_per_tok", 0.0)
    p_b32 = prof.get("opt_b32", {}).get("prefill_176tok", {}).get("gpu_exec_ms_per_tok", 0.0)
    d_b16 = prof.get("opt_b16", {}).get("decode_16steps", {}).get("effective_q8_gbps", 0.0)

    W, H = 1220, 560
    c_lc_cpu = "#94a3b8"
    c_fb_cpu = "#475569"
    c_r3e = "#f59e0b"
    c_f1 = "#3b82f6"
    c_b16 = "#0d9488"
    c_b32 = "#059669"
    c_lc_gpu = "#dc2626"

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Helvetica, Arial, sans-serif">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{W/2:.1f}" y="28" text-anchor="middle" font-size="18" font-weight="700" fill="#0f172a">FORTHBrain Qwen3.8-27B Performance Progression (Apple M3 Max, 128 GiB)</text>',
        f'<text x="{W/2:.1f}" y="47" text-anchor="middle" font-size="10.5" fill="#475569">Separate campaigns clearly labeled — Historical 011A (CPU, uncontended) | Historical R003.E (uncontended) | Fresh R003.F.2 (3-rep medians; OrbStack CPU contention active)</text>',
    ]

    # Legend row
    leg = [
        ("llama.cpp CPU (011A hist.)", c_lc_cpu, True),
        ("FORTHBrain CPU R002", c_fb_cpu, False),
        ("R003.E Metal b1 (hist.)", c_r3e, True),
        ("R003.F.1 Metal opt_f1 B=16", c_f1, False),
        ("R003.F.2 Tiled opt B=16", c_b16, False),
        ("R003.F.2 Tiled opt B=32", c_b32, False),
        ("llama.cpp Metal (R003.E hist.)", c_lc_gpu, True),
    ]
    lx = 32
    for lbl, col, dash in leg:
        if dash:
            lines.append(f'<rect x="{lx}" y="62" width="12" height="12" rx="2" fill="{col}" fill-opacity="0.28" stroke="{col}" stroke-width="1.5" stroke-dasharray="3,2"/>')
        else:
            lines.append(f'<rect x="{lx}" y="62" width="12" height="12" rx="2" fill="{col}"/>')
        lines.append(f'<text x="{lx + 16}" y="72" font-size="10" fill="#1e293b">{esc(lbl)}</text>')
        lx += len(lbl) * 5.7 + 34

    # Panel 1: 011A CPU-only historical (split nicely into prefill 0..26 and decode 0..5?)
    # Keep single clean prefill panel for 011A + small annotation for decode (4.04 vs 2.73)
    draw_grouped_bars(
        lines, 58, 122, 240, 320,
        "1. CPU-Only (011A Hist.)", "prefill tok/s",
        ["W3 (55t)", "CARD (185t)"],
        [
            ("llama.cpp CPU", c_lc_cpu, p1_lc_pre, True),
            ("FB CPU R002", c_fb_cpu, p1_fb_pre, False),
        ],
        26.0,
        note="Decode (011A): FB 4.04/4.00 vs lc 2.73/2.73 tok/s",
    )

    # Panel 2: 27B Prefill Progression (fresh R003.F.2 + R003.E historical b1)
    p2_max = max(max(fresh_b32_pre + fresh_b16_pre + fresh_cpu_pre + r003e_b1_pre) * 1.25, 22.0)
    draw_grouped_bars(
        lines, 362, 122, 430, 320,
        "2. 27B Hybrid Metal vs CPU Prefill", "prefill tok/s",
        wl_lbls,
        [
            ("R003.E b1*", c_r3e, r003e_b1_pre, True),
            ("CPU R002", c_fb_cpu, fresh_cpu_pre, False),
            ("opt_f1 B=16", c_f1, fresh_f1_pre, False),
            ("Tiled B=16", c_b16, fresh_b16_pre, False),
            ("Tiled B=32", c_b32, fresh_b32_pre, False),
        ],
        p2_max,
        note=f"176t Q8_0 GPU exec: {p_f1:.1f} → {p_b16:.1f} (B=16) / {p_b32:.1f} ms/tok (B=32)",
    )

    # Panel 3: 27B Decode & Full-GPU llama.cpp Metal Gap
    draw_grouped_bars(
        lines, 858, 122, 336, 320,
        "3. 27B Decode vs Full-GPU Context", "decode tok/s",
        wl_lbls,
        [
            ("CPU R002", c_fb_cpu, fresh_cpu_dec, False),
            ("opt_f1 B=16", c_f1, fresh_f1_dec, False),
            ("Tiled B=16", c_b16, fresh_b16_dec, False),
            ("Tiled B=32", c_b32, fresh_b32_dec, False),
            ("lc Metal*", c_lc_gpu, lc_metal_dec, True),
        ],
        13.5,
        note=f"B=1 Q8_0 decode BW: {d_b16:.1f} GB/s | lc Metal prefill*: 110 / 142 / 184 tok/s",
    )

    # Footer disclosures
    lines.append(f'<text x="{W/2:.1f}" y="502" text-anchor="middle" font-size="9.6" fill="#475569">*Historical dashed bars are from separate uncontended campaigns (011A CPU-only: best measured threads 12 vs 16 prefill / 10 vs 12 decode; R003.E: full-GPU llama.cpp Metal 110.4 / 141.7 / 184.1 prefill tok/s &amp; 11.0 tok/s decode).</text>')
    lines.append(f'<text x="{W/2:.1f}" y="519" text-anchor="middle" font-size="9.4" fill="#64748b">Fresh R003.F.2 solid bars: identical R003.E token IDs, ctx=4096, greedy, max_new=48, 3 rotated reps (contended by unrelated OrbStack Helper CPU load; affects CPU R002 more than Metal GPU). 244/244 byte-identical logits + B=1..32 qualified.</text>')
    lines.append(f'<text x="{W/2:.1f}" y="536" text-anchor="middle" font-size="9.2" fill="#94a3b8">Hybrid Metal covers 448 Q8_0 projections (24.62 GB); 49 BF16 projections (4.89 GB), attention, DeltaNet, norms &amp; 240 waits/tok (decode) remain CPU/sync-bound. R003.F.1 uncontended snapshot: 5.05 tok/s decode / 10.98 tok/s prefill.</text>')
    lines.append("</svg>\n")

    SVG_PATH.write_text("\n".join(lines))
    print(f"Wrote {SVG_PATH}")

    tmp_dir = EXP.parents[1] / "build/tmp/r003f2"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    sq_svg = tmp_dir / "r003f2-chart-sq.svg"
    inner = "\n".join(lines[1:-1])
    sq_svg.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1260" height="1260" viewBox="0 0 1260 1260" '
        f'font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Helvetica, Arial, sans-serif">'
        f'<rect width="1260" height="1260" fill="#ffffff"/>'
        f'<g transform="translate(20, 350)">{inner}</g></svg>\n'
    )
    try:
        subprocess.run(
            ["qlmanage", "-t", "-s", "1800", "-o", str(EVIDENCE), str(sq_svg)],
            check=True, capture_output=True, text=True, timeout=30,
        )
        ql_out = EVIDENCE / f"{sq_svg.name}.png"
        if ql_out.exists():
            subprocess.run(
                ["magick", str(ql_out), "-fuzz", "1%", "-trim", "+repage", "-bordercolor", "white", "-border", "24x20", str(PNG_PATH)],
                check=True, capture_output=True, text=True, timeout=30,
            )
            ql_out.unlink()
        sq_svg.unlink(missing_ok=True)
        print(f"Wrote {PNG_PATH}")
    except Exception as e:
        print(f"PNG conversion warning: {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
