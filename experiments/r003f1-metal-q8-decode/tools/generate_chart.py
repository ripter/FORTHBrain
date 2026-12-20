#!/usr/bin/env python3
"""Generate shareable SVG + PNG CPU vs Metal performance chart from R003.F.1 raw-derived summary."""
from __future__ import annotations
import json
from pathlib import Path
import subprocess

EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"
SVG_PATH = EVIDENCE / "cpu-metal-performance-chart.svg"
PNG_PATH = EVIDENCE / "cpu-metal-performance-chart.png"


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def draw_grouped_bars(lines: list[str], x0: float, y0: float, w: float, h: float,
                      title: str, unit: str, groups: list[str],
                      series: list[tuple[str, str, list[float]]],
                      max_val: float) -> None:
    lines.append(f'<text x="{x0 + w/2:.1f}" y="{y0 - 18:.1f}" text-anchor="middle" font-size="14" font-weight="600" fill="#18202c">{esc(title)}</text>')
    # Frame & grid
    ticks = 5
    for i in range(ticks + 1):
        val = max_val * i / ticks
        yy = y0 + h - (h * i / ticks)
        stroke = "#cbd5e1" if i == 0 else "#e2e8f0"
        lines.append(f'<line x1="{x0:.1f}" y1="{yy:.1f}" x2="{x0 + w:.1f}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="1"/>')
        lbl = f"{val:.1f}" if max_val < 15 else f"{val:.0f}"
        lines.append(f'<text x="{x0 - 8:.1f}" y="{yy + 4:.1f}" text-anchor="end" font-size="10.5" fill="#475569">{lbl}</text>')
    lines.append(f'<text x="{x0 - 38:.1f}" y="{y0 + h/2:.1f}" transform="rotate(-90 {x0 - 38:.1f} {y0 + h/2:.1f})" text-anchor="middle" font-size="10.5" fill="#475569">{esc(unit)}</text>')

    ng = len(groups)
    ns = len(series)
    gw = w / ng
    pad = gw * 0.16
    bw = (gw - 2 * pad) / ns

    for gi, gname in enumerate(groups):
        gx = x0 + gi * gw + pad
        for si, (sname, color, vals) in enumerate(series):
            val = vals[gi]
            bh = max(0.0, (val / max_val) * h)
            bx = gx + si * bw + 1.5
            by = y0 + h - bh
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{max(2.0, bw - 3.0):.1f}" height="{bh:.1f}" rx="2.5" fill="{color}"/>')
            vtxt = f"{val:.2f}" if max_val < 15 else (f"{val:.1f}" if max_val < 100 else f"{val:.0f}")
            lines.append(f'<text x="{bx + (bw - 3.0)/2:.1f}" y="{by - 4:.1f}" text-anchor="middle" font-size="9.2" font-weight="600" fill="#1e293b">{vtxt}</text>')
        lines.append(f'<text x="{x0 + (gi + 0.5) * gw:.1f}" y="{y0 + h + 17:.1f}" text-anchor="middle" font-size="10.5" fill="#334155">{esc(gname)}</text>')


def main() -> int:
    summ = json.loads((EVIDENCE / "performance-summary.json").read_text())
    t27 = summ["27b"]["table"]
    prof = summ.get("profile_27b", {})
    wls = ["w3_short", "card185", "long512"]
    wl_labels = ["w3_short (55t)", "card185 (166t)", "long512 (547t)"]

    cpu_dec = [t27[f"{w}:fb-cpu-r002"]["decode_tps"]["median"] for w in wls]
    b1_dec = [t27[f"{w}:fb-metal-r002-b16-b1"]["decode_tps"]["median"] for w in wls]
    opt_dec = [t27[f"{w}:fb-metal-r002-b16-opt"]["decode_tps"]["median"] for w in wls]

    cpu_pre = [t27[f"{w}:fb-cpu-r002"]["prefill_tps"]["median"] for w in wls]
    b1_pre = [t27[f"{w}:fb-metal-r002-b16-b1"]["prefill_tps"]["median"] for w in wls]
    opt_pre = [t27[f"{w}:fb-metal-r002-b16-opt"]["prefill_tps"]["median"] for w in wls]

    bw_b1 = prof.get("b1", {}).get("decode_16steps", {}).get("effective_q8_gbps", 0.0)
    bw_opt = prof.get("opt", {}).get("decode_16steps", {}).get("effective_q8_gbps", 0.0)
    exec_b1 = prof.get("b1", {}).get("decode_16steps", {}).get("gpu_exec_ms_per_tok", 0.0)
    exec_opt = prof.get("opt", {}).get("decode_16steps", {}).get("gpu_exec_ms_per_tok", 0.0)

    W, H = 1080, 500
    c_cpu = "#64748b"
    c_b1 = "#f59e0b"
    c_opt = "#0d9488"

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Helvetica, Arial, sans-serif">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{W/2:.1f}" y="30" text-anchor="middle" font-size="18" font-weight="700" fill="#0f172a">FORTHBrain R003.F.1 — Qwen3.8-27B Q8_0 Metal Decode Optimization (Apple M3 Max)</text>',
        f'<text x="{W/2:.1f}" y="49" text-anchor="middle" font-size="10.8" fill="#475569">Identical token IDs, ctx=4096, greedy, max_new=48, 3 rotated reps (Reps 1–2 under unrelated OrbStack CPU contention) | 232/232 byte-identical logits</text>',
    ]

    # Legend
    lx = 165
    for label, color in [
        ("FORTHBrain CPU R002 (nw=10, B=8)", c_cpu),
        ("Metal Incumbent b1 (nocopy, B=16)", c_b1),
        ("Metal Optimized opt (SIMD-group, B=16)", c_opt),
    ]:
        lines.append(f'<rect x="{lx}" y="63" width="13" height="13" rx="2" fill="{color}"/>')
        lines.append(f'<text x="{lx + 18}" y="74" font-size="11" fill="#1e293b">{esc(label)}</text>')
        lx += 245 if "CPU" in label else (245 if "Incumbent" in label else 260)

    # Panel 1: Decode tok/s
    d_max = max(max(cpu_dec + b1_dec + opt_dec) * 1.25, 6.0)
    draw_grouped_bars(
        lines, 65, 118, 370, 290,
        "Single-Token Decode Throughput (27B)", "tokens / second",
        wl_labels,
        [("CPU R002", c_cpu, cpu_dec), ("Metal b1", c_b1, b1_dec), ("Metal opt", c_opt, opt_dec)],
        d_max,
    )

    # Panel 2: Prefill tok/s
    p_max = max(max(cpu_pre + b1_pre + opt_pre) * 1.22, 20.0)
    draw_grouped_bars(
        lines, 495, 118, 330, 290,
        "Prompt Processing Throughput (27B)", "tokens / second",
        wl_labels,
        [("CPU R002", c_cpu, cpu_pre), ("Metal b1", c_b1, b1_pre), ("Metal opt", c_opt, opt_pre)],
        p_max,
    )

    # Panel 3: Effective Q8_0 Bandwidth (27B decode profile)
    if bw_b1 > 0 and bw_opt > 0:
        bw_max = max(bw_opt * 1.28, 360.0)
        draw_grouped_bars(
            lines, 885, 118, 160, 290,
            "Q8_0 Decode BW", "effective GB/s",
            ["27B 16-step"],
            [("Metal b1", c_b1, [bw_b1]), ("Metal opt", c_opt, [bw_opt])],
            bw_max,
        )
        lines.append(f'<text x="965" y="443" text-anchor="middle" font-size="9.8" fill="#475569">GPU exec: {exec_b1:.1f} → {exec_opt:.1f} ms/tok</text>')

    # Footer note
    lines.append(f'<text x="{W/2:.1f}" y="472" text-anchor="middle" font-size="9.8" fill="#64748b">Uncontended Rep 0 w3_short: opt 5.05 tok/s vs b1 3.86 vs CPU 4.01 (prefill 10.98 vs 10.23 vs 17.54). Profile 16-step Q8_0 exec: 139.9 → 80.0 ms/tok (176.0 → 308.0 GB/s).</text>')
    lines.append(f'<text x="{W/2:.1f}" y="487" text-anchor="middle" font-size="9.5" fill="#94a3b8">Hybrid Metal covers 448 Q8_0 projections (24.62 GB); 49 BF16 projections, attention, DeltaNet, and norms remain on CPU. Archived R003.E full-GPU llama.cpp Metal: ~11.0 tok/s decode / 110–184 tok/s prefill.</text>')
    lines.append("</svg>\n")

    SVG_PATH.write_text("\n".join(lines))
    print(f"Wrote {SVG_PATH}")
    # Wrap inside a square SVG viewBox for qlmanage (which otherwise crops wide SVGs),
    # then trim white padding cleanly via ImageMagick.
    tmp_dir = EXP.parents[1] / "build/tmp/r003f1"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    sq_svg = tmp_dir / "r003f1-chart-sq.svg"
    inner = "\n".join(lines[1:-1])
    sq_svg.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="1120" viewBox="0 0 1120 1120" '
        f'font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Helvetica, Arial, sans-serif">'
        f'<rect width="1120" height="1120" fill="#ffffff"/>'
        f'<g transform="translate(20, 310)">{inner}</g></svg>\n'
    )
    try:
        subprocess.run(
            ["qlmanage", "-t", "-s", "1600", "-o", str(EVIDENCE), str(sq_svg)],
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
