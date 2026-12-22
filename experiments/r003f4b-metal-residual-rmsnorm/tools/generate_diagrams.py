#!/usr/bin/env python3
"""R003.F.4B — Generate 5 polished SVG + 2x PNG diagrams in evidence/ from archived raw JSON."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
EVID = EXP / "evidence"


def esc(s: str) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render_png(svg_path: Path, png_path: Path) -> None:
    txt = svg_path.read_text()
    m = re.search(r'width="(\d+)"\s+height="(\d+)"', txt)
    w, h = (int(m.group(1)), int(m.group(2))) if m else (1200, 560)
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
    try:
        p = subprocess.run(
            ["qlmanage", "-t", "-s", str(size), "-o", str(png_path.parent), str(tmp_svg)],
            capture_output=True, text=True,
        )
        gen = png_path.parent / f"{tmp_svg.name}.png"
        if p.returncode != 0 or not gen.exists():
            raise RuntimeError(f"qlmanage failed for {svg_path}: {p.stderr or p.stdout}")
        crop_w = w * scale
        crop_h = h * scale
        cp = subprocess.run(
            ["magick", str(gen), "-crop", f"{crop_w}x{crop_h}+0+0", "+repage", str(png_path)],
            capture_output=True, text=True,
        )
        gen.unlink(missing_ok=True)
        if cp.returncode != 0:
            raise RuntimeError(f"magick crop failed for {svg_path}: {cp.stderr}")
    finally:
        tmp_svg.unlink(missing_ok=True)
    print(f"Wrote {svg_path.name} and {png_path.name}")


def svg_wrap(W: int, H: int, title: str, subtitle: str, body: list[str]) -> str:
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Helvetica">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{W/2:.1f}" y="30" text-anchor="middle" font-size="18" font-weight="700" fill="#0f172a">{esc(title)}</text>',
        f'<text x="{W/2:.1f}" y="50" text-anchor="middle" font-size="11" fill="#475569">{esc(subtitle)}</text>',
        *body,
        '</svg>\n',
    ])


def box(x: float, y: float, w: float, h: float, fill: str, stroke: str,
        title: str, sub: str = "", title_color: str = "#0f172a",
        sub_color: str = "#334155", rx: int = 8, sw: float = 1.5, dash: str = "") -> str:
    da = f' stroke-dasharray="{dash}"' if dash else ""
    out = [f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{da}/>']
    if sub:
        out.append(f'<text x="{x+w/2:.1f}" y="{y+h/2-5:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="{title_color}">{esc(title)}</text>')
        out.append(f'<text x="{x+w/2:.1f}" y="{y+h/2+11:.1f}" text-anchor="middle" font-size="9.2" fill="{sub_color}">{esc(sub)}</text>')
    else:
        out.append(f'<text x="{x+w/2:.1f}" y="{y+h/2+4:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="{title_color}">{esc(title)}</text>')
    return "\n".join(out)


def arrow(x1: float, y1: float, x2: float, y2: float, color: str = "#334155",
          sw: float = 1.7, dash: str = "", marker: str = "arr") -> str:
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{sw}"{da} marker-end="url(#{marker})"/>'


def defs_arrows() -> str:
    return (
        '<defs>'
        '<marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#334155"/></marker>'
        '<marker id="arrRed" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#dc2626"/></marker>'
        '<marker id="arrGrn" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#059669"/></marker>'
        '<marker id="arrBlu" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#2563eb"/></marker>'
        '</defs>'
    )


def build_diagram1() -> None:
    """Diagram 1: Newly Connected GPU-Resident Operation Chains (R003.F.4B)."""
    W, H = 1220, 620
    b = [defs_arrows()]

    # Forth Control Plane
    b.append('<rect x="28" y="70" width="1164" height="82" rx="10" fill="#f0fdf4" stroke="#86efac"/>')
    b.append('<text x="46" y="90" font-size="11" font-weight="700" fill="#166534">FORTH CONTROL PLANE (gx-ctx 16-Slot Arena • RAW/WAR/WAW Barriers • 8 Selective Obs/Int Taps • Defer Fallback)</text>')
    b.append(box(46, 100, 220, 42, "#ffffff", "#16a34a", "op-layer-pre", "drains deferred x -> attn_norm + pre"))
    b.append(box(286, 100, 260, 42, "#ffffff", "#16a34a", "op-layer-post", "out_proj -> res1 -> norm -> FFN -> res2"))
    b.append(box(566, 100, 210, 42, "#ffffff", "#16a34a", "op-final-norm", "deferred x[B-1] -> output_norm"))
    b.append(box(796, 100, 195, 42, "#ffffff", "#16a34a", "op-final-logits", "output_norm -> output.weight"))
    b.append(box(1010, 100, 166, 42, "#ffffff", "#16a34a", "op-graph-flush", "safe drain to GX-IDLE"))

    # Connected GPU Command Buffer spanning Layer l post -> Layer l+1 pre
    b.append('<rect x="28" y="172" width="1164" height="238" rx="10" fill="#eff6ff" stroke="#3b82f6" stroke-width="2"/>')
    b.append('<text x="46" y="194" font-size="11.5" font-weight="700" fill="#1e3a8a">CONNECTED GPU-RESIDENT CHAIN — SINGLE MTLCommandBuffer ACROSS LAYER BOUNDARY (l -> l+1)</text>')
    b.append('<text x="46" y="210" font-size="9.5" fill="#1d4ed8">Zero host round-trip after attn_output, post_attention_norm, FFN, or layer residual_add_2! Only 1 wait per CPU Attention/DeltaNet island.</text>')

    # Row 1: Layer l post-attention + residual1 + post_norm + FFN + residual2
    y1 = 228
    b.append(box(46, y1, 118, 60, "#bfdbfe", "#1d4ed8", "attn/ssm_out", "Q8_0 -> OUT"))
    b.append(box(188, y1, 126, 60, "#dcfce7", "#15803d", "vec_add_exact", "X + OUT -> RES", "#14532d", "#166534"))
    b.append(box(338, y1, 134, 60, "#dcfce7", "#15803d", "rmsnorm_exact", "post_norm -> IN", "#14532d", "#166534"))
    b.append(box(496, y1, 130, 60, "#dbeafe", "#2563eb", "quant + up/gate", "Q8_0 -> UP, GATE"))
    b.append(box(650, y1, 126, 60, "#dbeafe", "#2563eb", "silu_mul + q8", "-> SWIGLU_Q8"))
    b.append(box(800, y1, 116, 60, "#bfdbfe", "#1d4ed8", "ffn_down", "Q8_0 -> OUT"))
    b.append(box(940, y1, 132, 60, "#dcfce7", "#15803d", "vec_add_exact", "RES + OUT -> X", "#14532d", "#166534"))
    b.append(box(1092, y1, 84, 60, "#fef9c3", "#ca8a04", "DEFER", "stay OPEN", "#854d0e", "#713f12", 8, 1.5, "4,2"))

    for x1, x2 in [(164, 188), (314, 338), (472, 496), (626, 650), (776, 800), (916, 940), (1072, 1092)]:
        b.append(arrow(x1, y1 + 30, x2, y1 + 30, "#1d4ed8", 1.8, "", "arrBlu"))

    # Tap pills on row 1
    for tx, lbl in [(176, "T1"), (326, "T2"), (484, "T3"), (638, "T0"), (928, "T4"), (1082, "T5")]:
        b.append(f'<circle cx="{tx}" cy="{y1+6}" r="9" fill="#fef08a" stroke="#ca8a04" stroke-width="1"/>')
        b.append(f'<text x="{tx}" y="{y1+9.5}" text-anchor="middle" font-size="7.5" font-weight="700" fill="#854d0e">{lbl}</text>')

    # Row 2: Layer l+1 pre-attention OR Final Head fused onto SAME open command buffer!
    y2 = 324
    b.append(box(46, y2, 174, 62, "#dcfce7", "#15803d", "Layer l+1: rmsnorm_exact", "attn_norm(X) -> NORM (T6)", "#14532d", "#166534"))
    b.append(box(248, y2, 198, 62, "#bfdbfe", "#1d4ed8", "quant_q8 + Pre-Projections", "qkv, gate, beta, alpha / Q,K,V"))
    b.append(box(474, y2, 152, 62, "#fee2e2", "#dc2626", "SYNC #1 (Only Wait)", "DL pre -> CPU Attn/Delta", "#991b1b", "#7f1d1d"))
    b.append(arrow(220, y2 + 31, 248, y2 + 31, "#1d4ed8", 1.8, "", "arrBlu"))
    b.append(arrow(446, y2 + 31, 474, y2 + 31, "#dc2626", 1.8, "", "arrRed"))
    # Connecting deferred arrow from Row 1 DEFER down to Row 2
    b.append('<path d="M 1134 288 L 1134 306 L 133 306 L 133 324" fill="none" stroke="#059669" stroke-width="2" stroke-dasharray="5,3" marker-end="url(#arrGrn)"/>')
    b.append('<text x="640" y="302" text-anchor="middle" font-size="9" font-weight="700" fill="#047857">Deferred GX-SLOT-X stays GPU-resident across layer boundary (0 waits, 0 host copies)</text>')

    # Final Head Box (right side of row 2)
    b.append('<rect x="656" y="314" width="520" height="82" rx="8" fill="#ffffff" stroke="#059669" stroke-width="1.6"/>')
    b.append('<text x="670" y="330" font-size="9.5" font-weight="700" fill="#065f46">AFTER FINAL LAYER (blk.63 on 27B): FUSED OUTPUT HEAD</text>')
    b.append(box(670, 338, 150, 48, "#dcfce7", "#15803d", "output_norm", "X[B-1] -> NORM (T7)", "#14532d", "#166534"))
    b.append(box(842, 338, 166, 48, "#bfdbfe", "#1d4ed8", "output.weight", "BF16 a6_cert -> LOGITS"))
    b.append(box(1030, 338, 132, 48, "#fee2e2", "#dc2626", "FINAL SYNC", "DL 248,320 logits", "#991b1b", "#7f1d1d"))
    b.append(arrow(820, 362, 842, 362, "#1d4ed8", 1.8, "", "arrBlu"))
    b.append(arrow(1008, 362, 1030, 362, "#dc2626", 1.8, "", "arrRed"))

    # CPU Island Strip
    b.append('<rect x="28" y="428" width="1164" height="96" rx="10" fill="#f8fafc" stroke="#94a3b8"/>')
    b.append('<text x="46" y="450" font-size="11" font-weight="700" fill="#334155">REMAINING CPU ISLANDS (Explicitly Out of Scope for R003.F.4B — Deferred to R003.F.4C+)</text>')
    b.append(box(46, 462, 260, 48, "#ffffff", "#64748b", "Linear Layers (48x 27B / 18x 0.8B)", "Depthwise Conv1D, L2, Gated DeltaNet"))
    b.append(box(326, 462, 260, 48, "#ffffff", "#64748b", "Full-Attn Layers (16x 27B / 6x 0.8B)", "Q/K Norm, RoPE, KV Cache, Causal GQA"))
    b.append(box(606, 462, 260, 48, "#ffffff", "#64748b", "Non-GPU Projections", "0.8B F16 FFN/ssm_out/head; 27B auto B=1 QKV"))
    b.append(box(886, 462, 288, 48, "#ffffff", "#64748b", "Host Sampler & Embedding", "Token embedding decode + final sampling"))

    # Footer
    b.append('<rect x="28" y="542" width="1164" height="58" rx="8" fill="#ecfdf5" stroke="#6ee7b7"/>')
    b.append('<text x="610" y="564" text-anchor="middle" font-size="11.5" font-weight="700" fill="#065f46">NEWLY GPU-RESIDENT IN R003.F.4B (Green): vec_add_f32_exact + rmsnorm_f32_exact + Deferred Cross-Layer Stream + Fused Output Head</text>')
    b.append('<text x="610" y="584" text-anchor="middle" font-size="10" fill="#047857">T0..T7 = 8 selective activation observation/intervention taps (+1 sync only on match, 0 diffs).  Green = new R003.F.4B strict kernels; Blue = R003.F.2/3B/4A kernels.</text>')

    svg = svg_wrap(W, H, "R003.F.4B Newly Connected GPU-Resident Operation Chains",
                   "Forth-scheduled cross-layer GPU execution preserving bit-exact parity, replaceable Defer ops, and 8 multi-tap research boundaries", b)
    s = EVID / "diagram1-connected-gpu-chains.svg"
    p = EVID / "diagram1-connected-gpu-chains.png"
    s.write_text(svg)
    render_png(s, p)


def build_diagram2(prof: dict) -> None:
    """Diagram 2: Blocking Waits Before and After Integration (g0 vs g1 vs g2)."""
    W, H = 1200, 560
    b = [defs_arrows()]
    p27a = prof["profiles"]
    groups = [
        ("27B BF16 Auto\n(decode / tok)",
         p27a["27b_auto_g0"]["decode16_net"]["waits_per_tok"],
         p27a["27b_auto_g1"]["decode16_net"]["waits_per_tok"],
         p27a["27b_auto_g2"]["decode16_net"]["waits_per_tok"]),
        ("27B BF16 Strict\n(decode / tok)",
         p27a["27b_strict_g0"]["decode16_net"]["waits_per_tok"],
         p27a["27b_strict_g1"]["decode16_net"]["waits_per_tok"],
         p27a["27b_strict_g2"]["decode16_net"]["waits_per_tok"]),
        ("27B Auto Prefill\n(per B=32 chunk)",
         round(p27a["27b_auto_g0"]["raw"]["prefill_prompt"]["sync_waits"] / 6.0, 1),
         round(p27a["27b_auto_g1"]["raw"]["prefill_prompt"]["sync_waits"] / 6.0, 1),
         round(p27a["27b_auto_g2"]["raw"]["prefill_prompt"]["sync_waits"] / 6.0, 1)),
        ("0.8B Auto\n(decode / tok)",
         p27a["08b_auto_g0"]["decode16_net"]["waits_per_tok"],
         p27a["08b_auto_g1"]["decode16_net"]["waits_per_tok"],
         p27a["08b_auto_g2"]["decode16_net"]["waits_per_tok"]),
    ]

    # Left chart: Blocking waits
    b.append('<rect x="30" y="72" width="700" height="404" rx="10" fill="#f8fafc" stroke="#cbd5e1"/>')
    b.append('<text x="50" y="96" font-size="12.5" font-weight="700" fill="#0f172a">A. Measured Blocking Host Waits per Token / Chunk</text>')
    max_v = 280.0
    y0, max_h = 398.0, 260.0
    for v in (0, 65, 130, 195, 260):
        yy = y0 - v / max_v * max_h
        b.append(f'<line x1="82" y1="{yy:.1f}" x2="710" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        b.append(f'<text x="74" y="{yy+3.5:.1f}" text-anchor="end" font-size="9.5" fill="#64748b">{v}</text>')
    # Irreducible floor dashed line at 65 for 27B
    y65 = y0 - 65.0 / max_v * max_h
    b.append(f'<line x1="82" y1="{y65:.1f}" x2="545" y2="{y65:.1f}" stroke="#059669" stroke-width="1.3" stroke-dasharray="5,3"/>')
    b.append(f'<text x="545" y="{y65-16:.1f}" text-anchor="end" font-size="8.5" font-weight="700" fill="#047857">27B Floor (65)</text>')

    colors = ["#94a3b8", "#3b82f6", "#059669"]
    gx0, gstep, bw = 104.0, 154.0, 34.0
    for gi, (lbl, v0, v1, v2) in enumerate(groups):
        xc = gx0 + gi * gstep
        for bi, val in enumerate((v0, v1, v2)):
            hh = val / max_v * max_h
            xx = xc + bi * (bw + 6)
            b.append(f'<rect x="{xx:.1f}" y="{y0-hh:.1f}" width="{bw:.1f}" height="{hh:.1f}" fill="{colors[bi]}" rx="3"/>')
            b.append(f'<text x="{xx+bw/2:.1f}" y="{y0-hh-6:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#0f172a">{val:.0f}</text>')
        pct = (1.0 - v2 / v1) * 100.0
        b.append(f'<text x="{xc+54:.1f}" y="{y0+16:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#1e293b">{esc(lbl.splitlines()[0])}</text>')
        b.append(f'<text x="{xc+54:.1f}" y="{y0+29:.1f}" text-anchor="middle" font-size="8.5" fill="#475569">{esc(lbl.splitlines()[1])}</text>')
        b.append(f'<text x="{xc+54:.1f}" y="{y0+43:.1f}" text-anchor="middle" font-size="9" font-weight="700" fill="#059669">-{pct:.1f}% vs 4A</text>')

    # Right chart: True Sync Overhead (ms, decode16_net)
    b.append('<rect x="750" y="72" width="420" height="404" rx="10" fill="#f8fafc" stroke="#cbd5e1"/>')
    b.append('<text x="770" y="96" font-size="12.5" font-weight="700" fill="#0f172a">B. True Sync Overhead (16 Decode Steps)</text>')
    sync_groups = [
        ("27B Auto",
         p27a["27b_auto_g0"]["decode16_net"]["c_true_sync_us"] / 1e3,
         p27a["27b_auto_g1"]["decode16_net"]["c_true_sync_us"] / 1e3,
         p27a["27b_auto_g2"]["decode16_net"]["c_true_sync_us"] / 1e3),
        ("27B Strict",
         p27a["27b_strict_g0"]["decode16_net"]["c_true_sync_us"] / 1e3,
         p27a["27b_strict_g1"]["decode16_net"]["c_true_sync_us"] / 1e3,
         p27a["27b_strict_g2"]["decode16_net"]["c_true_sync_us"] / 1e3),
        ("0.8B Auto",
         p27a["08b_auto_g0"]["decode16_net"]["c_true_sync_us"] / 1e3,
         p27a["08b_auto_g1"]["decode16_net"]["c_true_sync_us"] / 1e3,
         p27a["08b_auto_g2"]["decode16_net"]["c_true_sync_us"] / 1e3),
    ]
    max_s = 1000.0
    for v in (0, 250, 500, 750, 1000):
        yy = y0 - v / max_s * max_h
        b.append(f'<line x1="802" y1="{yy:.1f}" x2="1150" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        b.append(f'<text x="795" y="{yy+3.5:.1f}" text-anchor="end" font-size="9" fill="#64748b">{v}ms</text>')
    sx0, sstep, sbw = 820.0, 112.0, 26.0
    for gi, (lbl, v0, v1, v2) in enumerate(sync_groups):
        xc = sx0 + gi * sstep
        for bi, val in enumerate((v0, v1, v2)):
            hh = val / max_s * max_h
            xx = xc + bi * (sbw + 5)
            b.append(f'<rect x="{xx:.1f}" y="{y0-hh:.1f}" width="{sbw:.1f}" height="{hh:.1f}" fill="{colors[bi]}" rx="3"/>')
            b.append(f'<text x="{xx+sbw/2:.1f}" y="{y0-hh-5:.1f}" text-anchor="middle" font-size="8.5" font-weight="700" fill="#0f172a">{val:.0f}</text>')
        pct = (1.0 - v2 / v1) * 100.0
        b.append(f'<text x="{xc+42:.1f}" y="{y0+16:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#1e293b">{lbl}</text>')
        b.append(f'<text x="{xc+42:.1f}" y="{y0+31:.1f}" text-anchor="middle" font-size="9" font-weight="700" fill="#059669">-{pct:.1f}% vs 4A</text>')

    # Legend & footer
    b.append('<rect x="30" y="492" width="1140" height="50" rx="8" fill="#f1f5f9" stroke="#cbd5e1"/>')
    for idx, (col, txt) in enumerate([("#94a3b8", "R003.F.3B (graph=0, No Graph)"),
                                      ("#3b82f6", "R003.F.4A (graph=1, FFN Chain Only)"),
                                      ("#059669", "R003.F.4B (graph=2, Connected Residuals + RMSNorm)")]):
        lx = 60 + idx * 365
        b.append(f'<rect x="{lx}" y="510" width="14" height="14" fill="{col}" rx="3"/>')
        b.append(f'<text x="{lx+20}" y="521" font-size="10.5" font-weight="700" fill="#0f172a">{txt}</text>')

    svg = svg_wrap(W, H, "Blocking Host Waits & True Synchronization Overhead (g0 -> g1 -> g2)",
                   "Exact match to Milestone 1 wait predictions: 27B hits the 65-wait irreducible CPU-island floor (-112 auto / -128 strict vs R003.F.4A)", b)
    s = EVID / "diagram2-blocking-waits-reduction.svg"
    p = EVID / "diagram2-blocking-waits-reduction.png"
    s.write_text(svg)
    render_png(s, p)


def build_diagram3(prof: dict) -> None:
    """Diagram 3: Intermediate Buffer Transfer Reduction (Uploads & Downloads)."""
    W, H = 1200, 540
    b = [defs_arrows()]
    p = prof["profiles"]

    panels = [
        ("A. 27B Auto — Decode (16 Tokens, MB)", 30, 560, 280.0, [
            ("Downloads", p["27b_auto_g0"]["decode16_net"]["c_dl_b"]/1e6,
             p["27b_auto_g1"]["decode16_net"]["c_dl_b"]/1e6,
             p["27b_auto_g2"]["decode16_net"]["c_dl_b"]/1e6),
            ("Uploads", p["27b_auto_g0"]["decode16_net"]["c_ul_b"]/1e6,
             p["27b_auto_g1"]["decode16_net"]["c_ul_b"]/1e6,
             p["27b_auto_g2"]["decode16_net"]["c_ul_b"]/1e6),
        ]),
        ("B. 27B Auto — Prefill (card185 166 Tokens, MB)", 610, 560, 2700.0, [
            ("Downloads", p["27b_auto_g0"]["raw"]["prefill_prompt"]["c_dl_b"]/1e6,
             p["27b_auto_g1"]["raw"]["prefill_prompt"]["c_dl_b"]/1e6,
             p["27b_auto_g2"]["raw"]["prefill_prompt"]["c_dl_b"]/1e6),
            ("Uploads", p["27b_auto_g0"]["raw"]["prefill_prompt"]["c_ul_b"]/1e6,
             p["27b_auto_g1"]["raw"]["prefill_prompt"]["c_ul_b"]/1e6,
             p["27b_auto_g2"]["raw"]["prefill_prompt"]["c_ul_b"]/1e6),
        ]),
    ]
    colors = ["#94a3b8", "#3b82f6", "#059669"]
    y0, max_h = 392.0, 255.0

    for title, px, pw, maxv, series in panels:
        b.append(f'<rect x="{px}" y="72" width="{pw}" height="390" rx="10" fill="#f8fafc" stroke="#cbd5e1"/>')
        b.append(f'<text x="{px+20}" y="96" font-size="12.5" font-weight="700" fill="#0f172a">{esc(title)}</text>')
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            v = maxv * frac
            yy = y0 - frac * max_h
            b.append(f'<line x1="{px+58}" y1="{yy:.1f}" x2="{px+pw-20}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
            b.append(f'<text x="{px+52}" y="{yy+3.5:.1f}" text-anchor="end" font-size="9" fill="#64748b">{v:.0f}</text>')
        for si, (lbl, v0, v1, v2) in enumerate(series):
            xc = px + 98 + si * 235
            bw = 46.0
            for bi, val in enumerate((v0, v1, v2)):
                hh = val / maxv * max_h
                xx = xc + bi * (bw + 10)
                b.append(f'<rect x="{xx:.1f}" y="{y0-hh:.1f}" width="{bw:.1f}" height="{hh:.1f}" fill="{colors[bi]}" rx="3"/>')
                b.append(f'<text x="{xx+bw/2:.1f}" y="{y0-hh-6:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#0f172a">{val:.1f}</text>')
            p4a = (1.0 - v2 / v1) * 100.0
            p3b = (1.0 - v2 / v0) * 100.0
            b.append(f'<text x="{xc+79:.1f}" y="{y0+18:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1e293b">{lbl}</text>')
            b.append(f'<text x="{xc+79:.1f}" y="{y0+34:.1f}" text-anchor="middle" font-size="9" font-weight="700" fill="#059669">-{p4a:.1f}% vs 4A  |  -{p3b:.1f}% vs 3B</text>')

    b.append('<rect x="30" y="478" width="1140" height="46" rx="8" fill="#f1f5f9" stroke="#cbd5e1"/>')
    for idx, (col, txt) in enumerate([("#94a3b8", "R003.F.3B (graph=0)"),
                                      ("#3b82f6", "R003.F.4A (graph=1, 8.76 MB arena)"),
                                      ("#059669", "R003.F.4B (graph=2, 15.04 MB arena, 0 copy weight bytes)")]):
        lx = 60 + idx * 365
        b.append(f'<rect x="{lx}" y="494" width="14" height="14" fill="{col}" rx="3"/>')
        b.append(f'<text x="{lx+20}" y="505" font-size="10.5" font-weight="700" fill="#0f172a">{txt}</text>')

    svg = svg_wrap(W, H, "Intermediate Host <-> GPU Buffer Transfer Reduction (Qwen3.8-27B)",
                   "Keeping residuals, RMSNorm, pre-projections, and final output_norm GPU-resident cuts downloads by 71–72% vs R003.F.3B (34–35% vs R003.F.4A)", b)
    s = EVID / "diagram3-transfer-reduction.svg"
    p_out = EVID / "diagram3-transfer-reduction.png"
    s.write_text(svg)
    render_png(s, p_out)


def build_diagram4(perf: dict) -> None:
    """Diagram 4: Updated Prompt-Processing and Generation Performance (27B & 0.8B)."""
    W, H = 1220, 600
    b = [defs_arrows()]
    m27 = perf["models"]["27b"]
    m08 = perf["models"]["08b"]
    wls_27 = [("w3_short", "55t"), ("card185", "166t"), ("long512", "547t"), ("long1200", "1,352t")]
    engs = [("cpu_r002", "CPU R002", "#64748b"),
            ("metal_auto_g0", "Metal g0 (3B)", "#94a3b8"),
            ("metal_auto_g1", "Metal g1 (4A)", "#3b82f6"),
            ("metal_auto_g2", "Metal g2 (4B)", "#059669")]

    # Panel A: 27B Decode tok/s
    y0, max_h = 372.0, 235.0
    b.append('<rect x="28" y="72" width="572" height="390" rx="10" fill="#f8fafc" stroke="#cbd5e1"/>')
    b.append('<text x="48" y="96" font-size="12.5" font-weight="700" fill="#0f172a">A. Qwen3.8-27B Decode Throughput (tok/s, Median)</text>')
    max_dc = 7.0
    for v in (0, 2, 4, 6):
        yy = y0 - v / max_dc * max_h
        b.append(f'<line x1="72" y1="{yy:.1f}" x2="582" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        b.append(f'<text x="66" y="{yy+3.5:.1f}" text-anchor="end" font-size="9" fill="#64748b">{v}</text>')
    for wi, (wk, wlbl) in enumerate(wls_27):
        xc = 88 + wi * 124
        bw = 23.0
        vals = [m27[wk][ek]["decode_tps_median"] for ek, _, _ in engs]
        for bi, (val, (_, _, col)) in enumerate(zip(vals, engs)):
            hh = val / max_dc * max_h
            xx = xc + bi * (bw + 4)
            b.append(f'<rect x="{xx:.1f}" y="{y0-hh:.1f}" width="{bw:.1f}" height="{hh:.1f}" fill="{col}" rx="2"/>')
            b.append(f'<text x="{xx+bw/2:.1f}" y="{y0-hh-4:.1f}" text-anchor="middle" font-size="7.8" font-weight="700" fill="#0f172a">{val:.2f}</text>')
        gain = (vals[3] / vals[2] - 1.0) * 100.0
        b.append(f'<text x="{xc+52:.1f}" y="{y0+16:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#1e293b">{wlbl}</text>')
        b.append(f'<text x="{xc+52:.1f}" y="{y0+30:.1f}" text-anchor="middle" font-size="8.5" font-weight="700" fill="#059669">{gain:+.1f}% vs 4A</text>')

    # Panel B: 27B Prefill tok/s
    b.append('<rect x="620" y="72" width="572" height="390" rx="10" fill="#f8fafc" stroke="#cbd5e1"/>')
    b.append('<text x="640" y="96" font-size="12.5" font-weight="700" fill="#0f172a">B. Qwen3.8-27B Prefill Throughput (tok/s, Median, B=32)</text>')
    max_pf = 30.0
    for v in (0, 10, 20, 30):
        yy = y0 - v / max_pf * max_h
        b.append(f'<line x1="664" y1="{yy:.1f}" x2="1174" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        b.append(f'<text x="658" y="{yy+3.5:.1f}" text-anchor="end" font-size="9" fill="#64748b">{v}</text>')
    for wi, (wk, wlbl) in enumerate(wls_27):
        xc = 680 + wi * 124
        bw = 23.0
        vals = [m27[wk][ek]["prefill_tps_median"] for ek, _, _ in engs]
        for bi, (val, (_, _, col)) in enumerate(zip(vals, engs)):
            hh = val / max_pf * max_h
            xx = xc + bi * (bw + 4)
            b.append(f'<rect x="{xx:.1f}" y="{y0-hh:.1f}" width="{bw:.1f}" height="{hh:.1f}" fill="{col}" rx="2"/>')
            b.append(f'<text x="{xx+bw/2:.1f}" y="{y0-hh-4:.1f}" text-anchor="middle" font-size="7.8" font-weight="700" fill="#0f172a">{val:.1f}</text>')
        diff = (vals[3] / vals[2] - 1.0) * 100.0
        col_d = "#059669" if diff >= 0 else "#b45309"
        b.append(f'<text x="{xc+52:.1f}" y="{y0+16:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#1e293b">{wlbl}</text>')
        b.append(f'<text x="{xc+52:.1f}" y="{y0+30:.1f}" text-anchor="middle" font-size="8.5" font-weight="700" fill="{col_d}">{diff:+.1f}% vs 4A</text>')

    # 0.8B summary strip
    s08_w = m08["w3_short"]
    s08_c = m08["card185"]
    s08_l = m08["long512"]
    b.append('<rect x="28" y="478" width="1164" height="44" rx="8" fill="#ecfdf5" stroke="#6ee7b7"/>')
    b.append(
        f'<text x="610" y="504" text-anchor="middle" font-size="10.5" font-weight="700" fill="#065f46">'
        f'Qwen3.5-0.8B Metal Decode (g0 -> g1 -> g2):  '
        f'55t: {s08_w["metal_auto_g0"]["decode_tps_median"]:.2f} -> {s08_w["metal_auto_g1"]["decode_tps_median"]:.2f} -> {s08_w["metal_auto_g2"]["decode_tps_median"]:.2f} tok/s  |  '
        f'166t: {s08_c["metal_auto_g0"]["decode_tps_median"]:.2f} -> {s08_c["metal_auto_g1"]["decode_tps_median"]:.2f} -> {s08_c["metal_auto_g2"]["decode_tps_median"]:.2f} tok/s  |  '
        f'547t: {s08_l["metal_auto_g0"]["decode_tps_median"]:.2f} -> {s08_l["metal_auto_g1"]["decode_tps_median"]:.2f} -> {s08_l["metal_auto_g2"]["decode_tps_median"]:.2f} tok/s'
        f'</text>'
    )

    # Legend
    b.append('<rect x="28" y="534" width="1164" height="48" rx="8" fill="#f1f5f9" stroke="#cbd5e1"/>')
    for idx, (_, txt, col) in enumerate(engs):
        lx = 95 + idx * 270
        b.append(f'<rect x="{lx}" y="551" width="14" height="14" fill="{col}" rx="3"/>')
        b.append(f'<text x="{lx+20}" y="562" font-size="10.5" font-weight="700" fill="#0f172a">{txt}</text>')

    svg = svg_wrap(W, H, "Whole-Model Prompt-Processing & Decode Performance (Measured Medians)",
                   "Apple M3 Max • Qwen3.8-27B (nw=10) & Qwen3.5-0.8B (nw=8) • B=32 • Greedy 47 committed decode steps • 100% token-for-token agreement", b)
    s = EVID / "diagram4-performance-comparison.svg"
    p_out = EVID / "diagram4-performance-comparison.png"
    s.write_text(svg)
    render_png(s, p_out)


def build_diagram5(prof: dict) -> None:
    """Diagram 5: Remaining CPU-Resident Operations & Time Breakdown (27B graph=2)."""
    W, H = 1200, 560
    b = [defs_arrows()]
    g2a = prof["profiles"]["27b_auto_g2"]
    g2s = prof["profiles"]["27b_strict_g2"]

    def breakdown(r: dict) -> list[tuple[str, float, str]]:
        gpu = r["c_gpu_us"] / 1e3
        sync = r["c_true_sync_us"] / 1e3
        delta = (r["q35r_conv_us"] + r["q35r_gate_us"] + r["q35r_delta_us"] + r["q35r_onorm_us"] + r["q35r_state_us"]) / 1e3
        attn = (r["q35_rope_us"] + r["q35_attn_us"] + r["q35_gate_us"] + r["q35_kv_us"]) / 1e3
        wall = r["wall_us"] / 1e3
        other = max(0.0, wall - gpu - sync - delta - attn)
        return [
            ("GPU Active (Q8, BF16, Residual, RMSNorm, SwiGLU)", gpu, "#2563eb"),
            ("True Sync Overhead (65 waits/tok)", sync, "#f59e0b"),
            ("CPU DeltaNet + Conv1D + State (48 linear layers)", delta, "#dc2626"),
            ("CPU Full Attention + RoPE + KV Cache (16 full layers)", attn, "#9333ea"),
            ("Other CPU (auto B=1 BF16 QKV, host glue, sampler)", other, "#64748b"),
        ]

    rows = [
        ("27B Auto — Decode (16 tok)", g2a["decode16_net"]),
        ("27B Strict — Decode (16 tok)", g2s["decode16_net"]),
        ("27B Auto — Prefill (166 tok)", g2a["raw"]["prefill_prompt"]),
        ("27B Strict — Prefill (166 tok)", g2s["raw"]["prefill_prompt"]),
    ]

    b.append('<rect x="30" y="72" width="1140" height="340" rx="10" fill="#f8fafc" stroke="#cbd5e1"/>')
    b.append('<text x="50" y="96" font-size="12.5" font-weight="700" fill="#0f172a">Where Time Remains in R003.F.4B (graph=2) — Normalized 100% Wall-Time Stacked Bars</text>')

    x_start, bar_w_tot, bh = 240.0, 810.0, 44.0
    for ri, (lbl, r) in enumerate(rows):
        yy = 122.0 + ri * 70.0
        wall = r["wall_us"] / 1e3
        segs = breakdown(r)
        b.append(f'<text x="228" y="{yy+18:.1f}" text-anchor="end" font-size="10.5" font-weight="700" fill="#0f172a">{esc(lbl)}</text>')
        b.append(f'<text x="228" y="{yy+33:.1f}" text-anchor="end" font-size="9" fill="#475569">wall = {wall:.1f} ms</text>')
        cx = x_start
        for name, ms, col in segs:
            frac = ms / wall if wall > 0 else 0.0
            ww = frac * bar_w_tot
            b.append(f'<rect x="{cx:.1f}" y="{yy:.1f}" width="{ww:.1f}" height="{bh:.1f}" fill="{col}"/>')
            if ww >= 46:
                b.append(f'<text x="{cx+ww/2:.1f}" y="{yy+20:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#ffffff">{frac*100:.1f}%</text>')
                b.append(f'<text x="{cx+ww/2:.1f}" y="{yy+34:.1f}" text-anchor="middle" font-size="8" fill="#f8fafc">{ms:.0f}ms</text>')
            cx += ww
        unit = "65/chunk" if "Prefill" in lbl else "65/tok"
        b.append(f'<text x="{x_start+bar_w_tot+10:.1f}" y="{yy+26:.1f}" font-size="9.5" font-weight="700" fill="#0f172a">{unit}</text>')

    # Legend
    leg = breakdown(g2a["decode16_net"])
    b.append('<rect x="30" y="428" width="1140" height="58" rx="8" fill="#f1f5f9" stroke="#cbd5e1"/>')
    positions = [(48, 444), (420, 444), (745, 444), (48, 466), (480, 466)]
    for (name, _, col), (lx, ly) in zip(leg, positions):
        b.append(f'<rect x="{lx}" y="{ly-10}" width="12" height="12" fill="{col}" rx="2"/>')
        b.append(f'<text x="{lx+18}" y="{ly}" font-size="9.8" font-weight="700" fill="#1e293b">{esc(name)}</text>')

    # R003.F.4C guidance footer
    b.append('<rect x="30" y="498" width="1140" height="44" rx="8" fill="#fef3c7" stroke="#f59e0b"/>')
    b.append('<text x="600" y="524" text-anchor="middle" font-size="10.5" font-weight="700" fill="#92400e">Next Bottleneck (R003.F.4C): Offloading CPU DeltaNet/Conv1D (48 layers) &amp; Attention/KV (16 layers) unlocks the final 65 -> 1 wait/token reduction.</text>')

    svg = svg_wrap(W, H, "Remaining CPU-Resident Operations & Time Breakdown (R003.F.4B graph=2)",
                   "Measured on Qwen3.8-27B (card185 166t prefill & 16-token decode) — CPU DeltaNet + Attention islands account for all 64 interior waits", b)
    s = EVID / "diagram5-remaining-cpu-ops.svg"
    p_out = EVID / "diagram5-remaining-cpu-ops.png"
    s.write_text(svg)
    render_png(s, p_out)


def main() -> int:
    prof = json.loads((EVID / "profile-r003f4b.json").read_text())
    perf = json.loads((EVID / "performance-summary.json").read_text())
    build_diagram1()
    build_diagram2(prof)
    build_diagram3(prof)
    build_diagram4(perf)
    build_diagram5(prof)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
