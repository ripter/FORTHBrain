#!/usr/bin/env python3
"""R003.F.4A — Generate polished SVG + 2x PNG diagrams in evidence/.

Supports generating individual milestones via CLI flags:
  --milestone 1   generates diagram1 and diagram2
  --milestone 3   generates diagram5 (requires sustained-perf-investigation.json)
  --all           generates all 5 diagrams
"""
from __future__ import annotations

import argparse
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
    w, h = (int(m.group(1)), int(m.group(2))) if m else (1180, 560)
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
        out.append(f'<text x="{x+w/2:.1f}" y="{y+h/2-5:.1f}" text-anchor="middle" font-size="11.5" font-weight="700" fill="{title_color}">{esc(title)}</text>')
        out.append(f'<text x="{x+w/2:.1f}" y="{y+h/2+11:.1f}" text-anchor="middle" font-size="9.5" fill="{sub_color}">{esc(sub)}</text>')
    else:
        out.append(f'<text x="{x+w/2:.1f}" y="{y+h/2+4:.1f}" text-anchor="middle" font-size="11.5" font-weight="700" fill="{title_color}">{esc(title)}</text>')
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
    """Diagram 1: Existing R003.F.3B CPU/GPU Execution Path."""
    W, H = 1200, 560
    b = [defs_arrows()]
    # Swimlanes
    b.append('<rect x="30" y="74" width="1140" height="190" rx="10" fill="#f8fafc" stroke="#cbd5e1"/>')
    b.append('<text x="48" y="96" font-size="11.5" font-weight="700" fill="#1e293b">CPU LANE (Gforth + ARM64 NEON + Host Memory)</text>')
    b.append('<rect x="30" y="286" width="1140" height="186" rx="10" fill="#eff6ff" stroke="#93c5fd"/>')
    b.append('<text x="48" y="308" font-size="11.5" font-weight="700" fill="#1e3a8a">GPU LANE (Apple M3 Max Metal — Zero-Copy mmap Weights)</text>')

    # Layer flow: left to right
    # Attn block
    b.append(box(52, 122, 132, 54, "#ffffff", "#64748b", "RMSNorm + Q8", "attn_norm (CPU)"))
    b.append(box(212, 336, 152, 54, "#dbeafe", "#2563eb", "QKV / Pre-Proj", "Metal Q8/BF16"))
    b.append(box(392, 122, 178, 54, "#ffffff", "#64748b", "Attn / DeltaNet / Conv", "RoPE, L2, KV, State (CPU)"))
    b.append(box(598, 336, 132, 54, "#dbeafe", "#2563eb", "attn_out / ssm_out", "Metal Q8_0"))
    b.append(box(758, 122, 138, 54, "#ffffff", "#64748b", "Add + PostNorm", "+ quant(post) (CPU)"))
    # FFN ping-pong highlight
    b.append('<rect x="910" y="106" width="246" height="350" rx="8" fill="#fef2f2" fill-opacity="0.55" stroke="#dc2626" stroke-width="1.5" stroke-dasharray="5,3"/>')
    b.append('<text x="1033" y="122" text-anchor="middle" font-size="9.5" font-weight="700" fill="#b91c1c">R003.F.3B FFN PING-PONG (64x on 27B)</text>')
    b.append(box(926, 330, 102, 52, "#dbeafe", "#2563eb", "up + gate", "Metal Q8_0"))
    b.append(box(926, 146, 102, 54, "#fee2e2", "#dc2626", "SiLU*mul", "+ quant (CPU)"))
    b.append(box(1044, 330, 98, 52, "#dbeafe", "#2563eb", "ffn_down", "Metal Q8_0"))
    b.append(box(1044, 146, 98, 54, "#ffffff", "#64748b", "Res Add", "CPU NEON"))

    # Arrows with sync waits
    b.append(arrow(184, 152, 224, 336, "#dc2626", 1.8, "", "arrRed"))
    b.append('<text x="166" y="256" font-size="9" font-weight="700" fill="#b91c1c">UL</text>')
    b.append(arrow(352, 336, 408, 176, "#dc2626", 1.8, "", "arrRed"))
    b.append('<text x="348" y="256" font-size="9" font-weight="700" fill="#b91c1c">WAIT + DL</text>')
    b.append(arrow(570, 152, 610, 336, "#dc2626", 1.8, "", "arrRed"))
    b.append('<text x="558" y="256" font-size="9" font-weight="700" fill="#b91c1c">UL</text>')
    b.append(arrow(716, 336, 772, 176, "#dc2626", 1.8, "", "arrRed"))
    b.append('<text x="712" y="256" font-size="9" font-weight="700" fill="#b91c1c">WAIT + DL</text>')
    b.append(arrow(896, 152, 932, 330, "#dc2626", 1.8, "", "arrRed"))
    # FFN ping-pong
    b.append(arrow(977, 330, 977, 200, "#dc2626", 2.0, "", "arrRed"))
    b.append('<text x="971" y="274" text-anchor="end" font-size="8.7" font-weight="700" fill="#b91c1c">WAIT+DL 8.9MB</text>')
    b.append(arrow(1028, 173, 1068, 330, "#dc2626", 2.0, "", "arrRed"))
    b.append('<text x="1032" y="242" font-size="8.7" font-weight="700" fill="#b91c1c">UL 1.2MB</text>')
    b.append(arrow(1093, 330, 1093, 200, "#dc2626", 2.0, "", "arrRed"))
    b.append('<text x="1100" y="274" font-size="8.7" font-weight="700" fill="#b91c1c">WAIT+DL</text>')

    # Footer stats banner
    b.append('<rect x="30" y="490" width="1140" height="52" rx="8" fill="#f1f5f9" stroke="#cbd5e1"/>')
    b.append('<text x="600" y="512" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">Qwen3.8-27B Incumbent (bf16=auto, B=1): 241 command buffers / blocking waits per token (257 in bf16=strict)</text>')
    b.append('<text x="600" y="530" text-anchor="middle" font-size="10" fill="#475569">Only 1 wait (output.weight → sampler) is a true host dependency; 240 waits are implementation-imposed by CPU intermediates.  Qwen3.5-0.8B: 68 waits/token.</text>')

    svg = svg_wrap(W, H, "R003.F.3B Existing CPU / GPU Execution Path",
                   "Per-layer host ping-pong across Qwen3.5/3.8 trunk projections (zero-copy mmap weights; fast math OFF)", b)
    s = EVID / "diagram1-existing-execution.svg"
    p = EVID / "diagram1-existing-execution.png"
    s.write_text(svg)
    render_png(s, p)


def build_diagram2() -> None:
    """Diagram 2: Proposed GPU-Resident Execution Architecture (clearly marking R003.F.4A vs Future)."""
    W, H = 1200, 620
    b = [defs_arrows()]

    # Control Plane (Forth)
    b.append('<rect x="30" y="72" width="1140" height="106" rx="10" fill="#f0fdf4" stroke="#86efac"/>')
    b.append('<text x="48" y="94" font-size="11.5" font-weight="700" fill="#166534">FORTH CONTROL PLANE (Scheduling, Numerical Contracts, Observation, Intervention)</text>')
    b.append(box(52, 108, 224, 52, "#ffffff", "#16a34a", "gx-ctx Execution Context", "Per-context queue, arena, hazards"))
    b.append(box(300, 108, 240, 52, "#ffffff", "#16a34a", "Op Sequence + Dependency Check", "RAW/WAR/WAW -> buffer barriers"))
    b.append(box(564, 108, 250, 52, "#ffffff", "#16a34a", "Defer Ops & Research Hooks", "q35-ffn-act-hook / gx-obs / gx-int"))
    b.append(box(838, 108, 308, 52, "#ffffff", "#16a34a", "Signature & Contract Guards", "mt-exec-id, q35m-sig, fallback to CPU"))

    # Data / Execution Plane
    b.append('<rect x="30" y="198" width="1140" height="218" rx="10" fill="#eff6ff" stroke="#93c5fd"/>')
    b.append('<text x="48" y="220" font-size="11.5" font-weight="700" fill="#1e3a8a">IMPLEMENTED IN R003.F.4A — GPU-Resident FFN Chain (1 Command Buffer, 1 Wait, 0 Intermediate Downloads)</text>')

    # Chain inside ONE command buffer
    b.append('<rect x="50" y="236" width="1096" height="128" rx="9" fill="#dbeafe" fill-opacity="0.55" stroke="#2563eb" stroke-width="2"/>')
    b.append('<text x="68" y="254" font-size="9.5" font-weight="700" fill="#1d4ed8">SINGLE MTLCommandBuffer (gx-seq)  —  Explicit MTLBarrierScopeBuffers between dependent stages</text>')

    b.append(box(68, 272, 134, 70, "#ffffff", "#2563eb", "quant_q8_exact", "post → slot-in-q8\n(bit-exact RNE)"))
    b.append(box(234, 272, 152, 70, "#bfdbfe", "#1d4ed8", "ffn_up + ffn_gate", "2 parallel dispatches\n→ slot-up, slot-gate"))
    b.append(box(418, 272, 148, 70, "#ffffff", "#2563eb", "silu_mul_exact", "Certified-EFT + Sd\n→ slot-swiglu"))
    b.append(box(598, 272, 160, 70, "#fef9c3", "#ca8a04", "[Selective Sync]", "ONLY if hook/obs/int\ntargets (blk, pos)", "#854d0e", "#713f12", 8, 1.5, "5,3"))
    b.append(box(790, 272, 146, 70, "#ffffff", "#2563eb", "quant_q8_exact", "swiglu → slot-sq8\n(bit-exact RNE)"))
    b.append(box(968, 272, 154, 70, "#bfdbfe", "#1d4ed8", "ffn_down", "Q8_0 → slot-out\n(read back once)"))

    b.append(arrow(202, 307, 234, 307, "#1d4ed8", 2.0, "", "arrBlu"))
    b.append(arrow(386, 307, 418, 307, "#1d4ed8", 2.0, "", "arrBlu"))
    b.append(arrow(566, 307, 598, 307, "#ca8a04", 1.7, "4,2", "arr"))
    b.append(arrow(758, 307, 790, 307, "#1d4ed8", 2.0, "", "arrBlu"))
    b.append(arrow(936, 307, 968, 307, "#1d4ed8", 2.0, "", "arrBlu"))

    b.append('<text x="218" y="360" text-anchor="middle" font-size="8.5" font-weight="700" fill="#1e40af">B1</text>')
    b.append('<text x="402" y="360" text-anchor="middle" font-size="8.5" font-weight="700" fill="#1e40af">B2</text>')
    b.append('<text x="774" y="360" text-anchor="middle" font-size="8.5" font-weight="700" fill="#1e40af">B3</text>')
    b.append('<text x="952" y="360" text-anchor="middle" font-size="8.5" font-weight="700" fill="#1e40af">B4</text>')

    # Control arrows
    b.append(arrow(420, 160, 420, 236, "#059669", 1.6, "4,3", "arrGrn"))
    b.append(arrow(688, 160, 688, 272, "#ca8a04", 1.6, "4,3", "arr"))

    # Tier 1 / Tier 2 ownership + Future roadmap strip
    b.append('<rect x="30" y="434" width="560" height="96" rx="10" fill="#f8fafc" stroke="#94a3b8"/>')
    b.append('<text x="48" y="456" font-size="11" font-weight="700" fill="#0f172a">TIER 1 — Immutable Shared Resources</text>')
    b.append('<text x="48" y="476" font-size="10" fill="#334155">• MTLDevice &amp; MTLLibrary (compile_flags = 0, fast math OFF)</text>')
    b.append('<text x="48" y="494" font-size="10" fill="#334155">• Immutable MTLComputePipelineState objects (Q8_0, BF16, exec ops)</text>')
    b.append('<text x="48" y="512" font-size="10" fill="#334155">• Zero-copy read-only mmap GGUF weights (copied_bytes = 0)</text>')

    b.append('<rect x="610" y="434" width="560" height="96" rx="10" fill="#f8fafc" stroke="#64748b" stroke-dasharray="6,3"/>')
    b.append('<text x="628" y="456" font-size="11" font-weight="700" fill="#334155">FUTURE ROADMAP (R003.F.4B+ — Not Yet Offloaded)</text>')
    b.append('<text x="628" y="476" font-size="10" fill="#475569">• R003.F.4B: RMSNorm + vec_add + Q/K norm on GPU</text>')
    b.append('<text x="628" y="494" font-size="10" fill="#475569">• R003.F.4C: GPU KV cache, RoPE, causal GQA, DeltaNet &amp; conv state</text>')
    b.append('<text x="628" y="512" font-size="10" fill="#475569">• R003.F.4D: Whole-trunk GPU-resident pass (241 → 1 wait/token)</text>')

    b.append('<rect x="30" y="548" width="1140" height="50" rx="8" fill="#ecfdf5" stroke="#6ee7b7"/>')
    b.append('<text x="600" y="570" text-anchor="middle" font-size="11.5" font-weight="700" fill="#065f46">Forth owns scheduling &amp; policy  •  Objective-C is thin interop only  •  Metal executes bit-exact numerical kernels</text>')
    b.append('<text x="600" y="587" text-anchor="middle" font-size="10" fill="#047857">R003.F.4A eliminates 64 waits/token on 27B (241 → 177 in auto, 257 → 193 in strict) and 19 waits/token on 0.8B (68 → 49).</text>')

    svg = svg_wrap(W, H, "Proposed Forth-Controlled GPU-Resident Execution Architecture",
                   "Current R003.F.4A foundation (solid blue/green) vs future roadmap (dashed) — zero hidden scheduling in Objective-C", b)
    s = EVID / "diagram2-proposed-architecture.svg"
    p = EVID / "diagram2-proposed-architecture.png"
    s.write_text(svg)
    render_png(s, p)


def build_diagram5() -> None:
    """Diagram 5: Long-Context & Sustained Performance Characterization (Milestone 3)."""
    inv = json.loads((EVID / "sustained-perf-investigation.json").read_text())
    W, H = 1200, 560
    b = [defs_arrows()]

    # Panel A (left): Warmup / Idle Hysteresis (Exp 3B) — stacked GPU Active vs True Sync
    b.append('<rect x="30" y="72" width="560" height="414" rx="10" fill="#f8fafc" stroke="#cbd5e1"/>')
    b.append('<text x="50" y="96" font-size="12.5" font-weight="700" fill="#0f172a">A. Cold / Idle Hysteresis (w3_short, 55t + 32 gen)</text>')
    b.append('<text x="50" y="113" font-size="9.5" fill="#475569">GPU execution stays flat (4,175–4,183 ms); qdelay drives 100% of the cliff</text>')

    items_3b = [x for x in inv["exp3b_warmup_cooldown"] if x["label"] in ("sameproc_cold_w3", "sameproc_hot1_w3", "sameproc_hot2_w3", "sameproc_cool30s_w3")]
    labels_3b = {"sameproc_cold_w3": "No Warmup", "sameproc_hot1_w3": "Hot #1", "sameproc_hot2_w3": "Hot #2", "sameproc_cool30s_w3": "30s Idle"}
    max_ms = 9200.0
    x0, y_base, bar_w, gap, max_h = 88.0, 405.0, 76.0, 44.0, 250.0
    # Y grid
    for v in (0, 2000, 4000, 6000, 8000):
        yy = y_base - v / max_ms * max_h
        b.append(f'<line x1="72" y1="{yy:.1f}" x2="565" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        b.append(f'<text x="66" y="{yy+3.5:.1f}" text-anchor="end" font-size="9" fill="#64748b">{v//1000}s</text>')
    for idx, it in enumerate(items_3b):
        xx = x0 + idx * (bar_w + gap)
        gpu_ms = it["c_gpu_us"] / 1e3
        qd_ms = it["c_qdelay_us"] / 1e3
        sync_rest_ms = max(0.0, it["c_true_sync_us"] / 1e3 - qd_ms)
        h_gpu = gpu_ms / max_ms * max_h
        h_qd = qd_ms / max_ms * max_h
        h_sr = sync_rest_ms / max_ms * max_h
        b.append(f'<rect x="{xx:.1f}" y="{y_base-h_gpu:.1f}" width="{bar_w:.1f}" height="{h_gpu:.1f}" fill="#2563eb" rx="2"/>')
        b.append(f'<rect x="{xx:.1f}" y="{y_base-h_gpu-h_qd:.1f}" width="{bar_w:.1f}" height="{h_qd:.1f}" fill="#dc2626" rx="2"/>')
        b.append(f'<rect x="{xx:.1f}" y="{y_base-h_gpu-h_qd-h_sr:.1f}" width="{bar_w:.1f}" height="{h_sr:.1f}" fill="#f59e0b" rx="2"/>')
        b.append(f'<text x="{xx+bar_w/2:.1f}" y="{y_base-h_gpu/2+4:.1f}" text-anchor="middle" font-size="9" font-weight="700" fill="#fff">{gpu_ms/1e3:.2f}s</text>')
        b.append(f'<text x="{xx+bar_w/2:.1f}" y="{y_base-h_gpu-h_qd-h_sr-8:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#0f172a">{it["prefill_tok_s"]:.1f} t/s</text>')
        b.append(f'<text x="{xx+bar_w/2:.1f}" y="{y_base+16:.1f}" text-anchor="middle" font-size="9.5" fill="#1e293b">{labels_3b[it["label"]]}</text>')
        b.append(f'<text x="{xx+bar_w/2:.1f}" y="{y_base+29:.1f}" text-anchor="middle" font-size="8.2" fill="#dc2626">qd={qd_ms:.0f}ms</text>')

    # Mini legend A
    b.append('<rect x="88" y="452" width="10" height="10" fill="#2563eb" rx="2"/><text x="103" y="461" font-size="9.5" fill="#334155">GPU Active</text>')
    b.append('<rect x="182" y="452" width="10" height="10" fill="#dc2626" rx="2"/><text x="197" y="461" font-size="9.5" fill="#334155">Queue Delay (qdelay)</text>')
    b.append('<rect x="330" y="452" width="10" height="10" fill="#f59e0b" rx="2"/><text x="345" y="461" font-size="9.5" fill="#334155">Encode + Commit + Post-Wait</text>')

    # Panel B (right): Context-Length Scaling (Exp 3C paused15s_cont — 16 decode tokens)
    b.append('<rect x="610" y="72" width="560" height="414" rx="10" fill="#f8fafc" stroke="#cbd5e1"/>')
    b.append('<text x="630" y="96" font-size="12.5" font-weight="700" fill="#0f172a">B. Retained Context Scaling (16-tok Decode, Post-15s Pause)</text>')
    b.append('<text x="630" y="113" font-size="9.5" fill="#475569">GPU &amp; DeltaNet stay flat; CPU KV-attention scales linearly with context</text>')

    ctxs = [("ctx64", "64"), ("ctx256", "256"), ("ctx547", "547"), ("ctx1352", "1,315")]
    max_b = 1800.0
    bx0, by_base, bbar_w, bgap, bmax_h = 668.0, 405.0, 76.0, 44.0, 250.0
    for v in (0, 500, 1000, 1500):
        yy = by_base - v / max_b * bmax_h
        b.append(f'<line x1="652" y1="{yy:.1f}" x2="1145" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        b.append(f'<text x="646" y="{yy+3.5:.1f}" text-anchor="end" font-size="9" fill="#64748b">{v}</text>')
    for idx, (ck, clbl) in enumerate(ctxs):
        row = inv["exp3c_context_scaling"][ck][f"{ck}_paused15s_cont"]
        xx = bx0 + idx * (bbar_w + bgap)
        gpu_ms = row["c_gpu_us"] / 1e3
        attn_ms = row["q35_attn_us"] / 1e3
        delta_ms = row["q35r_delta_us"] / 1e3
        # Grouped 3 slim bars per context
        sw = 22.0
        for si, (val, col) in enumerate(((gpu_ms, "#2563eb"), (attn_ms, "#dc2626"), (delta_ms, "#059669"))):
            hh = min(bmax_h, val / max_b * bmax_h)
            sx = xx + si * (sw + 3)
            b.append(f'<rect x="{sx:.1f}" y="{by_base-hh:.1f}" width="{sw:.1f}" height="{hh:.1f}" fill="{col}" rx="2"/>')
            b.append(f'<text x="{sx+sw/2:.1f}" y="{by_base-hh-4:.1f}" text-anchor="middle" font-size="7.5" fill="#1e293b">{val:.0f}</text>')
        b.append(f'<text x="{xx+36:.1f}" y="{by_base+16:.1f}" text-anchor="middle" font-size="9.5" fill="#1e293b">{clbl} tok</text>')
        b.append(f'<text x="{xx+36:.1f}" y="{by_base+29:.1f}" text-anchor="middle" font-size="8.2" fill="#475569">{row["decode_tok_s"]:.2f} t/s</text>')

    b.append('<rect x="668" y="452" width="10" height="10" fill="#2563eb" rx="2"/><text x="683" y="461" font-size="9.5" fill="#334155">GPU Active (ms)</text>')
    b.append('<rect x="795" y="452" width="10" height="10" fill="#dc2626" rx="2"/><text x="810" y="461" font-size="9.5" fill="#334155">CPU KV Attn (ms)</text>')
    b.append('<rect x="920" y="452" width="10" height="10" fill="#059669" rx="2"/><text x="935" y="461" font-size="9.5" fill="#334155">CPU DeltaNet (ms)</text>')

    # Bottom banner
    b.append('<rect x="30" y="500" width="1140" height="44" rx="8" fill="#f1f5f9" stroke="#cbd5e1"/>')
    b.append('<text x="600" y="519" text-anchor="middle" font-size="10.8" font-weight="700" fill="#0f172a">Key finding: Zero thermal downclocking across 80s continuous run (BF16 output Q4/Q1 = 0.974, attn_q = 1.010, decode GPU flat ±0.27%)</text>')
    b.append('<text x="600" y="535" text-anchor="middle" font-size="9.5" fill="#475569">Historical R003.F.3B 2× bimodality did not reproduce on quiet host. Nonprivileged ioreg lacks live GPU MHz/W counters (powermetrics not invoked).</text>')

    svg = svg_wrap(W, H, "Long-Context & Sustained Performance Characterization (Qwen3.8-27B)",
                   "Direct CLOCK_UPTIME_RAW / GPUStartTime hardware timestamp attribution on Apple M3 Max (quiet host, zero thermal warning)", b)
    s = EVID / "diagram5-long-context-characterization.svg"
    p = EVID / "diagram5-long-context-characterization.png"
    s.write_text(svg)
    render_png(s, p)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--milestone", type=int, choices=[1, 3, 7], default=0)
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    EVID.mkdir(parents=True, exist_ok=True)
    if args.milestone == 1 or args.all:
        build_diagram1()
        build_diagram2()
    if args.milestone == 3 or args.all:
        build_diagram5()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
