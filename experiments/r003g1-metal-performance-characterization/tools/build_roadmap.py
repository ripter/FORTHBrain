#!/usr/bin/env python3
"""R003.G.1 — Build quantitative optimization roadmap data (Chart D source)."""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EV = EXP / "evidence"


def load(name):
    p = EV / name
    return json.loads(p.read_text()) if p.exists() else None


def share(whole, tag, phase, keys):
    b = whole["workload_breakdowns"].get(tag)
    if not b:
        return 0.0
    p = b[phase]
    tot = p["measured_gpu_active_ms"]
    if tot <= 0:
        return 0.0
    rows = {r["key"]: r["gpu_ms_estimate"] for r in p["rows"]}
    v = sum(rows.get(k, 0.0) for k in keys)
    if "__unaccounted__" in keys:
        v = max(0.0, tot - p["modeled_gpu_ms_sum"])
    return 100.0 * v / tot


def amdahl_gain(share_pct: float, speedup: float) -> float:
    s = max(0.0, min(100.0, share_pct)) / 100.0
    if speedup <= 0:
        return 0.0
    new = 1.0 - s + s / speedup
    return (1.0 / new - 1.0) * 100.0 if new > 0 else 0.0


def main() -> int:
    whole = load("whole-engine-profile.json")
    fid = load("fidelity-cost.json")
    bw = load("bandwidth-analysis.json")
    perf = load("performance-summary.json")
    ex = fid["experiments"] if fid else {}
    # measured speedups from diagnostic contrasts
    vsum_exact = ex.get("attention_vsum_L547", {}).get("timings", {}).get("strict_over_strict_exact_perdim_speedup", 1.0)
    vsum_native = ex.get("attention_vsum_L547", {}).get("timings", {}).get("strict_over_native_same_speedup", 1.0)
    vsum_perdim_native = ex.get("attention_vsum_L547", {}).get("timings", {}).get("strict_over_native_perdim_speedup", 1.0)
    scores_native = ex.get("attention_scores_L547", {}).get("timings", {}).get("strict_over_native_speedup", 1.0)
    sm_native = ex.get("attention_softmax_L547", {}).get("timings", {}).get("strict_total_over_native_fused_speedup", 1.0)
    exp_native = ex.get("attention_softmax_L547", {}).get("timings", {}).get("strict_exp_over_native_exp_speedup", 1.0)
    gate_native = ex.get("attention_gate_qdim6144", {}).get("timings", {}).get("strict_over_native_speedup", 1.0)
    rope_native = ex.get("attention_rope", {}).get("timings", {}).get("strict_over_native_speedup", 1.0)
    q8_bw = (bw or {}).get("isolated_projection_effective_bandwidth", {}).get("q8_decode_logical_gb_s") or 300.0
    practical_bw = (bw or {}).get("device_stream_measurements", {}).get("read_reps1", {}).get("logical_gb_s") or 400.0
    q8_headroom = max(1.0, practical_bw / q8_bw)
    # candidate shares on card185 and long512 (measured GPU active fractions)
    q8_keys = ["projection_q8", "recurrent_output_projection"]
    q8_dec = share(whole, "card185", "decode", q8_keys)
    q8_dec_long = share(whole, "long512", "decode", q8_keys)
    q8_pre = share(whole, "card185", "prefill", q8_keys)
    q8_pre_long = share(whole, "long512", "prefill", q8_keys)
    bf_keys = ["projection_bf16_qkv", "projection_bf16_output"]
    bf_dec = share(whole, "card185", "decode", bf_keys)
    bf_pre = share(whole, "card185", "prefill", bf_keys)
    score_dec = share(whole, "card185", "decode", ["attention_scores"])
    score_dec_long = share(whole, "long512", "decode", ["attention_scores"])
    score_pre = share(whole, "card185", "prefill", ["attention_scores"])
    vsum_dec = share(whole, "card185", "decode", ["attention_value_accum"])
    vsum_dec_long = share(whole, "long512", "decode", ["attention_value_accum"])
    vsum_pre = share(whole, "card185", "prefill", ["attention_value_accum"])
    sm_dec = share(whole, "card185", "decode", ["attention_softmax"])
    sm_dec_long = share(whole, "long512", "decode", ["attention_softmax"])
    sm_pre = share(whole, "card185", "prefill", ["attention_softmax"])
    delta_dec = share(whole, "card185", "decode", ["recurrent_delta"])
    delta_dec_long = share(whole, "long512", "decode", ["recurrent_delta"])
    delta_pre = share(whole, "card185", "prefill", ["recurrent_delta"])
    rms_dec = share(whole, "card185", "decode", ["shared_rmsnorm"])
    rms_pre = share(whole, "card185", "prefill", ["shared_rmsnorm"])
    attn_keys = ["attention_qk_norm", "attention_rope", "attention_kv_write",
                 "attention_scores", "attention_softmax", "attention_value_accum", "attention_gate"]
    attn_dec = share(whole, "card185", "decode", attn_keys)
    attn_dec_long = share(whole, "long512", "decode", attn_keys)
    attn_pre = share(whole, "card185", "prefill", attn_keys)
    # runtime overhead share from profile timeline (card185 full)
    prof = whole.get("profile_cases", {}).get("27b-g4-card185-full", {})
    wall_ms = prof.get("total_us", 0) / 1000.0
    true_sync_ms = prof.get("c_true_sync_us", 0) / 1000.0
    enc_com_ms = (prof.get("c_enc_us", 0) + prof.get("c_com_us", 0)) / 1000.0
    overhead_share = 100.0 * true_sync_ms / wall_ms if wall_ms else 0.0
    g3p = whole.get("graph3_vs_graph4_card185", {}).get("g3", {})
    g3_overhead_share = 100.0 * g3p.get("true_sync_ms", 0) / g3p.get("wall_ms", 1) if g3p.get("wall_ms") else 0.0

    # measured 0.8B gaps from fresh baseline
    p08 = perf["models"]["08b"]["workloads"]["card185"]["engines"] if perf else {}
    def med08(eng, key):
        return p08.get(eng, {}).get(key, {}).get("median")
    cpu08_dc = med08("cpu_r002", "decode_tps")
    g2_08_dc = med08("metal_g2", "decode_tps")
    g4_08_dc = med08("metal_g4", "decode_tps")
    llama08 = (perf.get("llamacpp") or {}).get("08b", {}).get("workloads", {}).get("card185", {})
    llama08_dc = llama08.get("sse_committed_decode_tps", {}).get("median") if llama08 else None

    # speedup assumptions: measured values only where marked; otherwise explicit projections
    cands = [
        {
            "id": "strict_vsum_exact_perdim",
            "name": "Strict exact V accumulation: output-parallel exact-FMA kernel",
            "phase": "Decode + long context",
            "measured_share_decode_card185_pct": round(vsum_dec, 2),
            "measured_share_decode_long512_pct": round(vsum_dec_long, 2),
            "measured_share_prefill_card185_pct": round(vsum_pre, 2),
            "measured_share_pct": round(max(vsum_dec_long, vsum_dec), 2),
            "measured_speedup": round(vsum_exact, 3),
            "measured_speedup_basis": "Isolated strict kernel vs bit-identical output-parallel exact-FMA diagnostic (same per-dim FMA order); error check must be 0 diffs",
            "assumed_speedup": round(vsum_exact, 3),
            "assumption_type": "measured isolated, bit-exact candidate",
            "conditional_whole_engine_gain_pct": round(amdahl_gain(max(vsum_dec_long, vsum_dec), vsum_exact), 2),
            "conditional_gain_basis": "Amdahl on long512 decode measured GPU-active share; decode only",
            "complexity": "Low-Medium",
            "numerical_qualification_risk": "Very low if exact same-order FMA verified; still requires full strict qualification",
            "impact_prefill": "low",
            "impact_decode": "high",
            "impact_long_context": "high",
            "impact_08b_vs_27b": "both (larger relative at longer context)",
            "forth_compatibility": "direct operation replacement inside existing Forth-attn stage; preserves taps/interventions",
            "approach": "Replace 1-thread-per-64-dims vsum with one thread per output dimension using r4d_f32_fma_bits in identical sequential i order; update Forth g4-rec-vsum dispatch geometry only; keep strict fixtures/whole-model gates.",
            "acceptance_tests": "r4d vsum fixtures bit-identical (0 diffs incl exceptional); whole-model 17 cases/model complete 248,320-logit 0 diffs; state/KV diffs 0; profiling invariance; benchmark rotated reps.",
        },
        {
            "id": "strict_attn_scores",
            "name": "Strict attention score arithmetic optimization",
            "phase": "Decode + long context",
            "measured_share_decode_card185_pct": round(score_dec, 2),
            "measured_share_decode_long512_pct": round(score_dec_long, 2),
            "measured_share_prefill_card185_pct": round(score_pre, 2),
            "measured_share_pct": round(max(score_dec_long, score_dec), 2),
            "measured_speedup": round(scores_native, 3),
            "measured_speedup_basis": "Upper bound: strict vs native FP32 diagnostic; not bit-exact",
            "assumed_speedup": 1.25,
            "assumption_type": "projected strict-preserving target (fraction of native upper bound; requires exact implementation)",
            "conditional_whole_engine_gain_pct": round(amdahl_gain(max(score_dec_long, score_dec), 1.25), 2),
            "conditional_gain_basis": "Amdahl on long512 decode measured GPU-active share",
            "complexity": "Medium",
            "numerical_qualification_risk": "Medium (must remain bit-exact; exact f32 FMA guard/fallback path changes are high scrutiny)",
            "impact_prefill": "medium",
            "impact_decode": "medium-high",
            "impact_long_context": "high",
            "impact_08b_vs_27b": "both; 27B attention layer count/length larger",
            "forth_compatibility": "same Forth-owned attention hook; no topology change",
            "approach": "Hoist normal-domain guards, specialize zero/subnormal branches, reduce per-element branch/bit-unpack overhead while preserving r4d_f32_fma_bits exact semantics; consider vectorized 4-lane exact path with explicit fallback.",
            "acceptance_tests": "Full r4d f32 FMA/add/mul fixtures (including normal-domain negative control); attention score fixtures bit-identical; whole-model complete-logit 0 diffs both models; kernel timing + rotated baseline.",
        },
        {
            "id": "strict_softmax_exp",
            "name": "Strict softmax / exact exponential optimization",
            "phase": "Decode + long context",
            "measured_share_decode_card185_pct": round(sm_dec, 2),
            "measured_share_decode_long512_pct": round(sm_dec_long, 2),
            "measured_share_prefill_card185_pct": round(sm_pre, 2),
            "measured_share_pct": round(max(sm_dec_long, sm_dec), 2),
            "measured_speedup": round(sm_native, 3),
            "measured_speedup_basis": f"Upper bound: strict max+exp+norm vs native fused softmax; strict exp vs native exp = {exp_native:.2f}x",
            "assumed_speedup": 1.25,
            "assumption_type": "projected strict-preserving target (requires bit-exact libm exp/softmax optimization)",
            "conditional_whole_engine_gain_pct": round(amdahl_gain(max(sm_dec_long, sm_dec), 1.25), 2),
            "conditional_gain_basis": "Amdahl on long512 decode measured GPU-active share",
            "complexity": "High",
            "numerical_qualification_risk": "High (exact libm exp, binary64 normalization order, NaN/Inf/signed-zero semantics)",
            "impact_prefill": "medium",
            "impact_decode": "high at long context",
            "impact_long_context": "high",
            "impact_08b_vs_27b": "both; scales with context/heads",
            "forth_compatibility": "preserve max/exp/norm Forth stage contracts and taps; fusion only if exact stage semantics preserved",
            "approach": "Optimize exact r4d_libm_exp_bits table lookup/Sd operations and reduce redundant conversion; investigate fusing max/exp/norm without changing arithmetic order (intermediate buffers currently 8-byte exp storage); keep exact fallback path.",
            "acceptance_tests": "Exp 5000 fixture + softmax finite/exceptional 0 diffs vs Gforth/libm; whole-model 34 cases 0 diffs; state checks; timing.",
        },
        {
            "id": "strict_q8_decode",
            "name": "Strict optimized Q8_0 projections (decode GEMV)",
            "phase": "Decode",
            "measured_share_decode_card185_pct": round(q8_dec, 2),
            "measured_share_decode_long512_pct": round(q8_dec_long, 2),
            "measured_share_prefill_card185_pct": round(q8_pre, 2),
            "measured_share_pct": round(max(q8_dec, q8_dec_long), 2),
            "measured_speedup": round(q8_headroom, 3),
            "measured_speedup_basis": f"Bandwidth headroom: isolated Q8 decode {q8_bw:.1f} GB/s logical vs practical device stream {practical_bw:.1f} GB/s",
            "assumed_speedup": 1.15,
            "assumption_type": "projected strict-preserving target (conservative fraction of measured bandwidth headroom)",
            "conditional_whole_engine_gain_pct": round(amdahl_gain(max(q8_dec, q8_dec_long), 1.15), 2),
            "conditional_gain_basis": "Amdahl on measured Q8 share; decode only",
            "complexity": "Medium",
            "numerical_qualification_risk": "Low-Medium (integer Q8 exact dot/scale order must remain bit-identical)",
            "impact_prefill": "medium (separate GEMM candidate)",
            "impact_decode": "high",
            "impact_long_context": "medium (share falls as attention grows)",
            "impact_08b_vs_27b": "both; 27B bandwidth dominated",
            "forth_compatibility": "existing replaceable Q8 op/kernel selector; no graph topology change",
            "approach": "Improve coalesced streaming/occupancy for f2_s32_r1 (more rows per workgroup, double-buffered weight loads, alignment-safe 16-byte loads) while preserving exact integer dot and scale accumulation order; consider per-shape dispatch tuning using existing autotune interface.",
            "acceptance_tests": "Q8 projection qualification 232/232 exact; whole-model 0 logit diffs both models; decode rotated benchmark; verify kernel still Forth-owned selector.",
        },
        {
            "id": "strict_q8_gemm_tiling",
            "name": "Better tiled batched Q8_0 GEMM (prefill)",
            "phase": "Prefill",
            "measured_share_decode_card185_pct": round(q8_dec, 2),
            "measured_share_decode_long512_pct": round(q8_dec_long, 2),
            "measured_share_prefill_card185_pct": round(q8_pre, 2),
            "measured_share_pct": round(q8_pre, 2),
            "measured_speedup": 1.25,
            "measured_speedup_basis": "Projected (prior exact-fused2 tiling evidence: register-tiled 4x4 improved ~3.3x vs old; further tiling/coalescing headroom; not measured fresh)",
            "assumed_speedup": 1.25,
            "assumption_type": "projected",
            "conditional_whole_engine_gain_pct": round(amdahl_gain(q8_pre, 1.25), 2),
            "conditional_gain_basis": "Amdahl on card185 prefill Q8 share",
            "complexity": "High",
            "numerical_qualification_risk": "Low-Medium (integer exact accumulation order must be preserved)",
            "impact_prefill": "high",
            "impact_decode": "none",
            "impact_long_context": "medium",
            "impact_08b_vs_27b": "both",
            "forth_compatibility": "existing Q8 GEMM dispatch selector; Forth owns geometry/kernel choice",
            "approach": "Explore larger register tiles / K-blocking / workgroup tiling for exact-fused2 at B=32, preserve exact per-output dot order; avoid spilling; measure B=32 real tensor suite; keep B<=32 qualification until wider batch separately qualified.",
            "acceptance_tests": "232/232 exact projection fixtures; whole-model complete logits 0 diffs; isolated real-tensor microbench; rotated prefill benchmark.",
        },
        {
            "id": "strict_bf16_projection",
            "name": "Strict BF16 projection improvements (Q/K/V + output)",
            "phase": "Decode + Prefill",
            "measured_share_decode_card185_pct": round(bf_dec, 2),
            "measured_share_decode_long512_pct": round(share(whole, "long512", "decode", bf_keys), 2),
            "measured_share_prefill_card185_pct": round(bf_pre, 2),
            "measured_share_pct": round(max(bf_dec, bf_pre), 2),
            "measured_speedup": 1.15,
            "measured_speedup_basis": "Strict-preserving projection target; fidelity contrasts measure much larger gaps to unqualified DD/FP32 research candidates (see NUMERICAL-FIDELITY-COST.md)",
            "assumed_speedup": 1.15,
            "assumption_type": "projected",
            "conditional_whole_engine_gain_pct": round(amdahl_gain(max(bf_dec, bf_pre), 1.15), 2),
            "conditional_gain_basis": "Amdahl on measured BF16 share",
            "complexity": "Medium-High",
            "numerical_qualification_risk": "Medium-High (certified double-single EFT + fallback must remain exact)",
            "impact_prefill": "high (a6_b4 compute bound at B=32)",
            "impact_decode": "medium (output B=1 bandwidth near ceiling)",
            "impact_long_context": "low-medium",
            "impact_08b_vs_27b": "27B only (0.8B uses F16 CPU/fallback paths)",
            "forth_compatibility": "existing BF16 projection op; zero-copy mmap contract unchanged",
            "approach": "Reduce certification/fallback overhead and improve instruction-level parallelism in a6/a6b4 without weakening exact double-single certificate; do not adopt unqualified b1/c2/c3 in strict mode; evaluate whether strict alternative a5 can be improved only if faster and bit-exact.",
            "acceptance_tests": "BF16 projection qualification 64/64 exact rows; whole-model 34 cases 0 diffs; fallback counter inspection; rotated benchmark.",
        },
        {
            "id": "strict_deltanet",
            "name": "Strict DeltaNet optimization (guards/state traffic/fallback)",
            "phase": "Decode",
            "measured_share_decode_card185_pct": round(delta_dec, 2),
            "measured_share_decode_long512_pct": round(delta_dec_long, 2),
            "measured_share_prefill_card185_pct": round(delta_pre, 2),
            "measured_share_pct": round(max(delta_dec, delta_dec_long), 2),
            "measured_speedup": 1.15,
            "measured_speedup_basis": "Projected; fallback-mix overhead measured in fidelity cost; real-activation guard acceptance remains unmeasured",
            "assumed_speedup": 1.15,
            "assumption_type": "projected (uncertain real fallback rate)",
            "conditional_whole_engine_gain_pct": round(amdahl_gain(max(delta_dec, delta_dec_long), 1.15), 2),
            "conditional_gain_basis": "Amdahl on measured DeltaNet update share; decode only",
            "complexity": "Medium-High",
            "numerical_qualification_risk": "High (certified guards and exact fallback; prior FTZ counterexamples)",
            "impact_prefill": "medium",
            "impact_decode": "medium",
            "impact_long_context": "low-medium (constant with context)",
            "impact_08b_vs_27b": "27B GPU path; 0.8B has F16 fallback boundaries",
            "forth_compatibility": "existing op-ssm-delta replacement boundary; state ownership unchanged",
            "approach": "Profile real-activation guard acceptance first; optimize fast-path instruction count/register use and state load/store coalescing while keeping exact certificate and fallback; do not relax guards.",
            "acceptance_tests": "DeltaNet 28-case campaign + 11 NaN/Inf + counterexamples 0 diffs; whole-model state/logit 0 diffs; guard model statistics.",
        },
        {
            "id": "strict_rmsnorm",
            "name": "Strict RMSNorm exact-fallback optimization",
            "phase": "Prefill + decode",
            "measured_share_decode_card185_pct": round(rms_dec, 2),
            "measured_share_decode_long512_pct": round(share(whole, "long512", "decode", ["shared_rmsnorm"]), 2),
            "measured_share_prefill_card185_pct": round(rms_pre, 2),
            "measured_share_pct": round(max(rms_dec, rms_pre), 2),
            "measured_speedup": 1.15,
            "measured_speedup_basis": "Projected; fallback-mix overhead measured; B=32 straggler risk from prior R003.F.4B evidence",
            "assumed_speedup": 1.15,
            "assumption_type": "projected",
            "conditional_whole_engine_gain_pct": round(amdahl_gain(max(rms_dec, rms_pre), 1.15), 2),
            "conditional_gain_basis": "Amdahl on measured RMSNorm share",
            "complexity": "Medium-High",
            "numerical_qualification_risk": "High (exact left-to-right binary64 parity; Stage 2/3 fallback)",
            "impact_prefill": "medium (B=32 straggler probability)",
            "impact_decode": "low-medium",
            "impact_long_context": "none",
            "impact_08b_vs_27b": "27B higher (d=5120)",
            "forth_compatibility": "existing op-rmsnorm replacement boundary",
            "approach": "Optimize exact fallback scheduling/streamlined Sd path for B=32 rows, reduce Stage 3 serial straggler without changing certified results; keep Stage 1/2 exactness.",
            "acceptance_tests": "39/39 RMSNorm cases + exceptional fidelity; whole-model 34 cases 0 diffs; profile fallback rate and prefill benchmark.",
        },
        {
            "id": "f16_08b_offload",
            "name": "F16 projection offload path for 0.8B Metal",
            "phase": "0.8B Metal",
            "measured_share_decode_card185_pct": 0.0,
            "measured_share_decode_long512_pct": 0.0,
            "measured_share_prefill_card185_pct": 0.0,
            "measured_share_pct": 0.0,
            "measured_speedup": None,
            "measured_speedup_basis": f"0.8B baseline decode card185: CPU R002 {cpu08_dc:.1f}, Metal g2 {g2_08_dc:.1f}, Metal g4 {g4_08_dc:.1f}, llama.cpp {llama08_dc if llama08_dc else float('nan'):.1f} tok/s; Metal fallbacks remain",
            "assumed_speedup": 1.5,
            "assumption_type": "projected 0.8B Metal speedup (not measured end-to-end)",
            "conditional_whole_engine_gain_pct": 33.0,
            "conditional_gain_basis": "Illustrative 1.5x on 0.8B Metal decode (conditional; 0.8B Metal is currently slower than CPU/llama.cpp); not a 27B gain",
            "complexity": "Medium-High",
            "numerical_qualification_risk": "High if exact F16 contract; must not relax strictness",
            "impact_prefill": "medium-high on 0.8B",
            "impact_decode": "high on 0.8B",
            "impact_long_context": "medium on 0.8B",
            "impact_08b_vs_27b": "0.8B only",
            "forth_compatibility": "must preserve Forth full-attention eligibility, F16 fallback counters and taps",
            "approach": "Qualify exact F16 projection kernel or certified conversion path for 0.8B F16 Q/K/FFN blocks so GPU-resident path covers more blocks and removes CPU fallback splits; keep CPU R002 default/available.",
            "acceptance_tests": "0.8B whole-model 17 cases 0 logit/state diffs vs CPU/graph3/graph4; fallback counters drop as expected; rotated 0.8B benchmark.",
        },
        {
            "id": "wider_prefill_batch",
            "name": "Wider supported prefill batches (B>32)",
            "phase": "Prefill",
            "measured_share_decode_card185_pct": 0.0,
            "measured_share_decode_long512_pct": 0.0,
            "measured_share_prefill_card185_pct": round(q8_pre, 2),
            "measured_share_pct": round(q8_pre, 2),
            "measured_speedup": 1.1,
            "measured_speedup_basis": "Projected; prompt 547 currently uses 18 chunks and rereads weights per chunk; B=64 would halve chunk count but compute-bound GEMM limits upside",
            "assumed_speedup": 1.1,
            "assumption_type": "projected",
            "conditional_whole_engine_gain_pct": round(amdahl_gain(q8_pre, 1.1), 2),
            "conditional_gain_basis": "Amdahl on card185 prefill Q8 share",
            "complexity": "Medium",
            "numerical_qualification_risk": "Low-Medium (same exact kernels with new batch cap/scratch sizing)",
            "impact_prefill": "medium-high",
            "impact_decode": "none",
            "impact_long_context": "medium (chunk count scales with prompt)",
            "impact_08b_vs_27b": "both; memory/scratch capacity must be checked",
            "forth_compatibility": "Forth owns batch config/scratch allocation; extend qualified batch cap",
            "approach": "Qualify B=64 (or 64/128) exact-fused2 tiled kernels, resize context/arena scratch, verify no slot reallocation while open, keep B<=32 fallback for contexts/memory; measure real prompt chunking.",
            "acceptance_tests": "Projection exact 0 diffs; whole-model complete logits 0 diffs at new batch sizes; arena/KV memory checks; prefill benchmark with chunk accounting.",
        },
        {
            "id": "reduced_submission_overhead",
            "name": "Reduced graph submission / encode overhead",
            "phase": "Runtime (all graphs; mostly graph2/3)",
            "measured_share_decode_card185_pct": round(overhead_share, 2),
            "measured_share_decode_long512_pct": round(overhead_share, 2),
            "measured_share_prefill_card185_pct": round(overhead_share, 2),
            "measured_share_pct": round(overhead_share, 2),
            "measured_speedup": 1.05,
            "measured_speedup_basis": f"Graph4 true sync overhead share ~{overhead_share:.2f}% of wall; graph3 ~{g3_overhead_share:.2f}%; graph2 default has 65 waits/forward (not profiled fresh)",
            "assumed_speedup": 1.05,
            "assumption_type": "projected; larger benefit for graph2/3 than graph4",
            "conditional_whole_engine_gain_pct": round(amdahl_gain(overhead_share, 1.05), 2),
            "conditional_gain_basis": "Amdahl on measured graph4 true sync share (upper-bound context; graph2/3 benefit not quantified fresh)",
            "complexity": "Medium",
            "numerical_qualification_risk": "Low (scheduling only; verify no topology/ordering change)",
            "impact_prefill": "low for graph4; medium for graph2/3",
            "impact_decode": "low for graph4; medium for graph2/3",
            "impact_long_context": "low",
            "impact_08b_vs_27b": "0.8B graph3/4 has many CPU fallback splits; 27B graph4 already 1 wait",
            "forth_compatibility": "Forth command-buffer ownership must remain; no hidden waits",
            "approach": "Reduce host encode/dispatch overhead in Forth loops, cache weight-resolution/geometry lookups, consider fewer barrier/metadata operations while preserving exact dependency ordering; prioritize default graph2 and 0.8B fallback splits.",
            "acceptance_tests": "Profiling invariance (cmd/dispatch/barrier equality); graph4/3/2 logits 0 diffs; timeline encode/commit/wait measurements.",
        },
        {
            "id": "kv_layout_scratch",
            "name": "KV cache access layout / scratch residency optimization",
            "phase": "Decode long context",
            "measured_share_decode_card185_pct": round(attn_dec, 2),
            "measured_share_decode_long512_pct": round(attn_dec_long, 2),
            "measured_share_prefill_card185_pct": round(attn_pre, 2),
            "measured_share_pct": round(attn_dec_long, 2),
            "measured_speedup": 1.1,
            "measured_speedup_basis": "Projected on attention memory portion; logical GQA read amplification ~6x measured; layer-offset/capacity sensitivity measured in root-cause evidence",
            "assumed_speedup": 1.1,
            "assumption_type": "projected",
            "conditional_whole_engine_gain_pct": round(amdahl_gain(attn_dec_long, 1.1), 2),
            "conditional_gain_basis": "Amdahl on long512 decode attention share (memory/layout portion only)",
            "complexity": "High",
            "numerical_qualification_risk": "Low-Medium if access order/arithmetic order preserved exactly",
            "impact_prefill": "medium",
            "impact_decode": "medium-high at long context",
            "impact_long_context": "high",
            "impact_08b_vs_27b": "both; 27B context/heads larger",
            "forth_compatibility": "Forth owns KV buffers/ownership; preserve state transitions/reset/canaries",
            "approach": "Exploit GQA sharing in score/vsum loads (threadgroup/shared or cooperative head tiles) while preserving exact per-element accumulation order; verify KV buffer layout/residency/zero-copy and scratch reuse; keep ownership state machine.",
            "acceptance_tests": "KV state-unit 58/58; whole-model complete logits/state 0 diffs; attention kernel fixtures; long-context benchmark; memory ownership checks.",
        },
    ]
    # measured diagnostics summary
    doc = {
        "description": "Quantitative optimization roadmap source for Chart D; measured shares from whole-engine profile, measured isolated speedups from fidelity contrasts; projections explicitly labelled",
        "measured_diagnostic_speedups": {
            "attention_vsum_strict_exact_perdim": vsum_exact,
            "attention_vsum_native_same_mapping": vsum_native,
            "attention_vsum_native_perdim": vsum_perdim_native,
            "attention_scores_native": scores_native,
            "attention_softmax_native_fused": sm_native,
            "attention_exp_native": exp_native,
            "attention_gate_native": gate_native,
            "attention_rope_native": rope_native,
            "q8_decode_logical_gb_s": q8_bw,
            "practical_stream_read_gb_s": practical_bw,
        },
        "candidates": cands,
        "note": "Conditional whole-engine gain uses Amdahl on measured GPU-active category shares for the stated phase/workload. It does not multiply independent factors and does not account for overlap between candidates; treat as upper-bound planning estimates, not measured end-to-end results.",
    }
    (EV / "optimization-roadmap.json").write_text(json.dumps(doc, indent=2) + "\n")
    print("wrote optimization-roadmap.json")
    for c in sorted(cands, key=lambda c: -c["conditional_whole_engine_gain_pct"])[:8]:
        print(f"  {c['id']:28s} share={c['measured_share_pct']:5.1f}% speedup={c['assumed_speedup']:.2f} gain={c['conditional_whole_engine_gain_pct']:5.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
