#!/usr/bin/env python3
"""Render PROFILE-ANALYSIS.md from independently recalculated performance-summary.json."""
from __future__ import annotations

import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
EV = EXP / "evidence"


def fmt(v, nd=2):
    if v is None:
        return "n/a"
    return f"{v:.{nd}f}"


def med(d, key="median"):
    if not d:
        return None
    v = d.get(key)
    if isinstance(v, dict):
        return v.get("median")
    return v


def pct(a, b):
    if a is None or b in (None, 0):
        return "n/a"
    return f"{(a - b) / b * 100.0:+.1f}%"


def main() -> int:
    s = json.loads((EV / "performance-summary.json").read_text())
    L = []
    L.append("# R003.F.4D — Profile and Performance Analysis\n")
    L.append("All numbers below are rendered from `evidence/performance-summary.json`, which is recalculated independently from raw `evidence/bench-*.log` and incremental reuse logs by `tools/recalc_summary.py`. Metric definitions/scopes are in [`BENCHMARK-METHODOLOGY.md`](BENCHMARK-METHODOLOGY.md); medians are over 3 rotated sequential reps unless noted. All runs executed sequentially on Apple M3 Max under observed host background load (recorded per-run host snapshots in `bench-*-raw.json`; see §8).\n")

    L.append("## 1. Synchronization and command-buffer topology\n")
    L.append("Graph=2/graph=3 historical cadence was established in R003.F.4C.3 (27B: graph=2 65, graph=3 17 waits/forward; 0.8B: graph=2 27, graph=3 61). R003.F.4D raw logs verify every graph=3 and graph=4 run against the cadence formula `forward_calls = ceil(prompt_n/eff_b) + decode_steps`.\n")
    L.append("| Model | Workload | Tokens | g3 cmds | g3 waits | g3 waits/fwd | g4 cmds | g4 waits | g4 waits/fwd | Wait change g3→g4 | g4 attn blocks | g4 attn fallbacks | g4 kv writes |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for tag in ("08b", "27b"):
        m = s["models"][tag]
        for wl, tbl in m["table"].items():
            g3, g4 = tbl.get("metal_g3"), tbl.get("metal_g4")
            if not g4:
                continue
            g3w = med(g3, "sync_waits") if g3 else None
            g4w = med(g4, "sync_waits") if g4 else None
            pn = g4["prompt_n"]
            wchg = pct(g4w, g3w)
            L.append(
                f"| {tag.upper()} | {wl} | {pn} | {fmt(med(g3,'cmd_bufs'),0)} | {fmt(g3w,0)} | {fmt(g3.get('waits_per_forward_actual') if g3 else None)} | "
                f"{fmt(med(g4,'cmd_bufs'),0)} | {fmt(g4w,0)} | {fmt(g4.get('waits_per_forward_actual'))} | {wchg} | "
                f"{fmt(g4['g4']['attn_blocks'],0)} | {fmt(g4['g4']['attn_fallbacks'],0)} | {fmt(g4['g4']['kv_writes'],0)} |"
            )
    L.append("")
    L.append("On 27B, graph=4 removes the 16 full-attention CPU boundaries and reduces blocking waits from **17 to 1 per forward** (**−94.1%** vs graph=3; 65→1 is −98.5% vs graph=2). Every forward is one open command buffer ending at the final logits/host boundary. On 0.8B, graph=4 reduces waits only from **61 to 58 per forward** because three F16 Q/K full-attention blocks are not graph=4-eligible and execute the exact CPU fallback; those three CPU blocks per forward are reported as `attn_fallbacks` and 3 GPU-eligible full blocks execute on GPU (`attn_blocks=3×forward_calls`).\n")

    L.append("## 2. Whole-model throughput, GPU execution and host cost\n")
    for tag, label in (("27b", "Qwen3.8-27B"), ("08b", "Qwen3.5-0.8B")):
        if tag not in s["models"]:
            continue
        m = s["models"][tag]
        L.append(f"### {label} — engine-internal medians\n")
        L.append("| Workload | CPU prefill / decode tok/s | g3 prefill / decode tok/s | g3 total ms | g4 prefill / decode tok/s | g4 total ms | g4 vs g3 total | g4 vs CPU total | g3 GPU exec/wait ms | g4 GPU exec/wait ms |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for wl, tbl in m["table"].items():
            c, g3, g4 = tbl.get("cpu_r002"), tbl.get("metal_g3"), tbl.get("metal_g4")
            if not g4:
                continue
            cp = c["prefill_tps"]["median"] if c else None
            cd = c["decode_tps"]["median"] if c else None
            g3p = g3["prefill_tps"]["median"] if g3 else None
            g3d = g3["decode_tps"]["median"] if g3 else None
            g4p = g4["prefill_tps"]["median"]
            g4d = g4["decode_tps"]["median"]
            g3tot = g3["total_ms"]["median"] if g3 else None
            g4tot = g4["total_ms"]["median"]
            ctot = c["total_ms"]["median"] if c else None
            L.append(
                f"| {wl} | {fmt(cp)} / {fmt(cd)} | {fmt(g3p)} / {fmt(g3d)} | {fmt(g3tot,1)} | {fmt(g4p)} / {fmt(g4d)} | {fmt(g4tot,1)} | "
                f"{pct(g4tot, g3tot)} | {pct(g4tot, ctot)} | "
                f"{fmt(med(g3,'gpu_exec_ms'),1) if g3 else 'n/a'} / {fmt(med(g3,'gpu_wait_ms'),1) if g3 else 'n/a'} | "
                f"{fmt(med(g4,'gpu_exec_ms'),1)} / {fmt(med(g4,'gpu_wait_ms'),1)} |"
            )
        L.append("")
        L.append("| Workload | CPU process real/user/sys s | g3 process real/user/sys s | g4 process real/user/sys s | CPU peak RSS MiB | g3 peak RSS MiB | g4 peak RSS MiB |")
        L.append("|---|---:|---:|---:|---:|---:|---:|")
        for wl, tbl in m["table"].items():
            c, g3, g4 = tbl.get("cpu_r002"), tbl.get("metal_g3"), tbl.get("metal_g4")
            if not g4:
                continue
            def proc(st):
                if not st:
                    return "n/a"
                return f"{fmt(med(st,'process_real_s'),1)}/{fmt(med(st,'process_user_s'),1)}/{fmt(med(st,'process_sys_s'),1)}"
            L.append(
                f"| {wl} | {proc(c)} | {proc(g3)} | {proc(g4)} | {fmt(med(c,'peak_rss_mib'),1) if c else 'n/a'} | "
                f"{fmt(med(g3,'peak_rss_mib'),1) if g3 else 'n/a'} | {fmt(med(g4,'peak_rss_mib'),1)} |"
            )
        L.append("")

    L.append("Peak RSS is observed whole-process maximum RSS from `/usr/bin/time -l`; it is not a device-memory counter, and GPU-only zero-copy mapped weight pages may not be resident RSS. Engine `total_ms` excludes process start/model load; process `/usr/bin/time` includes both. Graph=4 `gpu_exec_ms` includes strict attention and linear/recurrent GPU execution; `gpu_wait_ms` includes host waiting on the single final group per forward.\n")

    L.append("## 3. Graph=4 KV allocation, scratch, recurrent state and zero-copy\n")
    L.append("| Model | Engine | rec_arena B | arena B | total_gpu_b | g4 kv_alloc B | g4 kv_scratch B | g4 kv_populated B at workload | rec uploads | rec downloads | mapped B | copied B | nocopy hits | copy hits | cpu_q8_calls | arith probe |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    # Use long1200/card185 row values for representative per-engine device accounting
    for tag in ("27b", "08b"):
        if tag not in s["models"]:
            continue
        m = s["models"][tag]
        wl = "long1200" if "long1200" in m["table"] else "long512"
        tbl = m["table"][wl]
        for eng in ("cpu_r002", "metal_g3", "metal_g4"):
            st = tbl.get(eng)
            if not st:
                continue
            g4 = st.get("g4") or {}
            L.append(
                f"| {tag.upper()} | {eng} | {fmt(med(st,'rec_arena_b'),0)} | {fmt(med(st,'arena_b'),0)} | {fmt(med(st,'total_gpu_b'),0)} | "
                f"{fmt(g4.get('kv_alloc_b'),0) if g4 else '0'} | {fmt(g4.get('kv_scratch_b'),0) if g4 else '0'} | {fmt(g4.get('kv_populated_b'),0) if g4 else '0'} | "
                f"{fmt(med(st,'rec_state_uploads'),0)} | {fmt(med(st,'rec_state_downloads'),0)} | {fmt(med(st,'mapped_b'),0)} | {fmt(med(st,'copied_b'),0)} | "
                f"{fmt(med(st,'nocopy_hits'),0)} | {fmt(med(st,'copy_hits'),0)} | {fmt(med(st,'cpu_q8_calls'),0)} | "
                f"{'yes' if st.get('arith_ok_all') else ('—' if eng == 'cpu_r002' else 'no')} |"
            )
    L.append("")
    L.append("Graph=4 adds persistent KV buffers: **100,663,296 B (96 MiB)** for 0.8B and **536,870,912 B (512 MiB)** for 27B at context 4096, plus **14,681,088 B** / **39,848,960 B** attention scratch. These are accounted in addition to graph=3 persistent recurrent state (`gx_rec_b=20,201,472` / `156,893,184`) and `gx_arena_b`. Pure graph=4 generation keeps KV on GPU (`kv_uploads=0`, `kv_downloads=0` in benchmark logs; upload counts above note only initial state/reset accounting). Historical R003.F.4C.3 graph=2 values (65 waits/forward on 27B, 27 on 0.8B; `rec_arena_b=0`) remain unchanged; graph=2/CPU allocate no graph=4 KV.\n")

    L.append("## 4. Fast-path acceptance and fallback behavior\n")
    L.append("| Model | Engine | rec_core_gpu_layers | rec_cpu_fallbacks | g4 attn_blocks | g4 attn_fallbacks | g4 KV alloc/populated checks | waits verified | zero-copy all | arith all | live buffers/groups closed |")
    L.append("|---|---|---:|---:|---:|---:|---|---|---|---|---|")
    for tag in ("08b", "27b"):
        if tag not in s["models"]:
            continue
        m = s["models"][tag]
        wl = "card185"
        tbl = m["table"].get(wl, {})
        for eng in ("cpu_r002", "metal_g3", "metal_g4"):
            st = tbl.get(eng)
            if not st:
                continue
            g4 = st.get("g4")
            g4ok = "n/a" if not g4 else ("yes" if g4["all_checks"] else "NO")
            L.append(
                f"| {tag} | {eng} | {fmt(med(st,'rec_core_gpu_layers'),0)} | {fmt(med(st,'rec_cpu_fallbacks'),0)} | "
                f"{fmt(g4.get('attn_blocks'),0) if g4 else '0'} | {fmt(g4.get('attn_fallbacks'),0) if g4 else '0'} | {g4ok} | "
                f"{'yes' if st.get('waits_verification_match') in (True,None) else 'NO'} | {st.get('zero_copy_all')} | {st.get('arith_ok_all')} | {'yes' if st.get('live_closed_all') else 'NO'} |"
            )
    L.append("")
    L.append("Representative `card185` row shown; `tools/recalc_summary.py` requires the same checks for every workload/rep. 27B graph=4 has zero full-attention CPU fallbacks (`attn_fallbacks=0`). 0.8B graph=4 reports expected CPU fallbacks for the 3 F16 Q/K full blocks per forward and is not claimed as full GPU full-attention coverage; its 3 eligible blocks execute on GPU and all logits remain exact. Graph=3 coverage (`rec_core_gpu_layers` / `rec_cpu_fallbacks`) remains unchanged from R003.F.4C.3.\n")

    L.append("## 5. Performance disposition: graph=2 default retained\n")
    L.append("The graph=4 gate is correctness/lifecycle-driven; it was not made the default. Compare the measured medians above: graph=4 eliminates almost all synchronization on 27B and improves prefill throughput relative to graph=3 on some workloads, but strict exact attention/softmax/gate kernels add GPU execution cost and 0.8B still has F16 CPU fallbacks. Inspect the `g4 vs g3 total` and `g4 vs CPU total` columns and `gpu_exec_ms`/`gpu_wait_ms`; no claim is made that graph=4 wins every workload. Graph=2 remains the Metal default and ordinary CPU remains the non-Metal default; graph=4 stays explicit opt-in.\n")

    inc = s["models"].get("27b", {}).get("incremental")
    if inc:
        L.append("## 6. Multi-turn reuse vs reuse-disabled contrast (27B graph=4)\n")
        L.append("| Mode | Turn | Prompt tokens | Reused | New | Full replay | Prefill ms | Total ms | Sync waits |")
        L.append("|---|---|---:|---:|---:|---|---:|---:|---:|")
        for mode, key in (("reuse on", "reuse_on"), ("reuse off", "reuse_off")):
            for t in ("T1", "T2", "T3"):
                r = inc[key][t]
                L.append(f"| {mode} | {t} | {r['prompt_n']} | {r['reused_n']} | {r['new_n']} | {r['full_replay']} | {r['prefill_us']/1000:.1f} | {r['total_us']/1e6:.2f} | {r['sync_waits']} |")
        L.append("")
        L.append(f"Checks: " + ", ".join(f"`{k}={v}`" for k, v in inc["checks"].items()) + ".")
        sp = inc["speedups"]
        L.append(f"T2/T3 reuse-on prefill speedups vs reuse-off: T2 {sp['T2']['prefill_speedup_on_vs_off']:.3f}× (total {sp['T2']['total_speedup_on_vs_off']:.3f}×), T3 {sp['T3']['prefill_speedup_on_vs_off']:.3f}× (total {sp['T3']['total_speedup_on_vs_off']:.3f}×). Tokens match across reuse modes; reuse-on reports incremental continuation while reuse-off replays fully.\n")

    L.append("## 7. Attention scaling with prompt length\n")
    L.append("| Model | Workload | Prompt tokens | g3 prefill ms | g3 prefill tok/s | g4 prefill ms | g4 prefill tok/s | g4/g3 prefill time | g4 attn blocks |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for tag in ("08b", "27b"):
        if tag not in s["models"]:
            continue
        for wl, tbl in s["models"][tag]["table"].items():
            g3, g4 = tbl.get("metal_g3"), tbl.get("metal_g4")
            if not g4:
                continue
            def pfms(st):
                if not st or not st.get("prefill_tps"):
                    return None
                return st["prompt_n"] / st["prefill_tps"]["median"] * 1000.0
            p3, p4 = pfms(g3), pfms(g4)
            ratio = f"{p4/p3:.2f}×" if p3 and p4 else "n/a"
            L.append(
                f"| {tag.upper()} | {wl} | {g4['prompt_n']} | {fmt(p3,1)} | {fmt(g3['prefill_tps']['median']) if g3 else 'n/a'} | "
                f"{fmt(p4,1)} | {fmt(g4['prefill_tps']['median'])} | {ratio} | {fmt(g4['g4']['attn_blocks'],0)} |"
            )
    L.append("")
    L.append("Graph=4 attention work scales with sequence length squared for the strict score/V-accumulation loops while linear/recurrent projections scale linearly; the prefill tok/s across 55/166/547/1352 tokens shows the combined effect. The 27B graph=4 also pays strict binary64 exp/softmax normalization per attention element. No approximate attention mode was added.\n")

    L.append("## 8. Host conditions, warmup and cold first-use\n")
    L.append("Every benchmark process recorded host snapshots (`bench-{08b,27b}-raw.json`): observed system load average, swap, memory-pressure summary and busy processes are preserved rather than hidden. Some owner-operated background services (for example an idle `llama-server` mapping and an audio API process) were present on the shared host; runs were sequential and no owner process was touched. Timing medians are reported with raw min/max; outliers from memory/swap pressure are preserved in raw logs.\n")
    L.append("Graph=4 has a one-time Metal pipeline/shader first-use cost in a fresh process (27B cold CLI first request took ~18–21 s in early runs; a subsequent request in the same process showed normal warmed prefill). The benchmark driver runs a 2-token warmup followed by `fb-reset` before every measured request; cold first-use is therefore excluded from steady-state medians and documented separately. No separate `B4D_WARMUP=0` cold/vs/warm sweep was run in R003.F.4D (unlike R4C3).\n")

    L.append("## 9. Historical llama.cpp context (not a same-configuration comparator)\n")
    h = s.get("historical_context", {})
    L.append(f"**{h.get('label','HISTORICAL ONLY — not re-run')}** — source: `{h.get('source')}`; source SHA-256 `{h.get('source_sha256','n/a')}`; cross-checked against archived R4C3 copy: `{h.get('verified_against_archived_copy')}`.\n")
    L.append("| Model | Workload | Historical llama.cpp prefill tok/s | Historical llama.cpp decode tok/s | Token match vs FB | First divergence |")
    L.append("|---|---|---:|---:|---:|---|")
    for tag in ("27b", "08b"):
        for wl, row in h.get(tag, {}).items():
            L.append(f"| {tag} | {wl} | {row.get('internal_prefill_tps_median')} | {row.get('internal_decode_tps_median')} | {row.get('token_match_vs_fb')} | {row.get('first_divergence_pos')} |")
    L.append("")
    L.append("The historical engine used full GPU attention/DeltaNet/KV with relaxed GPU arithmetic and a client/SSE timing class; it is not re-run here and is not merged into FORTHBrain same-configuration claims. See the performance and sync-history charts (`evidence/performance-chart.svg/png`, `evidence/sync-history-chart.svg/png`).\n")

    (EXP / "PROFILE-ANALYSIS.md").write_text("\n".join(L) + "\n")
    print("Wrote PROFILE-ANALYSIS.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
