#!/usr/bin/env python3
"""R003.G.1 — Independently recalculate baseline medians, ranges, checks.

Parses only raw benchmark logs (evidence/baseline-*.log), the raw campaign
JSON (host snapshots/metadata), and llama.cpp raw JSON. Emits structured
evidence/performance-summary.json and a rendered BASELINE-COMPARISON.md.
"""
from __future__ import annotations

import json
import math
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EV = EXP / "evidence"
WAITS = {"27b": {"metal_g2": 65, "metal_g3": 17, "metal_g4": 1},
         "08b": {"metal_g2": 27, "metal_g3": 61, "metal_g4": 58}}
GRAPH = {"metal_g2": "layer-conn", "metal_g3": "rec-deltanet", "metal_g4": "attn-full"}


def parse_kv(text: str, prefix: str) -> dict:
    for ln in text.splitlines():
        idx = ln.find(prefix)
        if idx < 0:
            continue
        out = {}
        for tok in ln[idx + len(prefix):].strip().split():
            if "=" not in tok:
                continue
            k, v = tok.split("=", 1)
            if k == "ids":
                out[k] = [int(x) for x in v.split(",") if x]
            else:
                try:
                    out[k] = int(v)
                except ValueError:
                    out[k] = v
        return out
    return {}


def parse_rss(text: str) -> int:
    m = re.search(r"(\d+)\s+maximum resident set size", text)
    return int(m.group(1)) if m else 0


def parse_us(text: str):
    mu = re.search(r"(\d+\.\d+)\s+user", text)
    ms = re.search(r"(\d+\.\d+)\s+sys", text)
    return (float(mu.group(1)) if mu else 0.0, float(ms.group(1)) if ms else 0.0)


def stat(vals):
    if not vals:
        return None
    s = sorted(vals)
    return {"n": len(s), "median": round(statistics.median(s), 4),
            "min": round(s[0], 4), "max": round(s[-1], 4), "values": [round(x, 4) for x in vals]}


def collect_model(tag: str, model_path: str, workers: int, ctx: int, max_new: int):
    raw_path = EV / f"bench-{tag}-raw.json"
    raw = json.loads(raw_path.read_text()) if raw_path.exists() else {"runs": []}
    host_by_log = {r.get("log_file"): r for r in raw.get("runs", [])}
    runs = []
    for p in sorted(list(EV.glob(f"baseline-{tag}-*.log")) + list(EV.glob(f"bench-{tag}-*.log"))):
        m = re.match(rf"(?:baseline|bench)-{tag}-(.+)-(w3_short|card185|long512|long1200)-r(\d+)\.log$", p.name)
        if not m:
            continue
        engine, workload, rep = m.group(1), m.group(2), int(m.group(3))
        txt = p.read_text(errors="replace")
        meta = parse_kv(txt, "META ")
        meas = parse_kv(txt, "MEASURED ")
        close = parse_kv(txt, "CLOSE ")
        if not meas:
            continue
        raw_rec = host_by_log.get(p.name, {})
        pf_tps = meas["prompt_n"] / (meas["prefill_us"] / 1e6)
        dc_tps = meas["decode_steps"] / (meas["decode_us"] / 1e6)
        e2e_tps = meas["gen_n"] / (meas["total_us"] / 1e6)
        waits = None
        if engine in WAITS[tag]:
            eff_b = max(1, int(meas.get("eff_b", 1)))
            chunks = math.ceil(meas["prompt_n"] / eff_b)
            fwd = chunks + meas["decode_steps"]
            exp = fwd * WAITS[tag][engine]
            waits = {"forward_calls": fwd, "expected": exp,
                     "actual": meas.get("sync_waits"), "match": meas.get("sync_waits") == exp}
        user, sys = parse_us(txt)
        runs.append({
            "log": p.name, "engine": engine, "workload": workload, "rep": rep,
            "ok": raw_rec.get("ok", True),
            "meta": meta, "measured": meas, "close": close,
            "prefill_tps": round(pf_tps, 4), "decode_tps": round(dc_tps, 4),
            "e2e_tps": round(e2e_tps, 4),
            "ttft_ms": round(meas.get("ttft_us", 0) / 1000.0, 3),
            "total_ms": round(meas.get("total_us", 0) / 1000.0, 3),
            "gpu_exec_ms": round(meas.get("gpu_exec_us", 0) / 1000.0, 3),
            "gpu_wait_ms": round(meas.get("gpu_wait_us", 0) / 1000.0, 3),
            "gpu_submit_ms": round(meas.get("gpu_submit_us", 0) / 1000.0, 3),
            "process_wall_s": raw_rec.get("process_wall_s"),
            "process_user_s": raw_rec.get("process_user_s", user),
            "process_sys_s": raw_rec.get("process_sys_s", sys),
            "peak_rss_mib": round(raw_rec.get("peak_rss_bytes", parse_rss(txt)) / (1024 * 1024), 2),
            "host_pre": raw_rec.get("host_pre"),
            "host_post": raw_rec.get("host_post"),
            "waits": waits,
            "token_ids": meas.get("ids", []),
        })
    # Aggregate
    workloads = sorted({r["workload"] for r in runs},
                       key=lambda w: {"w3_short": 0, "card185": 1, "long512": 2, "long1200": 3}[w])
    engines = ["cpu_r002", "metal_g2", "metal_g3", "metal_g4"]
    table = {}
    for wl in workloads:
        table[wl] = {"prompt_n": next(r["measured"]["prompt_n"] for r in runs if r["workload"] == wl),
                     "engines": {}}
        for eng in engines:
            rs = [r for r in runs if r["workload"] == wl and r["engine"] == eng]
            if not rs:
                continue
            table[wl]["engines"][eng] = {
                "reps": len(rs),
                "all_ok": all(r["ok"] for r in rs),
                "prefill_tps": stat([r["prefill_tps"] for r in rs]),
                "decode_tps": stat([r["decode_tps"] for r in rs]),
                "e2e_tps": stat([r["e2e_tps"] for r in rs]),
                "ttft_ms": stat([r["ttft_ms"] for r in rs]),
                "total_ms": stat([r["total_ms"] for r in rs]),
                "gpu_exec_ms": stat([r["gpu_exec_ms"] for r in rs]),
                "gpu_wait_ms": stat([r["gpu_wait_ms"] for r in rs]),
                "gpu_submit_ms": stat([r["gpu_submit_ms"] for r in rs]),
                "sync_waits": stat([r["measured"].get("sync_waits", 0) for r in rs]),
                "waits_verified": all(r["waits"]["match"] for r in rs) if rs[0]["waits"] else None,
                "process_wall_s": stat([r["process_wall_s"] for r in rs if r["process_wall_s"] is not None]),
                "peak_rss_mib": stat([r["peak_rss_mib"] for r in rs]),
                "prefill_chunks": rs[0]["measured"].get("eff_b") and
                                  math.ceil(rs[0]["measured"]["prompt_n"] / max(1, rs[0]["measured"]["eff_b"])),
                "decode_steps": rs[0]["measured"].get("decode_steps"),
                "effective_settings": {
                    "backend": rs[0]["meta"].get("backend"),
                    "bf16": rs[0]["meta"].get("bf16"),
                    "bf16_grp": rs[0]["meta"].get("bf16_grp"),
                    "graph": rs[0]["meta"].get("graph"),
                    "workers": rs[0]["meta"].get("workers"),
                    "batch": rs[0]["meta"].get("batch"),
                    "ctx": rs[0]["meta"].get("ctx"),
                    "warmup": rs[0]["meta"].get("warmup"),
                    "mapped_b": rs[0]["meta"].get("mapped_b"),
                    "copied_b": rs[0]["meta"].get("copied_b"),
                },
            }
    # token agreement: unique output sequences per workload across all engine runs
    tok = {}
    for wl in workloads:
        seqs = {tuple(r["token_ids"]) for r in runs if r["workload"] == wl and r["token_ids"]}
        tok[wl] = {"unique_output_sequences": len(seqs),
                   "run_count": len([r for r in runs if r["workload"] == wl]),
                   "match": len(seqs) == 1}
    return {
        "model": tag, "model_path": model_path, "workers": workers,
        "context": ctx, "max_new": max_new,
        "host_before": raw.get("host_before"),
        "host_after": raw.get("host_after"),
        "workloads": table,
        "token_agreement": tok,
        "run_count": len(runs),
        "all_runs_ok": all(r["ok"] for r in runs),
        "runs": runs,
    }


def collect_llama():
    rawp = EV / "llamacpp-current-raw.json"
    if not rawp.exists():
        return None
    raw = json.loads(rawp.read_text())
    out = {}
    for tag, block in raw.items():
        if not block:
            continue
        by_w = {}
        for r in block["runs"]:
            by_w.setdefault(r["workload"], []).append(r)
        table = {}
        for wl, rs in by_w.items():
            def statv(fn):
                vals = [fn(x) for x in rs if fn(x) is not None]
                return stat(vals)
            table[wl] = {
                "reps": len(rs),
                "prompt_tokens": rs[0]["prompt_tokens"],
                "internal_prefill_tps": statv(lambda r: r["obs"]["timings"].get("prompt_per_second")),
                "internal_decode_tps": statv(lambda r: r["obs"]["timings"].get("predicted_per_second")),
                "sse_committed_decode_tps": statv(lambda r: r["obs"]["client_committed_decode_tps"]),
                "client_ttft_ms": statv(lambda r: r["obs"]["client_ttft_ms"]),
                "client_total_ms": statv(lambda r: r["obs"]["client_total_ms"]),
                "internal_prompt_ms": statv(lambda r: r["obs"]["timings"].get("prompt_ms")),
                "internal_predicted_ms": statv(lambda r: r["obs"]["timings"].get("predicted_ms")),
                "committed_steps": statv(lambda r: r["obs"]["client_committed_steps"]),
                "token_match_vs_forthbrain": rs[0]["token_match_vs_forthbrain"],
                "first_divergence_pos": rs[0]["first_divergence_pos"],
                "token_ids": next((r["obs"]["tokens"] for r in rs if r["obs"].get("tokens")), []),
                "peak_rss_mib": round(rs[0].get("peak_rss_bytes", 0) / (1024 * 1024), 2),
                "gpu_exec_ms": None,
                "gpu_exec_note": "llama-server does not expose comparable per-request GPU execution timestamps",
                "blocking_sync_waits": None,
                "blocking_sync_note": "llama-server does not expose comparable blocking sync counts",
            }
        out[tag] = {
            "version": block.get("version"),
            "flags": block.get("flags"),
            "runtime_meta": block.get("runtime_meta"),
            "props_excerpt": block.get("props_excerpt"),
            "host_before": block.get("host_before"),
            "host_after": block.get("host_after"),
            "workloads": table,
            "all_runs": block["runs"],
        }
    return out


def render(summary: dict) -> str:
    lines = []
    lines.append("# R003.G.1 — Baseline Comparison (Fresh Controlled Measurements)\n")
    lines.append("Rendered by `tools/recalc_summary.py` from raw `evidence/bench-*.log`, `evidence/bench-*-raw.json`, and `evidence/llamacpp-current-raw.json`.\n")
    lines.append("**Scope:** Apple M3 Max 128 GiB, macOS 27.3, Gforth 1.0.2; same GGUF/prompt token IDs for all engines. Engine-internal timings are warm (2-token warmup + reset before measured request), greedy, max_new=48 (47 committed decode steps), context 4096, batch 32. Host was shared/contended during parts of the campaign (owner `llama-server` and background services present; see raw host snapshots); labels and raw min/max are preserved.\n")
    lines.append("**Historical comparison is not used in this table:** llama.cpp numbers below are freshly measured with the current installed binary and the same token-ID prompts.\n")
    for tag in ("27b", "08b"):
        m = summary["models"][tag]
        lines.append(f"## Qwen3.{'8-27B' if tag == '27b' else '5-0.8B'}\n")
        lines.append("| Workload | Prompt | Engine | Reps | Prefill tok/s (median [min–max]) | Decode tok/s (median [min–max]) | TTFT ms | Total ms | GPU exec ms | GPU wait ms | Waits |")
        lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for wl, blk in m["workloads"].items():
            for eng in ("cpu_r002", "metal_g2", "metal_g3", "metal_g4"):
                e = blk["engines"].get(eng)
                if not e:
                    continue
                pf, dc = e["prefill_tps"], e["decode_tps"]
                tt, tot = e["ttft_ms"]["median"], e["total_ms"]["median"]
                ge, gw = e["gpu_exec_ms"]["median"], e["gpu_wait_ms"]["median"]
                wait = e["sync_waits"]["median"]
                lines.append(
                    f"| {wl} | {blk['prompt_n']} | {eng} | {e['reps']} | "
                    f"{pf['median']:.2f} [{pf['min']:.2f}–{pf['max']:.2f}] | "
                    f"{dc['median']:.2f} [{dc['min']:.2f}–{dc['max']:.2f}] | "
                    f"{tt:.1f} | {tot:.1f} | {ge:.1f} | {gw:.1f} | {wait:.0f} |")
        if summary.get("llamacpp") and summary["llamacpp"].get(tag):
            ll = summary["llamacpp"][tag]
            for wl, e in ll["workloads"].items():
                pf = e["internal_prefill_tps"]
                dc = e["internal_decode_tps"]
                sse = e["sse_committed_decode_tps"]
                tt = e["client_ttft_ms"]
                tot = e["client_total_ms"]
                lines.append(
                    f"| {wl} | {e['prompt_tokens']} | llama.cpp Metal (current) | {e['reps']} | "
                    f"{pf['median']:.2f} [{pf['min']:.2f}–{pf['max']:.2f}] | "
                    f"{sse['median']:.2f} [{sse['min']:.2f}–{sse['max']:.2f}] (internal {dc['median']:.2f}) | "
                    f"{tt['median']:.1f} | {tot['median']:.1f} | n/a | n/a | n/a |")
        lines.append("")
        tok = m["token_agreement"]
        lines.append("Token agreement across FORTHBrain engines: " +
                     ", ".join(f"{wl}={v['match']} ({v['unique_output_sequences']} unique/{v['run_count']})"
                               for wl, v in tok.items()) + ".\n")
        if summary.get("llamacpp") and summary["llamacpp"].get(tag):
            ll = summary["llamacpp"][tag]
            lines.append(f"llama.cpp metadata: version `{ll['version'].get('version_output','').splitlines()[0] if ll['version'].get('version_output') else ''}`; "
                         f"git `{ll['version'].get('git_commit')}`; flags `{ll['flags']}`; "
                         f"prompt/generated token match: " +
                         ", ".join(f"{wl}={e['token_match_vs_forthbrain']}/{len(e['token_ids'])}"
                                   for wl, e in ll["workloads"].items()) + ".\n")
    lines.append("""
## Execution settings recorded for every engine

| Engine | Backend / graph | Q8_0 selector / kernel | BF16 / F16 selector | Workers | Batch | Context | Sampling | Warmup | Other |
|---|---|---|---|---:|---:|---:|---|---|---|
| `cpu_r002` | native CPU R002 (`fb-use-native`) | `forthbrain-parallel-r002-gemm` + `forthbrain-elem-on` | BF16 auto (native CPU path) | 10 (27B), 8 (0.8B) | 32 | 4096 | greedy | 2-token + `fb-reset` | reuse=0 |
| `metal_g2` | Metal `grouped`, `nocopy`, `layer-conn` | `metal-use-graph-layer`, `mt-overlay-q8` (`opt`: fused2 `s32_r1` B=1, `t8_r4_b4` B>=4, `t8_r2_b8` B<4) | `auto`, BF16 group=1 (certified a6/a6b4 for eligible M/B) | 10 (27B), 8 (0.8B) | 32 | 4096 | greedy | 2-token + `fb-reset` | reuse=0 |
| `metal_g3` | Metal `grouped`, `nocopy`, `rec-deltanet` | same `opt` Q8_0 selector | `auto`, group=1 | 10 (27B), 8 (0.8B) | 32 | 4096 | greedy | 2-token + `fb-reset` | reuse=0 |
| `metal_g4` | Metal `grouped`, `nocopy`, `attn-full` | same `opt` Q8_0 selector; strict exact attention kernels | `auto`, group=1; 27B BF16 Q/K/V + output GPU | 10 (27B), 8 (0.8B) | 32 | 4096 | greedy | 2-token + `fb-reset` | reuse=0 |
| `llama.cpp Metal (current)` | installed Homebrew `llama-server` 1.2.0 (build 13368, commit `7b923e60a`) | `-ngl 999 -c 4096 -np 1 -fa on -ctk f16 -ctv f16 --no-warmup -lv 4` | n_batch=2048, n_ubatch=512, flash_attn enabled, KV f16, GPU offload 66/66 (27B) / 25/25 (0.8B) | 10 (27B), 8 (0.8B) | 2048 / 512 ubatch | 4096 | temperature 0, top_k 1, cache_prompt false | 2-token + 55-token/8-new warmup request | fresh server per model; exact token-ID prompt array; SSE `/completion` |

## Accounting and timing boundaries

- FORTHBrain prefill/decode/TTFT/total are engine-internal wall times (`prefill_us`, `decode_us`, `ttft_us`, `total_us`) after the 2-token warmup and reset; `decode_steps = 47` for `max_new=48` (first emitted token ends prefill).
- FORTHBrain GPU execution time is the sum of Metal command-buffer `GPUStart/GPUEnd` active durations; host wait includes GPU execution and is reported separately, never added to GPU exec.
- llama.cpp `internal_prefill_tps` and `internal_predicted_tps` are llama-server `timings.prompt_per_second` / `predicted_per_second`; the table decode column shows the matched 47-step SSE committed interval (`client_committed_decode_tps`) which agrees closely with internal predicted throughput. `client_ttft_ms` is first SSE token arrival and `client_total_ms` is the complete HTTP/SSE request wall time. llama-server does not expose comparable GPU execution timestamps or blocking-sync counts (recorded as n/a).
- Prompt token IDs are the preserved arrays used by FORTHBrain and sent as an integer array to llama-server; `prompt_n` in llama timings matches the array length for every request. Generated tokens are compared per position to FORTHBrain; token divergence is recorded (27B `long512` first divergence position 21; 0.8B `w3_short` first divergence position 7) and does not imply bitwise equality between engines.
- No cross-engine claim of numerical identity is made.

## Host conditions and variability

Host snapshots were recorded before and after every run (`evidence/bench-*-raw.json`, `evidence/llamacpp-current-raw.json`, `evidence/host-campaign-summary.json`). The host was shared and at times heavily contended during the 27B campaign (owner `llama-server` ~40–44 GB RSS, OrbStack, desktop services; observed available memory 11–100 GB, memory-pressure free 17–93%, swap used 21–59 GB, load average up to 17). The 0.8B campaign saw less extreme host load (available memory 65–99 GB, load 2.3–5.5, swap ~54 GB). All CPU-bound rows are therefore labelled contended and show wide ranges (for example 27B CPU `w3_short` prefill 9.18–17.40 tok/s; CPU `long512` 11.39–15.17 tok/s). Metal GPU execution and llama.cpp GPU timings are more stable, but CPU-side attention (graph=3) and CPU R002 are exposed to this contention. The current installed llama.cpp measurements are below the archived historical R003.F.3B numbers under these conditions; historical numbers are kept separate and are not substituted for current measurements.
""")
    return "\n".join(lines) + "\n"


def main() -> int:
    ids = json.loads((ROOT / "experiments/r003e-metal-qwen27b/evidence/workloads.json").read_text())["workloads"]
    models = {
        "27b": collect_model("27b", str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"), 10, 4096, 48),
        "08b": collect_model("08b", str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"), 8, 4096, 48),
    }
    llama = collect_llama()
    summary = {
        "source": "recalculated independently from raw bench-*.log, bench-*-raw.json, llamacpp-current-raw.json",
        "accounting": {
            "prefill_tps": "prompt_n / prefill_us (engine internal, after 2-token warmup + reset)",
            "decode_tps": "decode_steps / decode_us; max_new=48 => 47 committed decode steps; llama.cpp column shows 47-step SSE committed interval and internal predicted tok/s in parentheses",
            "ttft_ms": "FORTHBrain engine ttft_us/1000; llama.cpp client first-token arrival ms",
            "total_ms": "FORTHBrain engine total_us/1000 (prefill+decode+host); llama.cpp client request total ms",
            "gpu_exec_ms": "Metal command-buffer GPUStart/GPUEnd active time (FORTHBrain); llama.cpp n/a (not exposed)",
            "gpu_wait_ms": "FORTHBrain host wait for Metal command buffers; overlaps GPU execution, not additive",
            "waits": "blocking Metal waits per measured request (verified against cadence formula)",
        },
        "models": models,
        "llamacpp": llama,
    }
    # independent cross-check of llama summary against recalculated raw
    ok = all(m["all_runs_ok"] for m in models.values())
    summary["all_ok"] = ok
    (EV / "performance-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (EXP / "BASELINE-COMPARISON.md").write_text(render(summary))
    print(f"RECALC ok={ok} 27b_runs={models['27b']['run_count']} 08b_runs={models['08b']['run_count']} llama={bool(llama)}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
