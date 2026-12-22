#!/usr/bin/env python3
"""R003.F.4C.3 Milestone 6 — independently recalculate performance summary from raw logs.

Parses archived raw evidence/bench-*.log, cold-*.log, warm-*.log and
incremental-27b-graph3-reuse-{on,off}.log (META/MEASURED/CLOSE + /usr/bin/time
-l) and writes evidence/performance-summary.json. Host snapshots are copied
from the raw runner JSON (bench-{08b,27b}-raw.json) produced alongside the
logs. Historical R003.F.3B llama.cpp numbers are included only under an
explicit historical label and are not re-run or merged into current claims.
"""
from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EV = EXP / "evidence"

ENGINES = ["cpu_r002", "metal_g2", "metal_g3"]
WORKLOADS = ["w3_short", "card185", "long512", "long1200"]
ENGINE_TAG = {"cpu_r002": "CPU R002", "metal_g2": "Metal graph=2 (default)", "metal_g3": "Metal graph=3 (rec-deltanet)"}
WAITS_PER_CALL = {"27b": {"metal_g2": 65, "metal_g3": 17}, "08b": {"metal_g2": 27, "metal_g3": 61}}


def parse_kv(text: str, prefix: str) -> dict:
    for ln in text.splitlines():
        idx = ln.find(prefix)
        if idx >= 0:
            out = {}
            for tok in ln[idx + len(prefix):].strip().split():
                if "=" not in tok:
                    continue
                k, v = tok.split("=", 1)
                if k == "ids":
                    out[k] = [int(x) for x in v.split(",") if x]
                elif k in ("reason",):
                    out[k] = v
                else:
                    try:
                        out[k] = int(v)
                    except ValueError:
                        try:
                            out[k] = float(v)
                        except ValueError:
                            out[k] = v
            return out
    return {}


def parse_time(text: str) -> dict:
    out = {}
    for key in ("real", "user", "sys"):
        m = re.search(rf"(\d+\.\d+)\s+{key}", text)
        if m:
            out[key] = float(m.group(1))
    m = re.search(r"(\d+)\s+maximum resident set size", text)
    out["peak_rss_bytes"] = int(m.group(1)) if m else 0
    return out


def med(vals):
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def rng(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return {"n": len(vals), "median": round(float(med(vals)), 3), "min": round(float(min(vals)), 3), "max": round(float(max(vals)), 3)}


def read_run_log(path: Path) -> dict:
    txt = path.read_text(errors="replace")
    meta = parse_kv(txt, "META ")
    meas = parse_kv(txt, "MEASURED ")
    close = parse_kv(txt, "CLOSE ")
    tim = parse_time(txt)
    if not meas:
        raise RuntimeError(f"no MEASURED in {path}")
    return {"file": path.name, "meta": meta, "measured": meas, "close": close, "time": tim, "text": txt}


def summarize_runs(runs: list[dict], tag: str, engine: str) -> dict:
    metas = [r["meta"] for r in runs]
    ms = [r["measured"] for r in runs]
    ts = [r["time"] for r in runs]
    prompt_n = ms[0]["prompt_n"]
    gen_n = ms[0]["gen_n"]
    decode_steps = ms[0]["decode_steps"]
    eff_b = ms[0]["eff_b"]
    import math
    chunks = math.ceil(prompt_n / max(1, eff_b))
    fwd = chunks + decode_steps
    waits_per_call = WAITS_PER_CALL.get(tag, {}).get(engine)
    actual_waits = [m["sync_waits"] for m in ms]
    waits_ok = None
    if waits_per_call is not None:
        waits_ok = all(w == waits_per_call * fwd for w in actual_waits)
    expected_rec_arena = {"27b": 156893184, "08b": 20201472}[tag]
    if engine == "metal_g3":
        rec_ok = all(
            m.get("rec_arena_b") == expected_rec_arena
            and m.get("rec_state_uploads") == 1
            and m.get("rec_state_downloads") == 0
            and m.get("rec_core_gpu_layers", 0) > 0
            and (tag != "27b" or m.get("rec_cpu_fallbacks") == 0)
            for m in ms
        )
    else:
        rec_ok = all(
            m.get("rec_arena_b", 0) == 0
            and m.get("rec_state_uploads", 0) == 0
            and m.get("rec_state_downloads", 0) == 0
            and m.get("rec_core_gpu_layers", 0) == 0
            and m.get("rec_cpu_fallbacks", 0) == 0
            for m in ms
        )
    def vals(ds, key):
        return [d.get(key, 0) for d in ds]
    result = {
        "n": len(runs),
        "log_files": [r["file"] for r in runs],
        "prompt_n": prompt_n,
        "gen_n": gen_n,
        "decode_steps": decode_steps,
        "eff_b": eff_b,
        "prefill_chunks": chunks,
        "forward_calls": fwd,
        "prefill_tps": rng([m["prompt_n"] / (m["prefill_us"] / 1e6) for m in ms if m.get("prefill_us", 0) > 0]),
        "decode_tps": rng([m["decode_steps"] / (m["decode_us"] / 1e6) for m in ms if m.get("decode_us", 0) > 0]),
        "ttft_ms": rng([m["ttft_us"] / 1000.0 for m in ms]),
        "total_ms": rng([m["total_us"] / 1000.0 for m in ms]),
        "load_ms": rng([m["load_us"] / 1000.0 for m in metas]),
        "gpu_exec_ms": rng([m.get("gpu_exec_us", 0) / 1000.0 for m in ms]),
        "gpu_wait_ms": rng([m.get("gpu_wait_us", 0) / 1000.0 for m in ms]),
        "gpu_submit_ms": rng([m.get("gpu_submit_us", 0) / 1000.0 for m in ms]),
        "process_real_s": rng(vals(ts, "real")),
        "process_user_s": rng(vals(ts, "user")),
        "process_sys_s": rng(vals(ts, "sys")),
        "peak_rss_mib": rng([t["peak_rss_bytes"] / (1024 * 1024) for t in ts]),
        "cmd_bufs": med(vals(ms, "cmd_bufs")),
        "sync_waits": med(vals(ms, "sync_waits")),
        "dispatches": med(vals(ms, "dispatches")),
        "grouped_cmds": med(vals(ms, "grouped_cmds")),
        "graph_chains": med(vals(ms, "graph_chains")),
        "graph_saved_waits": med(vals(ms, "graph_saved_waits")),
        "graph_barriers": med(vals(ms, "graph_barriers")),
        "waits_per_forward_expected": waits_per_call,
        "waits_per_forward_actual": (med(actual_waits) / fwd) if fwd else None,
        "waits_verification_match": waits_ok,
        "arena_b": med(vals(ms, "arena_b")),
        "rec_arena_b": med(vals(ms, "rec_arena_b")),
        "total_gpu_b": med(vals(ms, "total_gpu_b")),
        "gpu_calls": med(vals(ms, "gpu_calls")),
        "mapped_b": med(vals(metas, "mapped_b")),
        "copied_b": med(vals(metas, "copied_b")),
        "nocopy_hits": med(vals(ms, "nocopy_hits")),
        "copy_hits": med(vals(ms, "copy_hits")),
        "cpu_q8_calls": med(vals(ms, "cpu_q8_calls")),
        "rec_core_gpu_layers": med(vals(ms, "rec_core_gpu_layers")),
        "rec_cpu_fallbacks": med(vals(ms, "rec_cpu_fallbacks")),
        "rec_pre_uploads": med(vals(ms, "rec_pre_uploads")),
        "rec_state_uploads": med(vals(ms, "rec_state_uploads")),
        "rec_state_downloads": med(vals(ms, "rec_state_downloads")),
        "rec_state_upload_b": med(vals(ms, "rec_state_upload_b")),
        "rec_state_download_b": med(vals(ms, "rec_state_download_b")),
        "arith_ok_all": all(int(m.get("arith_ok", 0)) == 1 for m in ms) if engine.startswith("metal") else None,
        "zero_copy_all": (
            all(int(meta.get("copied_b", -1)) == 0 and int(meta.get("mapped_b", 0)) > 0
                and int(m.get("nocopy_hits", 0)) > 0 and int(m.get("copy_hits", -1)) == 0
                for meta, m in zip(metas, ms))
            if engine.startswith("metal") else None
        ),
        "live_closed_all": all(r["close"].get("live_bufs") == 0 and r["close"].get("live_grps") == 0 for r in runs),
        "recurrent_fastpath_ok": bool(rec_ok),
        "unique_output_sequences": len({tuple(m.get("ids", [])) for m in ms}),
    }
    return result


def parse_turns(path: Path) -> dict:
    out = {}
    for ln in path.read_text(errors="replace").splitlines():
        if " TURN " not in ln:
            continue
        tag, rest = ln.split(" TURN ", 1)
        rec = {"tag": tag.strip()}
        for tok in rest.strip().split():
            if "=" not in tok:
                continue
            k, v = tok.split("=", 1)
            if k == "ids":
                rec[k] = [int(x) for x in v.split(",") if x]
            elif k in ("reason", "lbl"):
                rec[k] = v
            else:
                try:
                    rec[k] = int(v)
                except ValueError:
                    rec[k] = v
        out[rec["tag"]] = rec
    return out


def main() -> int:
    raw = {}
    for tag in ("08b", "27b"):
        p = EV / f"bench-{tag}-raw.json"
        if p.exists():
            raw[tag] = json.loads(p.read_text())
    summary = {
        "source": "recalculated directly from raw evidence/bench-*.log, cold-*.log, warm-*.log and incremental-27b-graph3-reuse-*.log by tools/recalc_summary.py",
        "accounting": {
            "prefill_tps": "prompt_n / prefill_us (engine internal warm timing)",
            "decode_tps": "decode_steps / decode_us; max_new=48 yields 47 committed decode steps",
            "ttft_ms": "engine ttft_us/1000; first generated token is emitted at end of prefill",
            "total_ms": "engine total_us/1000 (prefill + decode + host overhead)",
            "process_real_s": "/usr/bin/time -l real wall including process start and model load (median over reps)",
            "peak_rss_mib": "observed whole-process maximum RSS via /usr/bin/time -l (CPU-faulted; excludes GPU-only zero-copy mapped weight pages)",
            "gpu_exec_ms": "engine-reported Metal GPU execution time; may overlap waits/host work",
            "state_upload_bytes": "rec_state_uploads * rec_arena_b (full Conv1D-history + DeltaNet-state surfaces per upload)",
            "historical_llamacpp": "R003.F.3B evidence, not re-run; different engine (full GPU attention/DeltaNet/KV, relaxed arithmetic) and client/SSE timing class",
        },
        "models": {},
        "historical_context": {
            "label": "HISTORICAL ONLY — R003.F.3B llama.cpp Metal baseline, not re-run in R003.F.4C.3",
            "source": "experiments/r003f3b-metal-bf16-projections/evidence/llamacpp-comparison-summary.json",
            "not_rerun": True,
        },
    }
    hist_path = ROOT / "experiments/r003f3b-metal-bf16-projections/evidence/llamacpp-comparison-summary.json"
    if hist_path.exists():
        hist = json.loads(hist_path.read_text())
        summary["historical_context"]["27b"] = hist.get("27b", {})
        summary["historical_context"]["08b"] = hist.get("08b", {})
        summary["historical_context"]["metadata"] = hist.get("metadata", {})

    all_ok = True
    for tag in ("08b", "27b"):
        if not raw.get(tag):
            continue
        wls = ["w3_short", "card185", "long512"] + (["long1200"] if tag == "27b" else [])
        mres = {
            "prompt_lengths": raw[tag].get("prompt_lengths"),
            "workers": raw[tag].get("workers"),
            "context": raw[tag].get("context"),
            "max_new": raw[tag].get("max_new"),
            "host_before": raw[tag].get("host_before"),
            "host_after": raw[tag].get("host_after"),
            "table": {},
            "token_agreement": {},
        }
        for wl in wls:
            mres["table"][wl] = {}
            all_ids = set()
            run_count = 0
            for eng in ENGINES:
                logs = sorted(EV.glob(f"bench-{tag}-{eng}-{wl}-r*.log"))
                runs = [read_run_log(p) for p in logs]
                if not runs:
                    continue
                st = summarize_runs(runs, tag, eng)
                mres["table"][wl][eng] = st
                for run in runs:
                    all_ids.add(tuple(run["measured"].get("ids", [])))
                run_count += len(runs)
                if not (st["live_closed_all"] and (st["waits_verification_match"] in (True, None))
                        and st["recurrent_fastpath_ok"]):
                    all_ok = False
                if st["unique_output_sequences"] != 1:
                    all_ok = False
            mres["token_agreement"][wl] = {
                "unique_outputs": len(all_ids),
                "run_count": run_count,
                "match": len(all_ids) == 1,
            }
            if len(all_ids) != 1:
                all_ok = False
        # Cold vs warm from raw logs
        cw = {}
        for eng in ("metal_g2", "metal_g3"):
            cold_p = EV / f"cold-{tag}-{eng}-card185-r1.log"
            warm_p = EV / f"warm-{tag}-{eng}-card185-r1.log"
            if cold_p.exists() and warm_p.exists():
                c = read_run_log(cold_p)
                w = read_run_log(warm_p)
                def brief(r):
                    m = r["measured"]
                    return {
                        "log_file": r["file"],
                        "prefill_tps": round(m["prompt_n"] / (m["prefill_us"] / 1e6), 3),
                        "decode_tps": round(m["decode_steps"] / (m["decode_us"] / 1e6), 3) if m.get("decode_us") else 0,
                        "ttft_ms": round(m["ttft_us"] / 1000.0, 3),
                        "total_ms": round(m["total_us"] / 1000.0, 3),
                        "load_ms": round(r["meta"]["load_us"] / 1000.0, 3),
                        "sync_waits": m.get("sync_waits", 0),
                        "ids": m.get("ids", []),
                    }
                cb, wb = brief(c), brief(w)
                cw[eng] = {
                    "definition": "cold = first measured generate immediately after fresh process load with no execute warmup (B4C3_WARMUP=0); warm = after 2-token warmup + fb-reset (B4C3_WARMUP=1)",
                    "cold": cb,
                    "warm": wb,
                    "ids_match": cb["ids"] == wb["ids"],
                }
                if cb["ids"] != wb["ids"]:
                    all_ok = False
        mres["cold_vs_warm"] = cw

        # Incremental contrast (27B graph3)
        if tag == "27b":
            on_p = EV / "incremental-27b-graph3-reuse-on.log"
            off_p = EV / "incremental-27b-graph3-reuse-off.log"
            if on_p.exists() and off_p.exists():
                on = parse_turns(on_p)
                off = parse_turns(off_p)
                checks = {
                    "turn1_tokens_equal": on["T1"]["ids"] == off["T1"]["ids"],
                    "turn2_tokens_equal": on["T2"]["ids"] == off["T2"]["ids"],
                    "turn3_tokens_equal": on["T3"]["ids"] == off["T3"]["ids"],
                    "reuse_on_t2_incremental": on["T2"]["reused_n"] > 0 and on["T2"]["full_replay"] == 0,
                    "reuse_on_t3_incremental": on["T3"]["reused_n"] > 0 and on["T3"]["full_replay"] == 0,
                    "reuse_off_all_full": all(off[t]["full_replay"] == 1 and off[t]["reused_n"] == 0 for t in ("T1", "T2", "T3")),
                    "reuse_on_t2_prefill_faster": on["T2"]["prefill_us"] < off["T2"]["prefill_us"],
                    "reuse_on_t3_prefill_faster": on["T3"]["prefill_us"] < off["T3"]["prefill_us"],
                }
                speedups = {t: {
                    "prefill_speedup_on_vs_off": round(off[t]["prefill_us"] / max(1, on[t]["prefill_us"]), 3),
                    "total_speedup_on_vs_off": round(off[t]["total_us"] / max(1, on[t]["total_us"]), 3),
                } for t in ("T2", "T3")}
                mres["incremental"] = {
                    "raw_logs": [on_p.name, off_p.name],
                    "reuse_on": on,
                    "reuse_off": off,
                    "checks": checks,
                    "speedups": speedups,
                    "all_pass": all(checks.values()),
                }
                if not all(checks.values()):
                    all_ok = False
        summary["models"][tag] = mres

    summary["all_ok"] = bool(all_ok and "08b" in summary["models"] and "27b" in summary["models"])
    (EV / "performance-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"RECALC performance-summary.json models={list(summary['models'])} all_ok={summary['all_ok']}")
    for tag, m in summary["models"].items():
        for wl, tbl in m["table"].items():
            parts = []
            for eng in ENGINES:
                if eng in tbl:
                    s = tbl[eng]
                    parts.append(f"{eng}:{s['prefill_tps']['median']:.1f}/{s['decode_tps']['median']:.2f}w={s['sync_waits']}")
            print(f"  {tag} {wl:8s} " + " | ".join(parts))
    return 0 if summary["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
