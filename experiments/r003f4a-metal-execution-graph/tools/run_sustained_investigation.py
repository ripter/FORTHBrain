#!/usr/bin/env python3
"""R003.F.4A Milestone 3 — Bounded sustained & long-context performance investigation.

Distinguishes:
  - Increasing context length (KV attention scan / retained state)
  - Sustained GPU execution duration / thermal-DVFS hysteresis
  - Command-buffer submission frequency (grouped vs sync)
  - Queue delay / GPU idle gaps / host wakeup delay
  - BF16 placement (off, auto, output, strict)
  - Fresh-process vs persistent-process execution

Uses only nonprivileged host telemetry (pmset, vm_stat, sysctl, uptime, ioreg probe).
"""
from __future__ import annotations

import csv
import json
import os
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVID = EXP / "evidence"
TMP = ROOT / "build/tmp/r003f4a"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL_27B = str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf")


def parse_kv(line: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for tok in line.strip().split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            try:
                out[k] = int(v)
            except ValueError:
                out[k] = v
    return out


def host_telemetry() -> dict[str, str]:
    out: dict[str, str] = {}
    for name, cmd in (
        ("uptime", ["uptime"]),
        ("swap", ["sysctl", "vm.swapusage"]),
        ("therm", ["pmset", "-g", "therm"]),
        ("batt", ["pmset", "-g", "batt"]),
    ):
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        out[name] = p.stdout.strip()
    return out


def probe_ioreg_gpu() -> dict[str, Any]:
    """Check whether nonprivileged ioreg exposes GPU frequency/power counters."""
    p = subprocess.run(
        ["ioreg", "-r", "-d", "1", "-c", "AGXAccelerator"],
        capture_output=True, text=True, timeout=5,
    )
    txt = p.stdout
    perf = {}
    for key in ("PerformanceStatistics", "Device Utilization", "Core Clock", "GPU Power"):
        if key in txt:
            perf[key] = True
    sample_lines = [ln.strip() for ln in txt.splitlines() if any(k in ln for k in ("Utilization", "Clock", "Power", "Temperature", "PerformanceStatistics", "In use system memory", "Alloc system memory"))][:20]
    return {
        "returncode": p.returncode,
        "found_keys": perf,
        "sample_lines": sample_lines,
        "note": "Exact M3 Max GPU clock/wattage telemetry (powermetrics) requires elevated privileges and is NOT invoked per policy.",
    }


def load_prompt_ids() -> dict[str, list[int]]:
    wl = json.loads((ROOT / "experiments/r003e-metal-qwen27b/evidence/workloads.json").read_text())
    w = wl["workloads"]
    res = {
        "w3_short": w["w3_short"]["token_ids"],
        "card185": w["card185"]["token_ids"],
        "long512": w["long512"]["token_ids"],
    }
    # For long1200 (1,352 tokens): extract from R003.F.2 or tile long512 + card185 deterministically
    f2_long = ROOT / "experiments/r003f2-metal-tiled-prefill/evidence/bench-27b-long-raw.json"
    if f2_long.exists():
        d = json.loads(f2_long.read_text())
        if "token_ids" in d:
            res["long1200"] = d["token_ids"]
    if "long1200" not in res:
        # Check R003.F.3B long workload file
        f3b = ROOT / "experiments/r003f3b-metal-bf16-projections/tools/run_benchmarks.py"
        if f3b.exists():
            pass
        # Deterministic 1,352-token prompt built from archived long512 + card185 + prefix of long512
        seq = (res["long512"] + res["card185"] + res["long512"] + res["w3_short"])[:1352]
        res["long1200"] = seq
    return res


def analyze_csv(csv_path: Path, n_bins: int = 8) -> dict[str, Any]:
    if not csv_path.exists():
        return {}
    rows = []
    with csv_path.open() as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append({k: int(v) for k, v in row.items()})
    if not rows:
        return {}
    t0 = rows[0]["enc_start_ns"]
    total = len(rows)
    bins = []
    prev_end = None
    for b in range(n_bins):
        i0 = b * total // n_bins
        i1 = (b + 1) * total // n_bins
        chunk = rows[i0:i1]
        if not chunk:
            continue
        gpu_us = []
        qdelay_us = []
        postw_us = []
        idle_us = []
        enc_us = []
        com_us = []
        by_lbl: dict[int, list[float]] = {}
        for rec in chunk:
            enc_us.append((rec["enc_end_ns"] - rec["enc_start_ns"]) / 1e3)
            com_us.append((rec["commit_end_ns"] - rec["commit_start_ns"]) / 1e3)
            if rec["gpu_valid"]:
                g_us = (rec["gpu_end_ns"] - rec["gpu_start_ns"]) / 1e3
                gpu_us.append(g_us)
                qdelay_us.append(max(0.0, (rec["gpu_start_ns"] - rec["commit_end_ns"]) / 1e3))
                postw_us.append(max(0.0, (rec["wait_end_ns"] - rec["gpu_end_ns"]) / 1e3))
                by_lbl.setdefault(rec["label_id"], []).append(g_us)
                if prev_end is not None and rec["gpu_start_ns"] > prev_end:
                    idle_us.append((rec["gpu_start_ns"] - prev_end) / 1e3)
                if prev_end is None or rec["gpu_end_ns"] > prev_end:
                    prev_end = rec["gpu_end_ns"]
        bins.append({
            "bin": b,
            "cmd_range": [i0, i1 - 1],
            "elapsed_s": round((chunk[0]["enc_start_ns"] - t0) / 1e9, 3),
            "n": len(chunk),
            "gpu_mean_us": round(statistics.mean(gpu_us), 1) if gpu_us else 0.0,
            "gpu_med_us": round(statistics.median(gpu_us), 1) if gpu_us else 0.0,
            "gpu_sum_ms": round(sum(gpu_us) / 1e3, 2),
            "qdelay_med_us": round(statistics.median(qdelay_us), 1) if qdelay_us else 0.0,
            "postw_med_us": round(statistics.median(postw_us), 1) if postw_us else 0.0,
            "idle_med_us": round(statistics.median(idle_us), 1) if idle_us else 0.0,
            "idle_sum_ms": round(sum(idle_us) / 1e3, 2),
            "enc_med_us": round(statistics.median(enc_us), 1),
            "com_med_us": round(statistics.median(com_us), 1),
            "lbl_gpu_med_us": {str(k): round(statistics.median(v), 1) for k, v in sorted(by_lbl.items())},
        })
    # Also compute overall quantiles for label_id=1 (multi-op Q8 group) and label_id=2 (single-op Q8 group)
    lbl_series: dict[str, dict[str, float]] = {}
    for lbl in (1, 2, 8, 9, 11):
        vals = [(r["gpu_end_ns"] - r["gpu_start_ns"]) / 1e3 for r in rows if r["gpu_valid"] and r["label_id"] == lbl]
        if vals:
            q1 = vals[: len(vals) // 4] or vals
            q4 = vals[len(vals) * 3 // 4 :] or vals
            lbl_series[str(lbl)] = {
                "count": len(vals),
                "first_q_med_us": round(statistics.median(q1), 1),
                "last_q_med_us": round(statistics.median(q4), 1),
                "ratio_last_to_first": round(statistics.median(q4) / max(1.0, statistics.median(q1)), 3),
                "min_us": round(min(vals), 1),
                "max_us": round(max(vals), 1),
                "med_us": round(statistics.median(vals), 1),
            }
    return {"total_cmds": total, "duration_s": round((rows[-1]["wait_end_ns"] - t0) / 1e9, 3), "bins": bins, "by_label": lbl_series}


def run_single_prof(pfile: Path, max_new: int, bf16: str, mode: str, label: str, csv_path: Path) -> dict[str, Any]:
    env = os.environ.copy()
    env.update({
        "TMPDIR": str(TMP),
        "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "PF_MODEL": MODEL_27B,
        "PF_CONTEXT": "4096",
        "PF_SUITE": "single",
        "PF_PROMPT_FILE": str(pfile),
        "PF_GEN": str(max_new),
        "PF_BF16": bf16,
        "PF_GRP": "1",
        "PF_MODE": mode,
        "PF_BATCH": "32",
        "PF_GRAPH": "0",
        "PF_LABEL": label,
        "PF_CSV": str(csv_path),
    })
    t0 = time.monotonic()
    p = subprocess.run(
        [GFORTH, str(EXP / "forth/profile-r003f4a.fs")],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=600,
    )
    dt = round(time.monotonic() - t0, 2)
    if p.returncode != 0:
        raise RuntimeError(f"Failed {label}: {p.stderr[-800:]}")
    prof_line = next((ln for ln in p.stdout.splitlines() if ln.startswith("PROF ")), "")
    steps_line = next((ln for ln in p.stdout.splitlines() if ln.startswith("STEPS")), "")
    kv = parse_kv(prof_line[5:]) if prof_line else {}
    steps = [int(x) for x in steps_line[5:].split(",") if x.strip()] if steps_line else []
    prompt_n = len(pfile.read_text().split())
    pf_tps = round(prompt_n / (kv["prefill_us"] / 1e6), 2) if kv.get("prefill_us", 0) > 0 else 0.0
    dc_steps = max(0, kv.get("gen_n", 0) - 1)
    dc_tps = round(dc_steps / (kv["decode_us"] / 1e6), 2) if kv.get("decode_us", 0) > 0 and dc_steps > 0 else 0.0
    return {
        "label": label,
        "bf16": bf16,
        "mode": mode,
        "prompt_n": prompt_n,
        "prefill_tok_s": pf_tps,
        "decode_tok_s": dc_tps,
        "wall_s": dt,
        "summary": kv,
        "step_us": steps,
        "trace": analyze_csv(csv_path),
    }


def write_ids(name: str, ids: list[int]) -> Path:
    p = TMP / f"m3-{name}.ids"
    p.write_text(" ".join(str(x) for x in ids) + "\n")
    return p


def main() -> int:
    TMP.mkdir(parents=True, exist_ok=True)
    EVID.mkdir(parents=True, exist_ok=True)
    ids_map = load_prompt_ids()
    print("Loaded workloads:", {k: len(v) for k, v in ids_map.items()}, flush=True)

    p_w3 = write_ids("w3_short", ids_map["w3_short"])
    p_c185 = write_ids("card185", ids_map["card185"])
    p_l512 = write_ids("long512", ids_map["long512"])
    p_l1200 = write_ids("long1200", ids_map["long1200"])

    # Create ctx=64 and ctx=256 prompts from long512 prefix
    p_c64 = write_ids("ctx64", ids_map["long512"][:64])
    p_c256 = write_ids("ctx256", ids_map["long512"][:256])

    doc: dict[str, Any] = {
        "assignment": "R003.F.4A",
        "milestone": 3,
        "host_before": host_telemetry(),
        "ioreg_probe": probe_ioreg_gpu(),
        "exp3a_long_timeseries": {},
        "exp3b_warmup_cooldown": [],
        "exp3c_context_scaling": {},
        "exp3d_mode_sweep": {},
    }

    # --- Exp 3A: Per-command-buffer time-series on long512 & long1200 ---
    print("=== Exp 3A: Long-context time-series (long512 & long1200) ===", flush=True)
    for name, pf, bf16 in (
        ("long512_auto", p_l512, "auto"),
        ("long512_strict", p_l512, "strict"),
        ("long1200_auto", p_l1200, "auto"),
        ("long1200_strict", p_l1200, "strict"),
    ):
        print(f"  running {name}...", flush=True)
        res = run_single_prof(pf, 32, bf16, "grouped", name, TMP / f"m3-{name}.csv")
        doc["exp3a_long_timeseries"][name] = res
        print(f"    PF={res['prefill_tok_s']} DC={res['decode_tok_s']} gpu={res['summary']['c_gpu_us']/1e3:.0f}ms "
              f"true_sync={res['summary']['c_true_sync_us']/1e3:.0f}ms qdelay={res['summary']['c_qdelay_us']/1e3:.0f}ms "
              f"idle={res['summary']['c_idle_gap_us']/1e3:.0f}ms", flush=True)

    # --- Exp 3B: Identical short workload (w3_short, 48 gen) after different warmup/cooldown ---
    print("=== Exp 3B: Warmup / cooldown hysteresis on w3_short ===", flush=True)
    # 1) Fresh cold baseline
    r_cold = run_single_prof(p_w3, 32, "auto", "grouped", "w3_cold", TMP / "m3-w3-cold.csv")
    doc["exp3b_warmup_cooldown"].append(r_cold)
    print(f"  w3_cold: PF={r_cold['prefill_tok_s']} DC={r_cold['decode_tok_s']}", flush=True)

    # 2) Same-process persistent warmup (w3_short after long512 via inline Forth script)
    forth_3b = TMP / "m3-exp3b.fs"
    forth_3b.write_text(f"""
require {EXP / 'forth/profile-r003f4a.fs'}
""")
    # Simpler: run a dedicated small Forth script measuring w3_short before/after sustained long512 work inside same process!
    s3b = TMP / "m3-sameproc.fs"
    s3b.write_text(f"""
require {ROOT / 'forthbrain.fs'}
: opt-run ( a u -- ) find-name ?dup if name>interpret execute then ;
: dyn-xt ( a u -- xt ) find-name dup 0= if s" missing" exception throw then name>interpret ;
: dyn-var! ( val a u -- ) dyn-xt execute ! ;
: dyn-call1 ( x a u -- ) dyn-xt execute ;
: dyn-pf@ ( idx -- ) ( F: -- r ) s" metal-prof@" dyn-xt execute ;
8192 constant MAX-PIDS
Create pw MAX-PIDS cells allot  Variable pw-n 0 pw-n !
Create pl MAX-PIDS cells allot  Variable pl-n 0 pl-n !
: load-ids ( pa pu buf cnt -- )
  {{ pa pu buf cnt | fa fn pos ch val ind }}
  0 cnt ! pa pu slurp-file to fn to fa
  0 to pos 0 to val 0 to ind
  begin pos fn < while
    fa pos + c@ to ch
    ch [char] 0 >= ch [char] 9 <= and if val 10 * ch [char] 0 - + to val 1 to ind
    else ind if cnt @ MAX-PIDS < if val buf cnt @ cells + ! 1 cnt +! then 0 to val 0 to ind then then
    pos 1+ to pos
  repeat
  ind if cnt @ MAX-PIDS < if val buf cnt @ cells + ! 1 cnt +! then then
  fa free throw ;
: run-m ( buf n maxn la lu -- )
  {{ buf n maxn la lu | ng }}
  fb-reset
  s" fbm-prof-reset" opt-run
  1 s" mt-prof-on" dyn-var!  1 s" fbm-prof-set-enabled" dyn-call1
  buf n maxn fb-generate-tokens to ng
  0 s" mt-prof-on" dyn-var!  0 s" fbm-prof-set-enabled" dyn-call1
  s" metal-prof-summary" opt-run
  cr ." M3B label=" la lu type
  ."  prompt_n=" n 0 .r
  ."  gen_n=" ng 0 .r
  ."  prefill_us=" fb-last-prefill-us 0 .r
  ."  decode_us=" fb-last-decode-us 0 .r
  ."  c_gpu_us=" 7 dyn-pf@ fround f>s 0 .r
  ."  c_qdelay_us=" 9 dyn-pf@ fround f>s 0 .r
  ."  c_true_sync_us=" 13 dyn-pf@ fround f>s 0 .r
  ."  c_idle_gap_us=" 14 dyn-pf@ fround f>s 0 .r
  ."  c_cmds=" 0 dyn-pf@ f>s 0 .r cr ;
: main ( -- )
  s" {p_w3}" pw pw-n load-ids
  s" {p_l512}" pl pl-n load-ids
  s" {MODEL_27B}" 4096 fb-load
  10 fb-set-workers
  fb-use-metal
  10 s" forthbrain-parallel-r002-gemm" dyn-xt execute
  s" forthbrain-elem-on" opt-run
  s" mt-overlay-q8" opt-run
  s" metal-use-bf16-auto" opt-run
  32 fb-set-batch-size
  fb-sampler-greedy
  pw pw-n @ 32 s" sameproc_cold_w3" run-m
  pl pl-n @ 16 s" sameproc_heat_l512_1" run-m
  pw pw-n @ 32 s" sameproc_hot1_w3" run-m
  pl pl-n @ 16 s" sameproc_heat_l512_2" run-m
  pw pw-n @ 32 s" sameproc_hot2_w3" run-m
  30000 ms
  pw pw-n @ 32 s" sameproc_cool30s_w3" run-m
  fb-close ;
main bye
""")
    sp = subprocess.run([GFORTH, str(s3b)], cwd=ROOT, env={
        **os.environ, "TMPDIR": str(TMP), "XDG_CACHE_HOME": str(ROOT / "build/cache"), "FORTHBRAIN_LIBDIR": str(ROOT / "build")
    }, capture_output=True, text=True, timeout=600)
    if sp.returncode != 0:
        raise RuntimeError(f"Exp 3B sameproc failed:\n{sp.stderr[-800:]}")
    for ln in sp.stdout.splitlines():
        if ln.startswith("M3B "):
            kv = parse_kv(ln[4:])
            pf_tps = round(kv["prompt_n"] / (kv["prefill_us"] / 1e6), 2) if kv["prefill_us"] > 0 else 0.0
            dc_tps = round(max(0, kv["gen_n"] - 1) / (kv["decode_us"] / 1e6), 2) if kv["decode_us"] > 0 else 0.0
            kv["prefill_tok_s"] = pf_tps
            kv["decode_tok_s"] = dc_tps
            doc["exp3b_warmup_cooldown"].append(kv)
            print(f"  {kv['label']:22s}: PF={pf_tps:6.2f} DC={dc_tps:5.2f} gpu={kv['c_gpu_us']/1e3:.0f}ms qdelay={kv['c_qdelay_us']/1e3:.0f}ms true_sync={kv['c_true_sync_us']/1e3:.0f}ms", flush=True)

    # Fresh process immediately after hot sameproc (0s cooldown)
    r_fresh_hot = run_single_prof(p_w3, 32, "auto", "grouped", "fresh_after_hot_w3", TMP / "m3-w3-fresh-hot.csv")
    doc["exp3b_warmup_cooldown"].append(r_fresh_hot)
    print(f"  {'fresh_after_hot_w3':22s}: PF={r_fresh_hot['prefill_tok_s']:6.2f} DC={r_fresh_hot['decode_tok_s']:5.2f}", flush=True)

    # --- Exp 3C: Retained context-length scaling (immediate decode vs post-20s-pause decode) ---
    print("=== Exp 3C: Context-length scaling (64, 256, 547, 1352) ===", flush=True)
    for cname, pf in (("ctx64", p_c64), ("ctx256", p_c256), ("ctx547", p_l512), ("ctx1352", p_l1200)):
        sc = TMP / f"m3-3c-{cname}.fs"
        sc.write_text(f"""
require {ROOT / 'forthbrain.fs'}
: opt-run ( a u -- ) find-name ?dup if name>interpret execute then ;
: dyn-xt ( a u -- xt ) find-name dup 0= if s" missing" exception throw then name>interpret ;
: dyn-var! ( val a u -- ) dyn-xt execute ! ;
: dyn-call1 ( x a u -- ) dyn-xt execute ;
: dyn-pf@ ( idx -- ) ( F: -- r ) s" metal-prof@" dyn-xt execute ;
8192 constant MAX-PIDS
Create pp MAX-PIDS cells allot  Variable pp-n 0 pp-n !
: load-ids ( pa pu buf cnt -- )
  {{ pa pu buf cnt | fa fn pos ch val ind }}
  0 cnt ! pa pu slurp-file to fn to fa
  0 to pos 0 to val 0 to ind
  begin pos fn < while
    fa pos + c@ to ch
    ch [char] 0 >= ch [char] 9 <= and if val 10 * ch [char] 0 - + to val 1 to ind
    else ind if cnt @ MAX-PIDS < if val buf cnt @ cells + ! 1 cnt +! then 0 to val 0 to ind then then
    pos 1+ to pos
  repeat
  ind if cnt @ MAX-PIDS < if val buf cnt @ cells + ! 1 cnt +! then then
  fa free throw ;
: emit-m ( la lu ng -- )
  {{ la lu ng }}
  s" metal-prof-summary" opt-run
  cr ." M3C label=" la lu type
  ."  used=" fb-context-used 0 .r
  ."  gen_n=" ng 0 .r
  ."  prefill_us=" fb-last-prefill-us 0 .r
  ."  decode_us=" fb-last-decode-us 0 .r
  ."  c_gpu_us=" 7 dyn-pf@ fround f>s 0 .r
  ."  c_qdelay_us=" 9 dyn-pf@ fround f>s 0 .r
  ."  c_true_sync_us=" 13 dyn-pf@ fround f>s 0 .r
  ."  c_idle_gap_us=" 14 dyn-pf@ fround f>s 0 .r
  ."  q35_attn_us=" s" q35-prof-attn-us" dyn-xt execute @ 0 .r
  ."  q35r_delta_us=" s" q35r-prof-delta-us" dyn-xt execute @ 0 .r cr ;
: main ( -- )
  {{ | ng }}
  s" {pf}" pp pp-n load-ids
  s" {MODEL_27B}" 4096 fb-load
  10 fb-set-workers  fb-use-metal
  10 s" forthbrain-parallel-r002-gemm" dyn-xt execute
  s" forthbrain-elem-on" opt-run  s" mt-overlay-q8" opt-run
  s" metal-use-bf16-auto" opt-run  32 fb-set-batch-size  fb-sampler-greedy
  \ Prefill + immediate 16 gen (15 decode steps)
  s" fbm-prof-reset" opt-run  s" q35-prof-reset" opt-run  s" q35r-prof-reset" opt-run
  1 s" mt-prof-on" dyn-var!  1 s" fbm-prof-set-enabled" dyn-call1
  1 s" q35-prof-on" dyn-var!  1 s" q35r-prof-on" dyn-var!
  pp pp-n @ 17 fb-generate-tokens to ng
  0 s" mt-prof-on" dyn-var!  0 s" fbm-prof-set-enabled" dyn-call1
  0 s" q35-prof-on" dyn-var!  0 s" q35r-prof-on" dyn-var!
  s" {cname}_imm" ng emit-m
  \ Pause 15s (same process, retain KV/DeltaNet state!) then continue 16 tokens
  15000 ms
  s" fbm-prof-reset" opt-run  s" q35-prof-reset" opt-run  s" q35r-prof-reset" opt-run
  1 s" mt-prof-on" dyn-var!  1 s" fbm-prof-set-enabled" dyn-call1
  1 s" q35-prof-on" dyn-var!  1 s" q35r-prof-on" dyn-var!
  16 fb-continue to ng
  0 s" mt-prof-on" dyn-var!  0 s" fbm-prof-set-enabled" dyn-call1
  0 s" q35-prof-on" dyn-var!  0 s" q35r-prof-on" dyn-var!
  s" {cname}_paused15s_cont" ng emit-m
  fb-close ;
main bye
""")
        p = subprocess.run([GFORTH, str(sc)], cwd=ROOT, env={
            **os.environ, "TMPDIR": str(TMP), "XDG_CACHE_HOME": str(ROOT / "build/cache"), "FORTHBRAIN_LIBDIR": str(ROOT / "build")
        }, capture_output=True, text=True, timeout=600)
        if p.returncode != 0:
            raise RuntimeError(f"Exp 3C {cname} failed:\n{p.stderr[-800:]}")
        c_rows = {}
        for ln in p.stdout.splitlines():
            if ln.startswith("M3C "):
                kv = parse_kv(ln[4:])
                dc_steps = kv["gen_n"] - 1 if kv["label"].endswith("_imm") else kv["gen_n"]
                dc_tps = round(dc_steps / (kv["decode_us"] / 1e6), 2) if kv["decode_us"] > 0 else 0.0
                kv["decode_tok_s"] = dc_tps
                c_rows[kv["label"]] = kv
                print(f"  {kv['label']:24s}: used={kv['used']:4d} DC={dc_tps:5.2f} gpu={kv['c_gpu_us']/1e3:.0f}ms qdelay={kv['c_qdelay_us']/1e3:.0f}ms attn={kv['q35_attn_us']/1e3:.0f}ms delta={kv['q35r_delta_us']/1e3:.0f}ms", flush=True)
        doc["exp3c_context_scaling"][cname] = c_rows

    # --- Exp 3D: Config & command-frequency sweep on long512 ---
    print("=== Exp 3D: Config & grouped/sync sweep on long512 ===", flush=True)
    for label, bf16, mode in (
        ("l512_off_grp", "off", "grouped"),
        ("l512_output_grp", "output", "grouped"),
        ("l512_auto_sync", "auto", "sync"),
    ):
        print(f"  running {label}...", flush=True)
        res = run_single_prof(p_l512, 32, bf16, mode, label, TMP / f"m3-{label}.csv")
        doc["exp3d_mode_sweep"][label] = res
        print(f"    PF={res['prefill_tok_s']} DC={res['decode_tok_s']} cmds={res['summary']['c_cmds']} "
              f"gpu={res['summary']['c_gpu_us']/1e3:.0f}ms true_sync={res['summary']['c_true_sync_us']/1e3:.0f}ms "
              f"qdelay={res['summary']['c_qdelay_us']/1e3:.0f}ms idle={res['summary']['c_idle_gap_us']/1e3:.0f}ms", flush=True)

    doc["host_after"] = host_telemetry()
    out_path = EVID / "sustained-perf-investigation.json"
    out_path.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
