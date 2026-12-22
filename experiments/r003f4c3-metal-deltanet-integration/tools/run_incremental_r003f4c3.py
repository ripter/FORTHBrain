#!/usr/bin/env python3
"""R003.F.4C.3 Milestone 6 — multi-turn reuse-on vs reuse-disabled contrast (27B graph=3)."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EV = EXP / "evidence"
TMP = ROOT / "build/tmp/r003f4c3"
PID_DIR = TMP / "pids"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL_27B = str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf")
R003E_WORKLOADS = ROOT / "experiments/r003e-metal-qwen27b/evidence/workloads.json"

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)


def parse_turn(line: str) -> dict:
    tag, rest = line.split(" TURN ", 1)
    out = {"tag": tag.strip()}
    for tok in rest.strip().split():
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        if k == "ids":
            out[k] = [int(x) for x in v.split(",") if x]
        elif k in ("reason", "lbl"):
            out[k] = v
        else:
            try:
                out[k] = int(v)
            except ValueError:
                out[k] = v
    return out


def run_mode(mode: str, reuse: int, p1: Path, fol: Path) -> tuple[list[dict], str]:
    env = os.environ.copy()
    env.update({
        "TMPDIR": str(TMP),
        "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "INC_MODEL": MODEL_27B,
        "INC_P1": str(p1),
        "INC_FOLLOW": str(fol),
        "INC_REUSE": str(reuse),
    })
    cmd = [GFORTH, str(EXP / "forth/incremental-driver.fs")]
    code, out = bench_pids.run_recorded(cmd, env=env, cwd=ROOT, pid_dir=PID_DIR, timeout=900,
                                        task=f"r003f4c3-inc-{mode}")
    log = EV / f"incremental-27b-graph3-{mode}.log"
    log.write_text(out)
    if code != 0:
        raise RuntimeError(f"incremental {mode} failed rc={code}: {out[-800:]}")
    turns = [parse_turn(ln) for ln in out.splitlines() if " TURN " in ln]
    if len(turns) != 3:
        raise RuntimeError(f"expected 3 turns for {mode}, got {len(turns)}: {out[-800:]}")
    if "CLOSE live_bufs=0  live_grps=0" not in out and "live_bufs=0" not in out:
        raise RuntimeError("live buffers not closed")
    return turns, str(log.relative_to(EXP))


def main() -> int:
    EV.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    tracker = bench_pids.OwnedProcessTracker(PID_DIR, task="r003f4c3-incremental")
    tracker.record_own()
    try:
        wl = json.loads(R003E_WORKLOADS.read_text())["workloads"]
        p1 = TMP / "inc-p1.ids"
        p1.write_text(" ".join(str(x) for x in wl["card185"]["token_ids"]) + "\n")
        fol = TMP / "inc-follow.ids"
        fol.write_text(" ".join(str(x) for x in wl["w3_short"]["token_ids"][:12]) + "\n")
        on_turns, on_log = run_mode("reuse-on", 1, p1, fol)
        off_turns, off_log = run_mode("reuse-off", 0, p1, fol)
        on = {t["tag"]: t for t in on_turns}
        off = {t["tag"]: t for t in off_turns}
        checks = {
            "turn1_tokens_equal": on["T1"]["ids"] == off["T1"]["ids"],
            "turn2_tokens_equal": on["T2"]["ids"] == off["T2"]["ids"],
            "turn3_tokens_equal": on["T3"]["ids"] == off["T3"]["ids"],
            "reuse_on_t1_full": on["T1"]["full_replay"] == 1 and on["T1"]["reused_n"] == 0,
            "reuse_on_t2_incremental": on["T2"]["reused_n"] > 0 and on["T2"]["full_replay"] == 0,
            "reuse_on_t3_incremental": on["T3"]["reused_n"] > 0 and on["T3"]["full_replay"] == 0,
            "reuse_off_t1_full": off["T1"]["full_replay"] == 1 and off["T1"]["reused_n"] == 0,
            "reuse_off_t2_full": off["T2"]["full_replay"] == 1 and off["T2"]["reused_n"] == 0,
            "reuse_off_t3_full": off["T3"]["full_replay"] == 1 and off["T3"]["reused_n"] == 0,
            "reuse_on_t2_prefill_faster": on["T2"]["prefill_us"] < off["T2"]["prefill_us"],
            "reuse_on_t3_prefill_faster": on["T3"]["prefill_us"] < off["T3"]["prefill_us"],
            "reuse_on_t2_total_faster": on["T2"]["total_us"] < off["T2"]["total_us"],
            "reuse_on_t3_total_faster": on["T3"]["total_us"] < off["T3"]["total_us"],
        }
        speedups = {}
        for t in ("T2", "T3"):
            speedups[t] = {
                "prefill_speedup_on_vs_off": round(off[t]["prefill_us"] / max(1, on[t]["prefill_us"]), 3),
                "total_speedup_on_vs_off": round(off[t]["total_us"] / max(1, on[t]["total_us"]), 3),
                "reused_on": on[t]["reused_n"],
                "new_on": on[t]["new_n"],
                "reused_off": off[t]["reused_n"],
                "new_off": off[t]["new_n"],
                "waits_on": on[t]["sync_waits"],
                "waits_off": off[t]["sync_waits"],
            }
        res = {
            "source": "raw logs evidence/incremental-27b-graph3-reuse-{on,off}.log",
            "model": MODEL_27B,
            "graph": "rec-deltanet (graph=3)",
            "batch": 32,
            "context": 4096,
            "raw_logs": [on_log, off_log],
            "checks": checks,
            "speedups": speedups,
            "turns_reuse_on": on_turns,
            "turns_reuse_off": off_turns,
            "all_pass": all(checks.values()),
        }
        (EV / "incremental-27b-graph3.json").write_text(json.dumps(res, indent=2) + "\n")
        print(f"INCREMENTAL_GRAPH3 all_pass={res['all_pass']} speedups={speedups}")
        for t in on_turns:
            print(f"  ON  {t['tag']} p={t['prompt_n']} reused={t['reused_n']} new={t['new_n']} "
                  f"pf={t['prefill_us']/1e3:.1f}ms total={t['total_us']/1e6:.2f}s waits={t['sync_waits']}")
        for t in off_turns:
            print(f"  OFF {t['tag']} p={t['prompt_n']} reused={t['reused_n']} new={t['new_n']} "
                  f"pf={t['prefill_us']/1e3:.1f}ms total={t['total_us']/1e6:.2f}s waits={t['sync_waits']}")
        return 0 if res["all_pass"] else 1
    finally:
        tracker.remove_own()


if __name__ == "__main__":
    sys.exit(main())
