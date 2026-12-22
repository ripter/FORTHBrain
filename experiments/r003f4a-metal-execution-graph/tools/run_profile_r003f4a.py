#!/usr/bin/env python3
"""R003.F.4A Milestone 2 — Non-wrapping overlap-aware baseline profiler."""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVID = EXP / "evidence"
TMP = ROOT / "build/tmp/r003f4a"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL_27B = str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf")


def parse_kv(line: str) -> dict[str, str]:
    out = {}
    for tok in line.strip().split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


def parse_num_dict(kv: dict[str, str]) -> dict:
    res: dict = {}
    for k, v in kv.items():
        try:
            res[k] = int(v)
        except ValueError:
            res[k] = v
    return res


def main() -> int:
    TMP.mkdir(parents=True, exist_ok=True)
    EVID.mkdir(parents=True, exist_ok=True)

    # Reuse exact historical card185 prompt token IDs from R003.E
    wl_path = ROOT / "experiments/r003e-metal-qwen27b/evidence/workloads.json"
    wl = json.loads(wl_path.read_text())
    card_ids = wl["workloads"]["card185"]["token_ids"] if "workloads" in wl else wl["card185"]["token_ids"]
    pfile = TMP / "card185.ids"
    pfile.write_text(" ".join(str(x) for x in card_ids) + "\n")

    env_base = os.environ.copy()
    env_base.update({
        "TMPDIR": str(TMP),
        "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
    })

    # 1. Profiler invariance & overhead verification
    print("=== Running profile-verify-r003f4a.fs (27B) ===", flush=True)
    env_v = env_base.copy()
    env_v["PV_MODEL"] = MODEL_27B
    pv = subprocess.run(
        [GFORTH, str(EXP / "forth/profile-verify-r003f4a.fs")],
        cwd=ROOT, env=env_v, capture_output=True, text=True, timeout=300,
    )
    print(pv.stdout)
    if pv.returncode != 0:
        print(pv.stderr)
        return 1
    (EVID / "profile-verify-27b.log").write_text(pv.stdout + "\n--- STDERR ---\n" + pv.stderr)
    verify_line = next((ln for ln in pv.stdout.splitlines() if ln.startswith("PROF_VERIFY_PASS")), "")
    verify_kv = parse_num_dict(parse_kv(verify_line.replace("PROF_VERIFY_PASS ", "")))

    # 2. Baseline profile across auto, output, strict, off (all graph=0)
    results = {}
    for bf16 in ("auto", "output", "strict", "off"):
        print(f"=== Baseline profile: bf16={bf16} (eff_b=32, non-wrapping) ===", flush=True)
        csv_path = TMP / f"trace-baseline-{bf16}.csv"
        env = env_base.copy()
        env.update({
            "PF_MODEL": MODEL_27B,
            "PF_PROMPT_FILE": str(pfile),
            "PF_BF16": bf16,
            "PF_GRP": "1",
            "PF_BATCH": "32",
            "PF_GRAPH": "0",
            "PF_SUITE": "baseline",
            "PF_CSV": str(csv_path),
        })
        p = subprocess.run(
            [GFORTH, str(EXP / "forth/profile-r003f4a.fs")],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=600,
        )
        log = p.stdout + "\n--- STDERR ---\n" + p.stderr
        (EVID / f"profile-baseline-{bf16}.log").write_text(log)
        if p.returncode != 0:
            print(f"FAILED bf16={bf16}:\n{log[-1000:]}")
            return 1
        rows = {}
        for ln in p.stdout.splitlines():
            if ln.startswith("PROF "):
                kv = parse_num_dict(parse_kv(ln[5:]))
                rows[kv["label"]] = kv
                print(f"  {kv['label']:15s} eff_b={kv['eff_b']:2d} wall={kv['wall_us']/1e3:7.1f}ms "
                      f"gpu={kv['c_gpu_us']/1e3:6.1f}ms true_sync={kv['c_true_sync_us']/1e3:6.1f}ms "
                      f"idle_gap={kv['c_idle_gap_us']/1e3:6.1f}ms wait={kv['c_wait_us']/1e3:6.1f}ms "
                      f"cmds={kv['c_cmds']} disp={kv['c_disp']}")
        # Compute pure decode16 = p16_plus_d16 - p16_only
        p16 = rows["p16_only"]
        pd = rows["p16_plus_d16"]
        d16 = {}
        for k, v in pd.items():
            if isinstance(v, int) and k in p16 and isinstance(p16[k], int) and (k.endswith("_us") or k in ("c_cmds", "c_disp", "c_bar", "c_ul_b", "c_dl_b", "c_gpu_valid", "bf16_gpu", "bf16_cpu", "cmd_bufs", "sync_waits", "dispatches")):
                d16[k] = v - p16[k]
        d16["wall_us"] = pd["decode_us"]
        rows["decode16_net"] = d16
        print(f"  {'decode16_net':15s} wall={d16['wall_us']/1e3:7.1f}ms "
              f"gpu={d16['c_gpu_us']/1e3:6.1f}ms true_sync={d16['c_true_sync_us']/1e3:6.1f}ms "
              f"idle_gap={d16['c_idle_gap_us']/1e3:6.1f}ms wait={d16['c_wait_us']/1e3:6.1f}ms "
              f"cmds={d16['c_cmds']} disp={d16['c_disp']}")
        results[bf16] = rows

    doc = {
        "assignment": "R003.F.4A",
        "milestone": 2,
        "graph_mode": 0,
        "prompt": "card185 (166 tokens)",
        "verify": verify_kv,
        "profiles": results,
    }
    (EVID / "profile-baseline-27b.json").write_text(json.dumps(doc, indent=2) + "\n")
    print(f"Wrote {EVID / 'profile-baseline-27b.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
