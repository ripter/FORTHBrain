#!/usr/bin/env python3
"""R003.F.4A Phase B — Corrected eff_b=32 profile with graph=1 vs graph=0 baseline."""
from __future__ import annotations
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVID = EXP / "evidence"
TMP = ROOT / "build/tmp/r003f4a"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL_27B = str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf")


def parse_kv(line: str) -> dict:
    out = {}
    for tok in line.strip().split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            try:
                out[k] = int(v)
            except ValueError:
                out[k] = v
    return out


def main() -> int:
    TMP.mkdir(parents=True, exist_ok=True)
    wl = json.loads((ROOT / "experiments/r003e-metal-qwen27b/evidence/workloads.json").read_text())
    card_ids = wl["workloads"]["card185"]["token_ids"]
    pfile = TMP / "card185.ids"
    pfile.write_text(" ".join(str(x) for x in card_ids) + "\n")

    env_base = os.environ.copy()
    env_base.update({
        "TMPDIR": str(TMP),
        "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
    })

    results = {}
    for bf16 in ("auto", "strict"):
        print(f"=== Graph profile: bf16={bf16} graph=1 (eff_b=32) ===", flush=True)
        csv_path = TMP / f"trace-graph-{bf16}.csv"
        env = env_base.copy()
        env.update({
            "PF_MODEL": MODEL_27B,
            "PF_PROMPT_FILE": str(pfile),
            "PF_BF16": bf16,
            "PF_GRP": "1",
            "PF_BATCH": "32",
            "PF_GRAPH": "1",
            "PF_SUITE": "baseline",
            "PF_CSV": str(csv_path),
        })
        p = subprocess.run(
            [GFORTH, str(EXP / "forth/profile-r003f4a.fs")],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=600,
        )
        log = p.stdout + "\n--- STDERR ---\n" + p.stderr
        (EVID / f"profile-graph-{bf16}.log").write_text(log)
        if p.returncode != 0:
            print(f"FAILED bf16={bf16}:\n{log[-1000:]}")
            return 1
        rows = {}
        for ln in p.stdout.splitlines():
            if ln.startswith("PROF "):
                kv = parse_kv(ln[5:])
                rows[kv["label"]] = kv
        results[bf16] = rows
        d = rows["p16_plus_d16"]
        p0 = rows["p16_only"]
        print(f"  {bf16} d16_net wall={(d['wall_us']-p0['wall_us'])/1e3:.1f}ms "
              f"gpu={(d['c_gpu_us']-p0['c_gpu_us'])/1e3:.1f}ms "
              f"sync={(d['c_true_sync_us']-p0['c_true_sync_us'])/1e3:.1f}ms "
              f"cmds={d['c_cmds']-p0['c_cmds']} "
              f"dl={(d['c_dl_b']-p0['c_dl_b'])/1e6:.2f}MB "
              f"ul={(d['c_ul_b']-p0['c_ul_b'])/1e6:.2f}MB")

    (EVID / "profile-graph-27b.json").write_text(json.dumps(results, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
