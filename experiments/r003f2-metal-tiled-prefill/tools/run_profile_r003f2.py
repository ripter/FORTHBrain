#!/usr/bin/env python3
"""Run 27B per-operation profile: opt_f1 (B=16), opt (B=16), opt (B=32)."""
from __future__ import annotations
import importlib.util
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"
TMP = ROOT / "build/tmp/r003f2"
PID_DIR = TMP / "pids"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL_27B = os.environ.get("FORTHBRAIN_QWEN38_27B", str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"))
Q8_BYTES_27B = 24_624_660_480

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)


def parse_kv(ln: str) -> dict:
    d = {}
    for tok in ln[len("PROF "):].strip().split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            try:
                d[k] = int(v)
            except ValueError:
                d[k] = v
    return d


def run_cfg(tag: str, kern: str, batch: int) -> list[dict]:
    env = os.environ.copy()
    env.pop("FORTHBRAIN_METAL_FAIL", None)
    env.update({
        "TMPDIR": str(TMP),
        "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "PF_MODEL": MODEL_27B,
        "PF_KERNEL": kern,
        "PF_BATCH": str(batch),
        "FORTHBRAIN_METAL_KERNEL": kern,
        "FORTHBRAIN_METAL_WEIGHT_MODE": "nocopy",
    })
    code, out = bench_pids.run_recorded(
        [GFORTH, str(EXP / "forth/profile-27b-r003f2.fs")],
        env=env, cwd=ROOT, pid_dir=PID_DIR, timeout=300, task=f"r003f2-prof-{tag}",
    )
    (EVIDENCE / f"profile-27b-{tag}.log").write_text(out)
    assert code == 0, f"profile {tag} failed:\n{out[-1500:]}"
    return [parse_kv(ln) for ln in out.splitlines() if ln.startswith("PROF ")]


def enrich(row: dict) -> dict:
    st = row["steps"]
    bs = row["batch"]
    r = dict(row)
    r["wall_ms_per_tok"] = round(row["wall_us"] / 1e3 / st, 2)
    r["tok_per_s"] = round(st / (row["wall_us"] / 1e6), 2)
    r["gpu_exec_ms_per_tok"] = round(row["gpu_exec_us"] / 1e3 / st, 2)
    r["gpu_wait_ms_per_tok"] = round(row["gpu_wait_us"] / 1e3 / st, 2)
    r["gpu_sub_ms_per_tok"] = round(row["gpu_sub_us"] / 1e3 / st, 2)
    r["sync_bubble_ms_per_tok"] = round((row["gpu_wait_us"] - row["gpu_exec_us"]) / 1e3 / st, 2)
    if "decode" in row["label"]:
        r["effective_q8_gbps"] = round((Q8_BYTES_27B * st / 1e9) / (row["gpu_exec_us"] / 1e6), 2)
    else:
        chunks = (st + bs - 1) // bs
        r["chunks"] = chunks
        r["logical_weight_single_pass_gbps"] = round((Q8_BYTES_27B * chunks / 1e9) / (row["gpu_exec_us"] / 1e6), 2)
    return r


def main() -> int:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    res = {}
    for tag, kern, bs in [
        ("opt_f1_b16", "opt_f1", 16),
        ("opt_b16", "opt", 16),
        ("opt_b32", "opt", 32),
    ]:
        print(f"Profiling 27B {tag} ...", flush=True)
        rows = [enrich(r) for r in run_cfg(tag, kern, bs)]
        res[tag] = {r["label"]: r for r in rows}
        for r in rows:
            print(f"  {tag:12s} {r['label']:15s}: {r['wall_ms_per_tok']:6.2f} ms/tok ({r['tok_per_s']:5.2f} tok/s) "
                  f"gpu_exec={r['gpu_exec_ms_per_tok']:6.2f}ms wait={r['gpu_wait_ms_per_tok']:6.2f}ms "
                  f"cmds={r['gpu_cmds']}", flush=True)
    (EVIDENCE / "profile-27b-comparison.json").write_text(json.dumps(res, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
