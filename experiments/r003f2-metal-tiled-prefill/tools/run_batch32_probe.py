#!/usr/bin/env python3
"""R003.F.2 Section 8 — Run standalone B=16 vs B=32 whole-model feasibility probe."""
from __future__ import annotations
import importlib.util
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"
TMP = ROOT / "build/tmp/r003f2"
PID_DIR = TMP / "pids"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL_27B = os.environ.get("FORTHBRAIN_QWEN38_27B", str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"))
MODEL_08B = os.environ.get("FORTHBRAIN_QWEN35_08B", str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"))
R003E_WORKLOADS = ROOT / "experiments/r003e-metal-qwen27b/evidence/workloads.json"

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)


def parse_kv(out: str, prefix: str) -> dict:
    for ln in out.splitlines():
        if ln.startswith(prefix):
            d = {}
            for tok in ln[len(prefix):].strip().split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    try:
                        d[k] = int(v)
                    except ValueError:
                        d[k] = v
            return d
    return {}


def main() -> int:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    bdir = TMP / "b32"
    bdir.mkdir(parents=True, exist_ok=True)
    r3e = json.loads(R003E_WORKLOADS.read_text())
    results = []
    # Use exact 27B workloads (card185=166t, long512=547t) and also a 166t prefix for 0.8B
    for wl in ["card185", "long512"]:
        ids = r3e["workloads"][wl]["token_ids"]
        ids_file = bdir / f"{wl}.ids"
        ids_file.write_text(" ".join(str(x) for x in ids) + "\n")
        pair_out = {}
        for bs in [16, 32]:
            out_f = bdir / f"27b-{wl}-b{bs}.f32"
            env = os.environ.copy()
            env.pop("FORTHBRAIN_METAL_FAIL", None)
            env.update({
                "TMPDIR": str(TMP),
                "XDG_CACHE_HOME": str(ROOT / "build/cache"),
                "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
                "B32_MODEL": MODEL_27B,
                "B32_IDS": str(ids_file),
                "B32_OUT": str(out_f),
                "B32_BATCH": str(bs),
                "B32_WORKERS": "10",
                "B32_TAG": f"27b_{wl}_b{bs}",
                "FORTHBRAIN_METAL_WEIGHT_MODE": "nocopy",
                "FORTHBRAIN_METAL_KERNEL": "opt",
            })
            t0 = time.monotonic()
            code, out = bench_pids.run_recorded(
                [GFORTH, str(EXP / "forth/batch32-probe.fs")],
                env=env, cwd=ROOT, pid_dir=PID_DIR, timeout=300,
                task=f"r003f2-b32-27b-{wl}-b{bs}",
            )
            dt = time.monotonic() - t0
            assert code == 0, f"b32 {wl} b{bs} failed:\n{out[-1200:]}"
            row = parse_kv(out, "B32ROW ")
            inc = parse_kv(out, "B32INC ")
            np_tok = row["np"]
            pt = row["prefill_us"]
            row["prefill_tps"] = round(np_tok / (pt / 1e6), 2) if pt > 0 else 0.0
            row["gpu_exec_ms_per_tok"] = round((row["gpu_exec_us"] / np_tok) / 1e3, 2)
            row["gpu_wait_ms_per_tok"] = round((row["gpu_wait_us"] / np_tok) / 1e3, 2)
            row["wall_s"] = round(dt, 2)
            row["inc"] = inc
            row["clean"] = ("B32DONE live_bufs=0 live_grps=0" in out)
            pair_out[bs] = (row, out_f)
            print(f"  27b {wl:8s} B={bs:2d}: eff={row['eff_batch']} prefill={row['prefill_tps']:5.2f} tok/s  "
                  f"gpu_exec={row['gpu_exec_ms_per_tok']:5.2f} ms/t  cmds={row['gpu_cmds']}  "
                  f"scratch={row['batch_scratch']/1e6:.2f} MB  inc={inc.get('reason')}/{inc.get('reused')}", flush=True)
            results.append(row)
        eq = (pair_out[16][1].read_bytes() == pair_out[32][1].read_bytes())
        print(f"  27b {wl:8s} B=32 vs B=16 byte_identical={eq}")
        pair_out[32][0]["byte_identical_vs_b16"] = eq

    # 0.8B card185 probe using safe token IDs (< 150000)
    ids_08b = [min(x, 100000) for x in r3e["workloads"]["card185"]["token_ids"]]
    ids_file_08b = bdir / "08b_card185.ids"
    ids_file_08b.write_text(" ".join(str(x) for x in ids_08b) + "\n")
    pair08 = {}
    for bs in [16, 32]:
        out_f = bdir / f"08b-card185-b{bs}.f32"
        env = os.environ.copy()
        env.pop("FORTHBRAIN_METAL_FAIL", None)
        env.update({
            "TMPDIR": str(TMP),
            "XDG_CACHE_HOME": str(ROOT / "build/cache"),
            "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
            "B32_MODEL": MODEL_08B,
            "B32_IDS": str(ids_file_08b),
            "B32_OUT": str(out_f),
            "B32_BATCH": str(bs),
            "B32_WORKERS": "8",
            "B32_TAG": f"08b_card185_b{bs}",
            "FORTHBRAIN_METAL_WEIGHT_MODE": "nocopy",
            "FORTHBRAIN_METAL_KERNEL": "opt",
        })
        code, out = bench_pids.run_recorded(
            [GFORTH, str(EXP / "forth/batch32-probe.fs")],
            env=env, cwd=ROOT, pid_dir=PID_DIR, timeout=180,
            task=f"r003f2-b32-08b-b{bs}",
        )
        assert code == 0, f"b32 08b b{bs} failed:\n{out[-1200:]}"
        row = parse_kv(out, "B32ROW ")
        inc = parse_kv(out, "B32INC ")
        np_tok = row["np"]
        pt = row["prefill_us"]
        row["prefill_tps"] = round(np_tok / (pt / 1e6), 2) if pt > 0 else 0.0
        row["gpu_exec_ms_per_tok"] = round((row["gpu_exec_us"] / np_tok) / 1e3, 2)
        row["gpu_wait_ms_per_tok"] = round((row["gpu_wait_us"] / np_tok) / 1e3, 2)
        row["inc"] = inc
        row["clean"] = ("B32DONE live_bufs=0 live_grps=0" in out)
        pair08[bs] = (row, out_f)
        print(f"  08b card185  B={bs:2d}: eff={row['eff_batch']} prefill={row['prefill_tps']:6.2f} tok/s  "
              f"gpu_exec={row['gpu_exec_ms_per_tok']:5.2f} ms/t  cmds={row['gpu_cmds']}  "
              f"scratch={row['batch_scratch']/1e6:.2f} MB  inc={inc.get('reason')}/{inc.get('reused')}", flush=True)
        results.append(row)
    eq08 = (pair08[16][1].read_bytes() == pair08[32][1].read_bytes())
    print(f"  08b card185  B=32 vs B=16 byte_identical={eq08}")
    pair08[32][0]["byte_identical_vs_b16"] = eq08

    (EVIDENCE / "batch32-probe.json").write_text(json.dumps({
        "note": "Standalone feasibility probe; production MT-MAX-QUALIFIED-BATCH remains 16.",
        "results": results,
    }, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
