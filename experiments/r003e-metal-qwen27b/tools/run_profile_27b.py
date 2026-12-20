#!/usr/bin/env python3
"""Run Milestone 7 per-operation profiler for Qwen3.8-27B hybrid Metal."""
from __future__ import annotations
import importlib.util
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"
TMP = ROOT / "build/tmp/r003e"
PID_DIR = TMP / "pids"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL = os.environ.get("FORTHBRAIN_QWEN38_27B", str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"))

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)


def parse_prof(text: str) -> list[dict]:
    rows = []
    for ln in text.splitlines():
        if ln.startswith("PROF "):
            d = {}
            for tok in ln[5:].strip().split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    try:
                        d[k] = int(v)
                    except ValueError:
                        d[k] = v
            rows.append(d)
    return rows


def main() -> int:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.pop("FORTHBRAIN_METAL_FAIL", None)
    env.update({
        "TMPDIR": str(TMP),
        "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "R003E_MODEL": MODEL,
        "FORTHBRAIN_METAL_WEIGHT_MODE": "nocopy",
    })
    code, out = bench_pids.run_recorded(
        [GFORTH, str(EXP / "forth/profile-27b-metal.fs")],
        env=env, cwd=ROOT, pid_dir=PID_DIR, timeout=300, task="r003e-profile-27b",
    )
    (EVIDENCE / "profile-27b.log").write_text(out)
    assert code == 0 and "PROFILE_27B_OK" in out, f"profile failed rc={code}:\n{out[-1500:]}"
    rows = parse_prof(out)
    # Compute additive shares (note: q8_mv/mm enqueue overlaps CPU BF16/gate work during grp_wait)
    for r in rows:
        w = float(r["wall_us"])
        r["shares_pct_of_wall"] = {
            "gpu_exec_overlapped": round(100.0 * r["gpu_exec_us"] / w, 2),
            "gpu_submit": round(100.0 * r["gpu_sub_us"] / w, 2),
            "gpu_wait_blocking": round(100.0 * r["gpu_wait_us"] / w, 2),
            "q8_enqueue_mv_mm": round(100.0 * (r["q8_mv_us"] + r["q8_mm_us"]) / w, 2),
            "grp_wait_wrapper": round(100.0 * r["grp_wait_us"] / w, 2),
            "bf16_qkv_mv": round(100.0 * r["bf16_qkv_us"] / w, 2),
            "bf16_output_head": round(100.0 * r["bf16_out_us"] / w, 2),
            "bf16_gemm": round(100.0 * r["bf16_mm_us"] / w, 2),
            "full_attn": round(100.0 * r["attn_us"] / w, 2),
            "ssm_delta": round(100.0 * r["delta_us"] / w, 2),
            "ssm_conv": round(100.0 * r["conv_us"] / w, 2),
            "rmsnorm": round(100.0 * r["rms_us"] / w, 2),
            "elementwise": round(100.0 * (r["silu_us"] + r["sigmul_us"] + r["add_us"]) / w, 2),
            "quantize_q8": round(100.0 * (r["quant_us"] + r["quant_b_us"]) / w, 2),
        }
        r["per_step_ms"] = round(w / (1000.0 * r["steps"]), 3)
    (EVIDENCE / "profile-27b.json").write_text(json.dumps({"model": MODEL, "phases": rows}, indent=2) + "\n")
    print("Wrote evidence/profile-27b.json")
    for r in rows:
        print(f"  {r['label']}: {r['per_step_ms']:.3f} ms/tok  shares={r['shares_pct_of_wall']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
