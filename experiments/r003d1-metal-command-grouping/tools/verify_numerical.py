#!/usr/bin/env python3
"""Verify byte-identical full logits across prefill + 4 committed decode steps."""
from __future__ import annotations
import array
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"
TMP = ROOT / "build/tmp/r003d1/numerical"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL = os.environ.get("FORTHBRAIN_QWEN35_08B", str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"))
PROMPT = "CPU and GPU have different execution costs. CPU and GPU have different execution costs. "
VOCAB_BYTES = 248320 * 4


def run_capture(label: str, backend: str, mode: str = "", max_new: int = 5,
                sampler: str = "greedy", capture_dir: Path | None = None) -> dict:
    env = os.environ.copy()
    env.pop("FORTHBRAIN_METAL_FAIL", None)
    env.update({
        "TMPDIR": str(ROOT / "build/tmp/r003d1"),
        "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "FORTHBRAIN_QWEN35_08B": MODEL,
        "FORTHBRAIN_WORKERS": "8",
        "FORTHBRAIN_BATCH_SIZE": "8",
        "R003_BACKEND": backend,
        "R003_METAL_MODE": mode,
        "R003_MAX_NEW": str(max_new),
        "R003_RUNS": "1",
        "R003_RELOAD": "0",
        "R003_SAMPLER": sampler,
        "R003_PROMPT": PROMPT,
        "R003_NATIVE_ELEM": "1",
        "R003_NATIVE_R002": "0",
        "R003_LOGIT_DIR": str(capture_dir) if capture_dir else "",
    })
    if capture_dir:
        if capture_dir.exists():
            shutil.rmtree(capture_dir)
        capture_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [GFORTH, str(EXP / "forth/inference-probe.fs")],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=180,
    )
    if proc.returncode != 0 or "R003_INFERENCE_OK" not in proc.stdout:
        raise RuntimeError(f"{label} failed rc={proc.returncode}:\n{proc.stdout}\n{proc.stderr}")
    m = re.search(r"^ids=([0-9,]+)$", proc.stdout, re.MULTILINE)
    ids = [int(x) for x in m.group(1).split(",")] if m else []
    meas = re.search(r"R003_MEASURE[^\n]+", proc.stdout)
    return {"label": label, "ids": ids, "measure": meas.group(0) if meas else ""}


def compare_pair(a_path: Path, b_path: Path) -> dict:
    ba = a_path.read_bytes()
    bb = b_path.read_bytes()
    assert len(ba) == VOCAB_BYTES and len(bb) == VOCAB_BYTES, f"unexpected logit size {len(ba)} vs {len(bb)}"
    exact = ba == bb
    ha = hashlib.sha256(ba).hexdigest()
    hb = hashlib.sha256(bb).hexdigest()
    fa = array.array("f"); fa.frombytes(ba)
    fb = array.array("f"); fb.frombytes(bb)
    max_abs = 0.0
    mismatches = 0
    for x, y in zip(fa, fb):
        if x != y:
            mismatches += 1
            d = abs(x - y)
            if d > max_abs:
                max_abs = d
    top_a = max(range(len(fa)), key=lambda i: fa[i])
    top_b = max(range(len(fb)), key=lambda i: fb[i])
    return {
        "exact_bytes_equal": exact,
        "sha256_a": ha,
        "sha256_b": hb,
        "max_abs_diff": max_abs,
        "mismatched_elements": mismatches,
        "total_elements": len(fa),
        "argmax_a": top_a,
        "argmax_b": top_b,
        "argmax_match": top_a == top_b,
    }


def main() -> int:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    sync_dir = TMP / "sync"
    grp_dir = TMP / "grouped"
    nat_dir = TMP / "native"

    c_sync = run_capture("metal-sync-5step", "metal", "sync", max_new=5, capture_dir=sync_dir)
    c_grp = run_capture("metal-grouped-5step", "metal", "grouped", max_new=5, capture_dir=grp_dir)
    c_nat = run_capture("native-5step", "native", "", max_new=5, capture_dir=nat_dir)

    steps = []
    all_sync_grp_exact = True
    all_grp_nat_exact = True
    for step in range(5):
        sg = compare_pair(sync_dir / f"step_{step}.f32", grp_dir / f"step_{step}.f32")
        gn = compare_pair(grp_dir / f"step_{step}.f32", nat_dir / f"step_{step}.f32")
        all_sync_grp_exact = all_sync_grp_exact and sg["exact_bytes_equal"]
        all_grp_nat_exact = all_grp_nat_exact and gn["exact_bytes_equal"]
        steps.append({"step": step, "sync_vs_grouped": sg, "grouped_vs_native": gn})

    # 8-token greedy & seeded stream checks
    g_sync8 = run_capture("sync-greedy-8", "metal", "sync", max_new=8, sampler="greedy")
    g_grp8 = run_capture("grouped-greedy-8", "metal", "grouped", max_new=8, sampler="greedy")
    g_nat8 = run_capture("native-greedy-8", "native", "", max_new=8, sampler="greedy")
    s_sync8 = run_capture("sync-seeded-8", "metal", "sync", max_new=8, sampler="seeded")
    s_grp8 = run_capture("grouped-seeded-8", "metal", "grouped", max_new=8, sampler="seeded")
    s_nat8 = run_capture("native-seeded-8", "native", "", max_new=8, sampler="seeded")

    ok = (
        all_sync_grp_exact
        and g_sync8["ids"] == g_grp8["ids"]
        and s_sync8["ids"] == s_grp8["ids"]
    )
    report = {
        "ok": ok,
        "model": MODEL,
        "prompt": PROMPT,
        "vocab_elements": 248320,
        "bytes_per_step": VOCAB_BYTES,
        "all_sync_vs_grouped_byte_identical": all_sync_grp_exact,
        "all_grouped_vs_native_byte_identical": all_grp_nat_exact,
        "captures": {"sync": c_sync, "grouped": c_grp, "native": c_nat},
        "steps": steps,
        "greedy_8tok": {
            "sync": g_sync8["ids"],
            "grouped": g_grp8["ids"],
            "native": g_nat8["ids"],
            "sync_eq_grouped": g_sync8["ids"] == g_grp8["ids"],
            "grouped_eq_native": g_grp8["ids"] == g_nat8["ids"],
        },
        "seeded_8tok": {
            "sync": s_sync8["ids"],
            "grouped": s_grp8["ids"],
            "native": s_nat8["ids"],
            "sync_eq_grouped": s_sync8["ids"] == s_grp8["ids"],
            "grouped_eq_native": s_grp8["ids"] == s_nat8["ids"],
        },
    }
    out = EVIDENCE / "numerical-validation.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"sync_vs_grouped byte-identical across all 5 steps: {all_sync_grp_exact}")
    print(f"grouped_vs_native byte-identical across all 5 steps: {all_grp_nat_exact}")
    print(f"greedy 8-tok match (sync==grouped==native): {g_sync8['ids']} / {g_grp8['ids']} / {g_nat8['ids']}")
    print(f"seeded 8-tok match (sync==grouped==native): {s_sync8['ids']} / {s_grp8['ids']} / {s_nat8['ids']}")
    for s in steps:
        print(f"  step {s['step']}: sync==grp={s['sync_vs_grouped']['exact_bytes_equal']} max_abs={s['sync_vs_grouped']['max_abs_diff']} | grp==nat={s['grouped_vs_native']['exact_bytes_equal']} max_abs={s['grouped_vs_native']['max_abs_diff']}")
    assert ok, "NUMERICAL VALIDATION FAILED!"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
