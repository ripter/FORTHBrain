#!/usr/bin/env python3
"""R003.D.2 numerical validation across sync, grouped-seq, batched B=1,2,4,8,16,
native R002 CPU, exact/partial batches, multi-step full logits, greedy/seeded
streams, and unsupported B=32 safe fallback."""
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

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"
TMP = ROOT / "build/tmp/r003d2/numerical"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL = os.environ.get("FORTHBRAIN_QWEN35_08B", str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"))
VOCAB = 248320
VOCAB_BYTES = VOCAB * 4

PROMPTS = {
    "exact16": "CPU and GPU have different execution costs. CPU and GPU have different execution costs.",
    "short17": "CPU and GPU have different execution costs. CPU and GPU have different execution costs. ",
    "medium55": (
        "In Forth, the programmer controls memory layout, stack discipline, and scheduling "
        "explicitly without hidden runtime abstractions. When pairing a Forth CPU controller "
        "with a Metal GPU backend, reducing synchronization boundaries allows independent "
        "projections to execute together in a single command buffer while keeping numerical "
        "contracts unchanged."
    ),
}


def run_capture(label: str, *, backend: str, mode: str, batch: int, prompt: str,
                max_new: int = 5, sampler: str = "greedy", r002: bool = False,
                capture_dir: Path | None = None) -> dict:
    env = os.environ.copy()
    env.pop("FORTHBRAIN_METAL_FAIL", None)
    env.update({
        "TMPDIR": str(ROOT / "build/tmp/r003d2"),
        "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "FORTHBRAIN_QWEN35_08B": MODEL,
        "FORTHBRAIN_WORKERS": "8",
        "FORTHBRAIN_BATCH_SIZE": str(batch),
        "R003_BACKEND": backend,
        "R003_METAL_MODE": mode,
        "R003_CONTEXT": "512",
        "R003_MAX_NEW": str(max_new),
        "R003_RUNS": "1",
        "R003_RELOAD": "0",
        "R003_SAMPLER": sampler,
        "R003_PROMPT": prompt,
        "R003_PROMPT_FILE": "",
        "R003_NATIVE_ELEM": "1",
        "R003_NATIVE_R002": "1" if r002 else "0",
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
    m_ids = re.search(r"^ids=([0-9,]+)$", proc.stdout, re.MULTILINE)
    ids = [int(x) for x in m_ids.group(1).split(",")] if m_ids else []
    m_meas = re.search(r"R003_MEASURE[^\n]+", proc.stdout)
    meas_str = m_meas.group(0) if m_meas else ""
    kv = dict(re.findall(r"(\w+)=([^\s]+)", meas_str))
    return {"label": label, "ids": ids, "kv": kv, "measure": meas_str}


def compare_pair(a_path: Path, b_path: Path) -> dict:
    ba = a_path.read_bytes()
    bb = b_path.read_bytes()
    assert len(ba) == VOCAB_BYTES and len(bb) == VOCAB_BYTES
    exact = ba == bb
    ha = hashlib.sha256(ba).hexdigest()
    hb = hashlib.sha256(bb).hexdigest()
    fa = array.array("f"); fa.frombytes(ba)
    fb = array.array("f"); fb.frombytes(bb)
    nonfinite = 0
    max_abs = 0.0
    max_rel = 0.0
    mismatches = 0
    for x, y in zip(fa, fb):
        if not math.isfinite(x) or not math.isfinite(y):
            nonfinite += 1
        if x != y:
            mismatches += 1
            d = abs(x - y)
            if d > max_abs:
                max_abs = d
            r = d / max(1.0, abs(y))
            if r > max_rel:
                max_rel = r
    top_a = max(range(len(fa)), key=lambda i: fa[i])
    top_b = max(range(len(fb)), key=lambda i: fb[i])
    return {
        "exact_bytes_equal": exact,
        "sha256_a": ha,
        "sha256_b": hb,
        "nonfinite_elements": nonfinite,
        "max_abs_diff": max_abs,
        "max_scaled_rel_diff": max_rel,
        "mismatched_elements": mismatches,
        "total_elements": VOCAB,
        "argmax_a": top_a,
        "argmax_b": top_b,
        "argmax_match": top_a == top_b,
        "gate_pass": (nonfinite == 0 and max_abs <= 0.25 and max_rel <= 0.05),
    }


def main() -> int:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    report: dict = {"model": MODEL, "vocab": VOCAB, "bytes_per_step": VOCAB_BYTES, "suites": {}}
    all_ok = True

    # Suite 1: short17 (partial trailing B=1 for B=2,4,8,16) — sync, grouped B=1,2,4,8,16, native R002 B=8, plus B=32 fallback
    s1 = {}
    s1_refs = [
        ("sync_b1", "metal", "sync", 1, False),
        ("grouped_b1", "metal", "grouped", 1, False),
        ("grouped_b2", "metal", "grouped", 2, False),
        ("grouped_b4", "metal", "grouped", 4, False),
        ("grouped_b8", "metal", "grouped", 8, False),
        ("grouped_b16", "metal", "grouped", 16, False),
        ("grouped_b32_fb", "metal", "grouped", 32, False),
        ("native_r002_b8", "native", "", 8, True),
    ]
    for name, be, mode, bsz, r002 in s1_refs:
        cdir = TMP / "short17" / name
        res = run_capture(f"short17-{name}", backend=be, mode=mode, batch=bsz,
                          prompt=PROMPTS["short17"], max_new=5, capture_dir=cdir)
        s1[name] = res
        print(f"short17 {name}: pt={res['kv'].get('prompt_tokens')} req={bsz} eff={res['kv'].get('eff_batch')} "
              f"fb={res['kv'].get('batch_fb')} gemm={res['kv'].get('gemm_calls')} gemv={res['kv'].get('gemv_calls')} "
              f"tokp={res['kv'].get('tok_projections')} cmd={res['kv'].get('cmd_buffers')} ids={res['ids']}", flush=True)

    # Verify B=32 fallback behavior
    fb32 = s1["grouped_b32_fb"]["kv"]
    fb32_ok = (fb32.get("eff_batch") == "1" and fb32.get("batch_fb") == "batch-over-max"
               and fb32.get("gemm_calls") == "0")
    all_ok = all_ok and fb32_ok

    # Compare every step of every config against sync_b1 and native_r002_b8
    s1_cmp = {}
    for name in ("grouped_b1", "grouped_b2", "grouped_b4", "grouped_b8", "grouped_b16", "grouped_b32_fb"):
        steps_vs_sync = []
        steps_vs_nat = []
        for step in range(5):
            cs = compare_pair(TMP / "short17" / name / f"step_{step}.f32", TMP / "short17" / "sync_b1" / f"step_{step}.f32")
            cn = compare_pair(TMP / "short17" / name / f"step_{step}.f32", TMP / "short17" / "native_r002_b8" / f"step_{step}.f32")
            steps_vs_sync.append(cs)
            steps_vs_nat.append(cn)
            all_ok = all_ok and cs["gate_pass"] and cn["gate_pass"] and cs["exact_bytes_equal"]
        s1_cmp[name] = {
            "all_vs_sync_exact": all(x["exact_bytes_equal"] for x in steps_vs_sync),
            "all_vs_native_exact": all(x["exact_bytes_equal"] for x in steps_vs_nat),
            "max_abs_vs_sync": max(x["max_abs_diff"] for x in steps_vs_sync),
            "max_abs_vs_native": max(x["max_abs_diff"] for x in steps_vs_nat),
            "max_rel_vs_native": max(x["max_scaled_rel_diff"] for x in steps_vs_nat),
            "steps_vs_sync": steps_vs_sync,
            "steps_vs_native": steps_vs_nat,
        }
        print(f"  compare short17 {name}: exact_vs_sync={s1_cmp[name]['all_vs_sync_exact']} "
              f"exact_vs_nat={s1_cmp[name]['all_vs_native_exact']} "
              f"max_abs_nat={s1_cmp[name]['max_abs_vs_native']:.3e}", flush=True)
    report["suites"]["short17"] = {"captures": s1, "comparisons": s1_cmp, "b32_fallback_ok": fb32_ok}

    # Suite 2: exact16 (exact full batches at B=2,4,8,16)
    s2 = {}
    for name, be, mode, bsz, r002 in (
        ("grouped_b1", "metal", "grouped", 1, False),
        ("grouped_b8", "metal", "grouped", 8, False),
        ("grouped_b16", "metal", "grouped", 16, False),
        ("native_r002_b8", "native", "", 8, True),
    ):
        cdir = TMP / "exact16" / name
        res = run_capture(f"exact16-{name}", backend=be, mode=mode, batch=bsz,
                          prompt=PROMPTS["exact16"], max_new=5, capture_dir=cdir)
        s2[name] = res
    s2_cmp = {}
    for name in ("grouped_b8", "grouped_b16"):
        cs = [compare_pair(TMP / "exact16" / name / f"step_{st}.f32", TMP / "exact16" / "grouped_b1" / f"step_{st}.f32") for st in range(5)]
        cn = [compare_pair(TMP / "exact16" / name / f"step_{st}.f32", TMP / "exact16" / "native_r002_b8" / f"step_{st}.f32") for st in range(5)]
        all_ok = all_ok and all(x["gate_pass"] and x["exact_bytes_equal"] for x in cs) and all(x["gate_pass"] for x in cn)
        s2_cmp[name] = {
            "all_vs_grouped_b1_exact": all(x["exact_bytes_equal"] for x in cs),
            "all_vs_native_exact": all(x["exact_bytes_equal"] for x in cn),
            "max_abs_vs_native": max(x["max_abs_diff"] for x in cn),
            "max_rel_vs_native": max(x["max_scaled_rel_diff"] for x in cn),
        }
        print(f"  compare exact16 {name}: pt={s2[name]['kv'].get('prompt_tokens')} "
              f"exact_vs_b1={s2_cmp[name]['all_vs_grouped_b1_exact']} "
              f"exact_vs_nat={s2_cmp[name]['all_vs_native_exact']}", flush=True)
    report["suites"]["exact16"] = {"captures": s2, "comparisons": s2_cmp}

    # Suite 3: medium55 (multiple consecutive batches + partial final batch B=3 at B=4, B=7 at B=8,16)
    s3 = {}
    for name, be, mode, bsz, r002 in (
        ("grouped_b1", "metal", "grouped", 1, False),
        ("grouped_b4", "metal", "grouped", 4, False),
        ("grouped_b8", "metal", "grouped", 8, False),
        ("grouped_b16", "metal", "grouped", 16, False),
        ("native_r002_b8", "native", "", 8, True),
    ):
        cdir = TMP / "medium55" / name
        res = run_capture(f"medium55-{name}", backend=be, mode=mode, batch=bsz,
                          prompt=PROMPTS["medium55"], max_new=5, capture_dir=cdir)
        s3[name] = res
    s3_cmp = {}
    for name in ("grouped_b4", "grouped_b8", "grouped_b16"):
        cs = [compare_pair(TMP / "medium55" / name / f"step_{st}.f32", TMP / "medium55" / "grouped_b1" / f"step_{st}.f32") for st in range(5)]
        cn = [compare_pair(TMP / "medium55" / name / f"step_{st}.f32", TMP / "medium55" / "native_r002_b8" / f"step_{st}.f32") for st in range(5)]
        all_ok = all_ok and all(x["gate_pass"] and x["exact_bytes_equal"] for x in cs) and all(x["gate_pass"] for x in cn)
        s3_cmp[name] = {
            "all_vs_grouped_b1_exact": all(x["exact_bytes_equal"] for x in cs),
            "all_vs_native_exact": all(x["exact_bytes_equal"] for x in cn),
            "max_abs_vs_native": max(x["max_abs_diff"] for x in cn),
            "max_rel_vs_native": max(x["max_scaled_rel_diff"] for x in cn),
        }
        print(f"  compare medium55 {name}: pt={s3[name]['kv'].get('prompt_tokens')} "
              f"gemm={s3[name]['kv'].get('gemm_calls')} gemv={s3[name]['kv'].get('gemv_calls')} "
              f"tokp={s3[name]['kv'].get('tok_projections')} cmd={s3[name]['kv'].get('cmd_buffers')} "
              f"exact_vs_b1={s3_cmp[name]['all_vs_grouped_b1_exact']} "
              f"exact_vs_nat={s3_cmp[name]['all_vs_native_exact']}", flush=True)
    report["suites"]["medium55"] = {"captures": s3, "comparisons": s3_cmp}

    # Suite 4: 8-token greedy & seeded streams on short17
    streams = {"greedy_8": {}, "seeded_8": {}}
    for skey, sname in (("greedy_8", "greedy"), ("seeded_8", "seeded")):
        for label, be, mode, bsz, r002 in (
            ("sync_b1", "metal", "sync", 1, False),
            ("grouped_b1", "metal", "grouped", 1, False),
            ("grouped_b8", "metal", "grouped", 8, False),
            ("grouped_b16", "metal", "grouped", 16, False),
            ("native_r002_b8", "native", "", 8, True),
        ):
            r = run_capture(f"{skey}-{label}", backend=be, mode=mode, batch=bsz,
                            prompt=PROMPTS["short17"], max_new=8, sampler=sname, r002=r002)
            streams[skey][label] = r["ids"]
        ref_ids = streams[skey]["sync_b1"]
        eq = all(v == ref_ids for v in streams[skey].values())
        streams[skey]["all_equal"] = eq
        all_ok = all_ok and eq
        print(f"  stream {skey} all_equal={eq}: {ref_ids}", flush=True)
    report["streams"] = streams
    report["ok"] = all_ok

    out = EVIDENCE / "numerical-validation.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"OVERALL NUMERICAL VALIDATION: {'PASS' if all_ok else 'FAIL'}", flush=True)
    assert all_ok, "NUMERICAL VALIDATION FAILED"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())