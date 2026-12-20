#!/usr/bin/env python3
"""Milestone 4: Verify complete 248,320-float logit equivalence on actual
Qwen3.8-27B-UD-Q8_K_XL.gguf weights across:
  1. Fresh native R002 CPU (workers=10, B=8)
  2. Synchronous Metal (B=1, nocopy)
  3. Grouped Metal (B=1, nocopy)
  4. Grouped batched Metal (B=2, 4, 8, 16, exact & partial batches, B=32 fallback)
  5. R002 BF16 GEMM + native elem overlaid with Metal Q8_0 (B=16)
  6. Incremental Metal reuse & backend/mode/kernel transitions
"""
from __future__ import annotations
import importlib.util
import json
import math
import os
from pathlib import Path
import struct
import time

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"
TMP = ROOT / "build/tmp/r003e"
PID_DIR = TMP / "pids"
LOGIT_BASE = TMP / "logits"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL = os.environ.get("FORTHBRAIN_QWEN38_27B", str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"))
VOCAB = 248320
EXPECT_BYTES = VOCAB * 4

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)


def compare_logits(ref_path: Path, cand_path: Path) -> dict:
    rb = ref_path.read_bytes()
    cb = cand_path.read_bytes()
    assert len(rb) == EXPECT_BYTES, f"bad ref len {len(rb)} in {ref_path}"
    assert len(cb) == EXPECT_BYTES, f"bad cand len {len(cb)} in {cand_path}"
    byte_eq = (rb == cb)
    ref_vals = struct.unpack(f"<{VOCAB}f", rb)
    cand_vals = struct.unpack(f"<{VOCAB}f", cb)
    max_abs = 0.0
    max_rel = 0.0
    mismatches = 0
    nonfinite = 0
    ref_top = max(range(VOCAB), key=ref_vals.__getitem__)
    cand_top = max(range(VOCAB), key=cand_vals.__getitem__)
    if not byte_eq:
        for a, b in zip(ref_vals, cand_vals):
            if not math.isfinite(a) or not math.isfinite(b):
                nonfinite += 1
                mismatches += 1
                continue
            d = abs(a - b)
            if d != 0.0:
                mismatches += 1
                if d > max_abs:
                    max_abs = d
                denom = max(abs(a), 1e-30)
                rel = d / denom
                if rel > max_rel:
                    max_rel = rel
    return {
        "ref": ref_path.name,
        "cand": cand_path.name,
        "bytes": len(cb),
        "byte_identical": byte_eq,
        "mismatches": mismatches,
        "nonfinite": nonfinite,
        "max_abs_diff": max_abs,
        "max_rel_diff": max_rel,
        "ref_top1": ref_top,
        "cand_top1": cand_top,
        "top1_match": (ref_top == cand_top),
    }


def run_probe(tag: str, mode: str, batch: int, overlay_r002: bool = False) -> tuple[Path, str]:
    ldir = LOGIT_BASE / tag
    ldir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.pop("FORTHBRAIN_METAL_FAIL", None)
    env.update({
        "TMPDIR": str(TMP),
        "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "R003E_MODEL": MODEL,
        "R003E_MODE": mode,
        "R003E_BATCH": str(batch),
        "R003E_LOGIT_DIR": str(ldir),
        "R003E_CONTEXT": "1024",
        "R003E_WORKERS": "10",
        "R003E_OVERLAY_R002": "1" if overlay_r002 else "0",
        "FORTHBRAIN_METAL_WEIGHT_MODE": "nocopy",
    })
    cmd = [GFORTH, str(EXP / "forth/numerical-27b-probe.fs")]
    t0 = time.monotonic()
    code, out = bench_pids.run_recorded(cmd, env=env, cwd=ROOT, pid_dir=PID_DIR, timeout=600, task=f"r003e-num-{tag}")
    dt = time.monotonic() - t0
    (EVIDENCE / f"numerical-{tag}.log").write_text(out)
    print(f"  probe {tag} rc={code} wall={dt:.1f}s", flush=True)
    assert code == 0, f"probe {tag} failed:\n{out[-1500:]}"
    return ldir, out


def parse_lines(out: str, prefix: str) -> dict[str, dict]:
    res = {}
    for line in out.splitlines():
        if line.startswith(prefix):
            d = {}
            for tok in line[len(prefix):].strip().split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    d[k] = v
            if "tag" in d:
                res[d["tag"]] = d
    return res


def main() -> int:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    comparisons = []
    streams = {}
    cases_meta = {}

    cpu_dir, cpu_out = run_probe("cpu_r002", "fresh_cpu", 8)
    streams.update({k: v["ids"] for k, v in parse_lines(cpu_out, "STREAM ").items()})
    cases_meta["cpu_r002"] = parse_lines(cpu_out, "CASE ")

    sync_dir, sync_out = run_probe("metal_sync", "fresh_metal_sync", 1)
    cases_meta["metal_sync"] = parse_lines(sync_out, "CASE ")
    for s in range(4):
        comparisons.append(compare_logits(cpu_dir / f"cpu_p17_s{s}.f32", sync_dir / f"sync_p17_s{s}.f32"))

    for bs, overlay in [(1, False), (2, False), (4, False), (8, False), (16, False), (32, False), (16, True)]:
        tag = f"metal_r002_b{bs}" if overlay else f"metal_b{bs}"
        mdir, mout = run_probe(tag, "fresh_metal_b", bs, overlay_r002=overlay)
        cases_meta[tag] = parse_lines(mout, "CASE ")
        if bs == 16 and not overlay:
            streams.update({k: v["ids"] for k, v in parse_lines(mout, "STREAM ").items()})
        p_tags = ["p17", "p16", "p55", "p25", "p17_edit"] if bs in (1, 8, 16) else ["p17"]
        for pt in p_tags:
            for s in range(4):
                c = compare_logits(cpu_dir / f"cpu_{pt}_s{s}.f32", mdir / f"mb_{pt}_s{s}.f32")
                c["group"] = f"{tag}:{pt}:s{s}"
                comparisons.append(c)

    inc_dir, inc_out = run_probe("metal_inc", "inc_metal", 16)
    inc_meta = parse_lines(inc_out, "INC ")
    trans_meta = parse_lines(inc_out, "TRANS ")
    for name, ref_file in [
        ("inc_repeat_s0", "cpu_p17_s0.f32"),
        ("inc_samp_s0", "cpu_p17_s0.f32"),
        ("inc_p25_s0", "cpu_p25_s0.f32"),
        ("inc_edit_s0", "cpu_p17_edit_s0.f32"),
        ("inc_recover_s0", "cpu_p17_s0.f32"),
        ("trans_n2m_s0", "cpu_p17_s0.f32"),
        ("trans_g2s_s0", "cpu_p17_s0.f32"),
        ("trans_s2g_s0", "cpu_p17_s0.f32"),
        ("trans_b4_to_b1_s0", "cpu_p17_s0.f32"),
    ]:
        c = compare_logits(cpu_dir / ref_file, inc_dir / f"{name}.f32")
        c["group"] = name
        comparisons.append(c)

    all_byte_eq = all(c["byte_identical"] for c in comparisons)
    any_nonfinite = any(c["nonfinite"] > 0 for c in comparisons)
    max_abs_overall = max((c["max_abs_diff"] for c in comparisons), default=0.0)
    max_rel_overall = max((c["max_rel_diff"] for c in comparisons), default=0.0)
    stream_ok = (
        streams.get("cpu_greedy") == streams.get("metal_b16_greedy") and
        streams.get("cpu_seeded") == streams.get("metal_b16_seeded")
    )

    out = {
        "model": MODEL,
        "vocab_size": VOCAB,
        "bytes_per_logit_vector": EXPECT_BYTES,
        "comparison_count": len(comparisons),
        "all_byte_identical": all_byte_eq,
        "any_nonfinite": any_nonfinite,
        "max_abs_diff_overall": max_abs_overall,
        "max_rel_diff_overall": max_rel_overall,
        "stream_match": stream_ok,
        "streams": streams,
        "cases_meta": cases_meta,
        "incremental_meta": inc_meta,
        "transition_meta": trans_meta,
        "comparisons": comparisons,
    }
    (EVIDENCE / "numerical-validation-27b.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"NUMERICAL 27B: {len(comparisons)} comparisons, all_byte_identical={all_byte_eq}, "
          f"max_abs={max_abs_overall}, max_rel={max_rel_overall}, any_nonfinite={any_nonfinite}, "
          f"stream_match={stream_ok}")
    if not all_byte_eq or any_nonfinite or not stream_ok:
        for c in comparisons:
            if not c["byte_identical"]:
                print(f"  DIFF: {c.get('group', c['cand'])} max_abs={c['max_abs_diff']} "
                      f"max_rel={c['max_rel_diff']} mismatches={c['mismatches']} "
                      f"top1={c['ref_top1']} vs {c['cand_top1']}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
