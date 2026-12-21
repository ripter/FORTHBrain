#!/usr/bin/env python3
"""R003.F.3B Milestone 4 — Whole-model complete 248,320-float logit qualification."""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
import re
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"
TMP = ROOT / "build/tmp/r003f3b"
PID_DIR = TMP / "pids"
LOGIT_ROOT = TMP / "logits"

GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL_27B = str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf")
MODEL_08B = str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf")

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)


def cmp_logits(a_path: Path, b_path: Path) -> dict:
    a = np.fromfile(a_path, dtype=np.float32)
    b = np.fromfile(b_path, dtype=np.float32)
    assert a.shape == b.shape, f"shape mismatch {a.shape} vs {b.shape}"
    au = a.view(np.uint32)
    bu = b.view(np.uint32)
    diff_mask = au != bu
    diff_elems = int(diff_mask.sum())
    diff_bytes = int(np.unpackbits(np.bitwise_xor(au, bu).view(np.uint8)).reshape(-1, 8).any(axis=1).sum())
    nf_a = int((~np.isfinite(a)).sum())
    nf_b = int((~np.isfinite(b)).sum())
    both_fin = np.isfinite(a) & np.isfinite(b)
    if both_fin.any():
        d = np.abs(a[both_fin].astype(np.float64) - b[both_fin].astype(np.float64))
        max_abs = float(d.max())
        denom = np.maximum(np.abs(a[both_fin].astype(np.float64)), 1.0)
        max_rel = float((d / denom).max())
    else:
        max_abs = 0.0
        max_rel = 0.0
    return {
        "n": int(a.size),
        "exact": (diff_elems == 0 and diff_bytes == 0 and nf_a == 0 and nf_b == 0),
        "diff_elems": diff_elems,
        "diff_bytes": diff_bytes,
        "max_abs": max_abs,
        "max_scaled_rel": max_rel,
        "nonfin_ref": nf_a,
        "nonfin_cand": nf_b,
        "argmax_ref": int(np.argmax(a)),
        "argmax_cand": int(np.argmax(b)),
    }


def run_probe(tag: str, model: str, mode: str, batch: int, workers: int) -> tuple[int, str, Path]:
    ldir = LOGIT_ROOT / tag / f"{mode}_b{batch}"
    ldir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update({
        "TMPDIR": str(TMP),
        "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "R3B_MODEL": model,
        "R3B_MODE": mode,
        "R3B_BATCH": str(batch),
        "R3B_WORKERS": str(workers),
        "R3B_CONTEXT": "1024",
        "R3B_LOGIT_DIR": str(ldir),
    })
    code, out = bench_pids.run_recorded(
        [GFORTH, str(EXP / "forth/numerical-r003f3b-probe.fs")],
        env=env, cwd=ROOT, pid_dir=PID_DIR, timeout=600,
        task=f"r003f3b-num-{tag}-{mode}-b{batch}",
    )
    (EVIDENCE / f"num-{tag}-{mode}-b{batch}.log").write_text(out)
    return code, out, ldir


def parse_kv_line(text: str, prefix: str) -> dict:
    ln = next((l for l in text.splitlines() if l.startswith(prefix)), "")
    res = {}
    if not ln:
        return res
    for tok in ln[len(prefix):].split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            res[k] = v
    return res


def qualify_model(tag: str, model: str, workers: int, is_27b: bool) -> dict:
    modes = [
        ("cpu", 8),
        ("metal_bf16_off", 32),
        ("metal_bf16_auto", 1),
        ("metal_bf16_auto", 2),
        ("metal_bf16_auto", 4),
        ("metal_bf16_auto", 8),
        ("metal_bf16_auto", 16),
        ("metal_bf16_auto", 32),
    ]
    if is_27b:
        modes.extend([
            ("metal_bf16_output", 32),
            ("metal_bf16_strict", 32),
            ("metal_bf16_strict_nogroup", 32),
            ("metal_bf16_qkv", 32),
        ])

    runs = {}
    for mode, bs in modes:
        print(f"  [{tag}] {mode} B={bs} ...", flush=True)
        code, out, ldir = run_probe(tag, model, mode, bs, workers)
        if code != 0:
            raise RuntimeError(f"{tag} {mode} B={bs} failed (exit={code}):\n{out[-1000:]}")
        runs[(mode, bs)] = {
            "meta": parse_kv_line(out, "META "),
            "gen": parse_kv_line(out, "GEN "),
            "seeded": parse_kv_line(out, "SEEDED "),
            "ldir": ldir,
            "done": parse_kv_line(out, "DONE "),
        }

    ref = runs[("cpu", 8)]
    comparisons = []
    all_exact = True
    for (mode, bs), info in runs.items():
        if (mode, bs) == ("cpu", 8):
            continue
        for dump_name in ("p17_prefill", "p55_after8"):
            c = cmp_logits(ref["ldir"] / f"{dump_name}.f32", info["ldir"] / f"{dump_name}.f32")
            c["mode"] = mode
            c["batch"] = bs
            c["dump"] = dump_name
            c["greedy_match"] = (info["gen"].get("p55_greedy") == ref["gen"].get("p55_greedy"))
            c["seeded_match"] = (info["seeded"].get("p25_s") == ref["seeded"].get("p25_s"))
            comparisons.append(c)
            if not (c["exact"] and c["greedy_match"] and c["seeded_match"]):
                all_exact = False
                print(f"    MISMATCH {mode} B={bs} {dump_name}: {c}")
        print(f"    {mode:26s} B={bs:2d} exact={all(c['exact'] for c in comparisons if c['mode']==mode and c['batch']==bs)} "
              f"bf16_gpu={info['gen'].get('bf16_gpu')} bf16_cpu={info['gen'].get('bf16_cpu')}")

    # Incremental + transition checks
    print(f"  [{tag}] metal_inc ...", flush=True)
    ic_code, ic_out, ic_dir = run_probe(tag, model, "metal_inc", 32, workers)
    assert ic_code == 0, ic_out[-800:]
    inc_cmp = cmp_logits(ic_dir / "inc_fresh_p25.f32", ic_dir / "inc_t2.f32")
    inc_lines = [l for l in ic_out.splitlines() if l.startswith("INC ")]
    print(f"    inc_t2 vs fresh_p25 exact={inc_cmp['exact']} lines={inc_lines}")

    print(f"  [{tag}] metal_transitions ...", flush=True)
    tr_code, tr_out, _ = run_probe(tag, model, "metal_transitions", 32, workers)
    assert tr_code == 0, tr_out[-800:]
    tr_line = next((l for l in tr_out.splitlines() if l.startswith("TRANSITIONS ")), "")
    print(f"    {tr_line}")

    doc = {
        "model": tag,
        "all_strict_exact": all_exact and inc_cmp["exact"],
        "comparisons": comparisons,
        "incremental": {"cmp_fresh_vs_inc": inc_cmp, "lines": inc_lines},
        "transitions": tr_line,
        "live_clean": all(v["done"].get("live_bufs") == "0" and v["done"].get("live_grps") == "0" for v in runs.values()),
    }
    (EVIDENCE / f"numerical-validation-{tag}.json").write_text(json.dumps(doc, indent=2) + "\n")

    if is_27b:
        approx = {}
        for am in ("dd_exp", "f32_exp"):
            print(f"  [{tag}] approx research {am} ...", flush=True)
            ac, ao, adir = run_probe(tag, model, am, 1, workers)
            assert ac == 0, ao[-800:]
            agen = parse_kv_line(ao, "GEN ")
            aseed = parse_kv_line(ao, "SEEDED ")
            ref_toks = [int(x) for x in ref["gen"].get("p55_greedy", "").split(",") if x]
            got_toks = [int(x) for x in agen.get("p55_greedy", "").split(",") if x]
            div_pos = next((i for i, (a, b) in enumerate(zip(ref_toks, got_toks)) if a != b), None)
            approx[am] = {
                "meta": parse_kv_line(ao, "META "),
                "p17_prefill": cmp_logits(ref["ldir"] / "p17_prefill.f32", adir / "p17_prefill.f32"),
                "p55_after8": cmp_logits(ref["ldir"] / "p55_after8.f32", adir / "p55_after8.f32"),
                "greedy_ref": ref_toks,
                "greedy_got": got_toks,
                "greedy_match_count": sum(1 for a, b in zip(ref_toks, got_toks) if a == b),
                "first_divergence_pos": div_pos,
                "seeded_match": (aseed.get("p25_s") == ref["seeded"].get("p25_s")),
                "status": "UNQUALIFIED_RESEARCH_ONLY",
            }
            print(f"    {am}: p17 max_abs={approx[am]['p17_prefill']['max_abs']:.3e} diffs={approx[am]['p17_prefill']['diff_elems']} "
                  f"p55 max_abs={approx[am]['p55_after8']['max_abs']:.3e} greedy={approx[am]['greedy_match_count']}/8 reuse_ok={approx[am]['meta'].get('reuse_ok')}")
        (EVIDENCE / "approx-whole-model-eval.json").write_text(json.dumps(approx, indent=2) + "\n")

    return doc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="08b,27b")
    args = ap.parse_args()
    want = [x.strip() for x in args.models.split(",") if x.strip()]
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    ok = True
    if "08b" in want:
        print("=== Qualifying Qwen3.5-0.8B (regression guard) ===", flush=True)
        d08 = qualify_model("08b", MODEL_08B, 8, False)
        ok = ok and d08["all_strict_exact"] and d08["live_clean"]
    if "27b" in want:
        print("=== Qualifying Qwen3.8-27B (49 BF16 projections) ===", flush=True)
        d27 = qualify_model("27b", MODEL_27B, 10, True)
        ok = ok and d27["all_strict_exact"] and d27["live_clean"]
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
