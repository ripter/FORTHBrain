#!/usr/bin/env python3
"""R003.D.3 numerical equivalence and state-transition/invalidation verifier.

Compares complete vocab FP32 logits (248,320 * 4 = 993,280 bytes) from
incremental Metal runs against independently launched fresh Metal replays
(and native R002 CPU reference runs).
"""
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
TMP = ROOT / "build/tmp/r003d3/numerical"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL = os.environ.get("FORTHBRAIN_QWEN35_08B", str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"))
VOCAB = 248320
VOCAB_BYTES = VOCAB * 4


def parse_cases(output: str) -> dict[str, dict]:
    cases: dict[str, dict] = {}
    for line in output.splitlines():
        if not line.startswith("CASE "):
            continue
        kv = dict(re.findall(r"(\w+)=([^\s]*)", line[5:]))
        name = kv["name"]
        ids = [int(x) for x in kv["ids"].split(",") if x] if kv.get("ids") else []
        cases[name] = {
            "name": name,
            "ctx": int(kv["ctx"]),
            "prompt": int(kv["prompt"]),
            "reused": int(kv["reused"]),
            "new": int(kv["new"]),
            "full_replay": int(kv["full_replay"]),
            "reason": kv["reason"],
            "eff_b": int(kv["eff_b"]),
            "batch_fb": kv["batch_fb"],
            "req_proj": int(kv["req_proj"]),
            "req_gemm": int(kv["req_gemm"]),
            "req_gemv": int(kv["req_gemv"]),
            "req_tok_proj": int(kv["req_tok_proj"]),
            "req_cmds": int(kv["req_cmds"]),
            "req_waits": int(kv["req_waits"]),
            "live_groups": int(kv["live_groups"]),
            "logits_bytes": int(kv["logits_bytes"]),
            "ids": ids,
        }
    return cases


def run_probe(mode: str, logit_dir: Path, timeout: int = 300) -> dict[str, dict]:
    if logit_dir.exists():
        shutil.rmtree(logit_dir)
    logit_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.pop("FORTHBRAIN_METAL_FAIL", None)
    env.update({
        "TMPDIR": str(ROOT / "build/tmp/r003d3"),
        "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "FORTHBRAIN_QWEN35_08B": MODEL,
        "FORTHBRAIN_MODELS_DIR": str(Path(MODEL).parent),
        "FORTHBRAIN_METAL_MODE": "grouped",
        "R003_PROBE_MODE": mode,
        "R003_LOGIT_DIR": str(logit_dir),
    })
    proc = subprocess.run(
        [GFORTH, str(EXP / "forth/reuse-probe.fs")],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout,
    )
    log_path = EVIDENCE / f"numerical-{mode}.log"
    log_path.write_text(proc.stdout + proc.stderr)
    marker = {
        "inc": "R003D3_INC_SCENARIOS_OK",
        "fresh-metal": "R003D3_FRESH_SCENARIOS_OK",
        "fresh-native": "R003D3_FRESH_SCENARIOS_OK",
        "transitions": "R003D3_TRANSITIONS_OK",
        "fresh-tr": "R003D3_FRESH_TR_OK",
    }[mode]
    if proc.returncode != 0 or marker not in proc.stdout:
        raise RuntimeError(f"probe mode={mode} failed rc={proc.returncode}\n{proc.stdout[-2000:]}\n{proc.stderr[-1000:]}")
    return parse_cases(proc.stdout)


def compare_logits(a_path: Path, b_path: Path) -> dict:
    ba = a_path.read_bytes()
    bb = b_path.read_bytes()
    assert len(ba) == VOCAB_BYTES and len(bb) == VOCAB_BYTES
    exact = ba == bb
    ha = hashlib.sha256(ba).hexdigest()
    hb = hashlib.sha256(bb).hexdigest()
    fa = array.array("f"); fa.frombytes(ba)
    fb = array.array("f"); fb.frombytes(bb)
    nonfinite = 0
    mismatches = 0
    max_abs = 0.0
    max_rel = 0.0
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
    return {
        "logits_bytes": len(ba),
        "exact_bytes_equal": exact,
        "sha256_a": ha,
        "sha256_b": hb,
        "nonfinite_elements": nonfinite,
        "mismatched_elements": mismatches,
        "total_elements": VOCAB,
        "max_abs_diff": max_abs,
        "max_scaled_rel_diff": max_rel,
        "gate_pass": (nonfinite == 0 and max_abs <= 0.25 and max_rel <= 0.05),
    }


def main() -> int:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)

    print("Running inc scenarios...", flush=True)
    inc_dir = TMP / "inc"
    inc = run_probe("inc", inc_dir)

    print("Running fresh-metal scenarios...", flush=True)
    fm_dir = TMP / "fresh-metal"
    fm = run_probe("fresh-metal", fm_dir)

    print("Running fresh-native scenarios...", flush=True)
    fn_dir = TMP / "fresh-native"
    fn = run_probe("fresh-native", fn_dir)

    print("Running transition matrix...", flush=True)
    tr_dir = TMP / "transitions"
    tr = run_probe("transitions", tr_dir, timeout=600)

    print("Running fresh-tr references...", flush=True)
    ftr_dir = TMP / "fresh-tr"
    ftr = run_probe("fresh-tr", ftr_dir)

    # Check incremental vs fresh Metal (byte-identity required!)
    expected_reuse = {
        "repeat_same_m1": (0, "none", 17, 0),
        "repeat_same_m4": (0, "none", 17, 0),
        "repeat_after_m4": (1, "prefix-mismatch", 0, 17),
        "exact16_plus17_b16": (0, "none", 16, 17),
        "partial19_b1": (0, "none", 33, 19),
        "partial6_b2": (0, "none", 52, 6),
        "partial11_b4": (0, "none", 58, 11),
        "exact16_b8": (0, "none", 69, 16),
        "fallback_b32": (0, "none", 85, 5),
        "exact_b16_t2": (0, "none", 16, 16),
        "conv_t2": (0, "none", inc["conv_t1"]["ctx"], inc["conv_t2"]["prompt"] - inc["conv_t1"]["ctx"]),
        "conv_t3": (0, "none", inc["conv_t2"]["ctx"], inc["conv_t3"]["prompt"] - inc["conv_t2"]["ctx"]),
        "conv_t4": (0, "none", inc["conv_t3"]["ctx"], inc["conv_t4"]["prompt"] - inc["conv_t3"]["ctx"]),
        "conv_t5": (0, "none", inc["conv_t4"]["ctx"], inc["conv_t5"]["prompt"] - inc["conv_t4"]["ctx"]),
        "samp_change_reuse": (0, "none", inc["conv_t5"]["prompt"], 0),
        "seeded_t2": (0, "none", 17, 9),
        "pending_continue": (0, "none", 0, 0),
        "edit_user": (1, "prefix-mismatch", 0, inc["edit_user"]["prompt"]),
        "edit_asst_continue": (1, "prefix-mismatch", 0, inc["edit_asst_continue"]["prompt"]),
        "shortened_hist": (1, "prefix-mismatch", 0, inc["shortened_hist"]["prompt"]),
        "mid_system_splice": (1, "prefix-mismatch", 0, inc["mid_system_splice"]["prompt"]),
        "alt_conv_b": (1, "prefix-mismatch", 0, inc["alt_conv_b"]["prompt"]),
        "alt_conv_a2": (1, "prefix-mismatch", 0, inc["alt_conv_a2"]["prompt"]),
        "overflow_recovery": (0, "none", 20, 8),
        "len_bound_t2": (0, "none", 20, 6),
        "stop_hook_t2": (0, "none", 20, 1),
        "reuse_off_check": (1, "reuse-disabled", 0, 21),
    }

    comparisons = {}
    all_ok = True
    for name, fm_case in fm.items():
        if name == "repeat_same_m1":
            continue
        inc_case = inc[name]
        cmp_metal = compare_logits(inc_dir / f"{name}.bin", fm_dir / f"{name}.bin")
        cmp_native = compare_logits(inc_dir / f"{name}.bin", fn_dir / f"{name}.bin")
        # pending_continue returns only the 4 newly continued tokens; fresh returns all 9
        ids_ok = (inc_case["ids"] == fm_case["ids"][-len(inc_case["ids"]):]) if name == "pending_continue" else (inc_case["ids"] == fm_case["ids"])
        ctx_ok = (inc_case["ctx"] == fm_case["ctx"])
        reuse_ok = True
        if name in expected_reuse:
            er, ereason, ereused, enew = expected_reuse[name]
            reuse_ok = (
                inc_case["full_replay"] == er
                and inc_case["reason"] == ereason
                and inc_case["reused"] == ereused
                and inc_case["new"] == enew
            )
        ok = (
            cmp_metal["exact_bytes_equal"]
            and cmp_metal["nonfinite_elements"] == 0
            and cmp_native["gate_pass"]
            and ids_ok and ctx_ok and reuse_ok
            and inc_case["live_groups"] == 0
        )
        if not ok:
            all_ok = False
        comparisons[name] = {
            "ok": ok,
            "inc": inc_case,
            "fresh_metal_ctx": fm_case["ctx"],
            "ids_match": ids_ok,
            "ctx_match": ctx_ok,
            "reuse_contract_ok": reuse_ok,
            "vs_fresh_metal": cmp_metal,
            "vs_fresh_native_r002": cmp_native,
        }
        status = "PASS" if ok else "FAIL"
        print(f"  {status} {name}: replay={inc_case['reason']} reused={inc_case['reused']}/{inc_case['prompt']} new={inc_case['new']} eff_b={inc_case['eff_b']} proj={inc_case['req_proj']} cmds={inc_case['req_cmds']} max_abs_metal={cmp_metal['max_abs_diff']} max_abs_cpu={cmp_native['max_abs_diff']}", flush=True)

    # Also check repeat_same_m1 against repeat_t1
    rep_cmp = compare_logits(inc_dir / "repeat_same_m1.bin", fm_dir / "repeat_t1.bin")
    rep_case = inc["repeat_same_m1"]
    rep_ok = (
        rep_cmp["exact_bytes_equal"]
        and rep_case["reused"] == 17 and rep_case["new"] == 0
        and rep_case["req_proj"] == 0 and rep_case["req_cmds"] == 0
        and rep_case["live_groups"] == 0
    )
    if not rep_ok:
        all_ok = False
    comparisons["repeat_same_m1"] = {
        "ok": rep_ok,
        "inc": rep_case,
        "vs_fresh_metal_t1": rep_cmp,
    }
    print(f"  {'PASS' if rep_ok else 'FAIL'} repeat_same_m1: reused={rep_case['reused']}/17 new={rep_case['new']} proj={rep_case['req_proj']} cmds={rep_case['req_cmds']} exact={rep_cmp['exact_bytes_equal']}", flush=True)

    # Also verify exact batch-size fallback check on fallback_b32 and samp_change_reuse zero GPU prefill
    assert inc["fallback_b32"]["eff_b"] == 1 and inc["fallback_b32"]["batch_fb"] == "batch-over-max"
    assert inc["samp_change_reuse"]["req_proj"] == 0 and inc["samp_change_reuse"]["req_cmds"] == 0
    assert inc["exact_b16_t2"]["eff_b"] == 16 and inc["exact_b16_t2"]["req_gemm"] == 93

    # Transition matrix validation
    expected_tr = {
        "tr_grouped_to_sync": (1, "state-invalidated", "tr_ref_m2"),
        "tr_sync_to_grouped": (1, "state-invalidated", "tr_ref_m2"),
        "tr_b1_to_b4": (1, "state-invalidated", "tr_ref_m2"),
        "tr_b4_repeat": (1, "backend-unqualified", "tr_ref_m2"),
        "tr_b4_to_b1": (1, "state-invalidated", "tr_ref_m2"),
        "tr_metal_to_native": (1, "state-invalidated", "tr_ref_m2"),
        "tr_native_to_metal": (1, "state-invalidated", "tr_ref_m2"),
        "tr_metal_to_portable": (1, "state-invalidated", None),
        "tr_portable_to_metal": (1, "state-invalidated", None),
        "tr_profile_cleared": (1, "state-invalidated", "tr_ref_m1"),
        "tr_profile_cleared_repeat": (1, "backend-unqualified", "tr_ref_m1"),
        "tr_custom_op_first": (1, "state-invalidated", "tr_ref_m1"),
        "tr_custom_op_repeat": (1, "backend-unqualified", "tr_ref_m1"),
        "tr_batch_cap_zero_first": (1, "state-invalidated", "tr_ref_m1"),
        "tr_batch_cap_zero_repeat": (1, "backend-unqualified", "tr_ref_m1"),
        "tr_tier_exp_first": (1, "state-invalidated", "tr_ref_m1"),
        "tr_tier_exp_repeat": (1, "backend-unqualified", "tr_ref_m1"),
    }
    tr_results = {}
    for name, (exp_replay, exp_reason, ref_name) in expected_tr.items():
        tc = tr[name]
        cmp_ref = None
        eq_ok = True
        if ref_name is not None:
            cmp_ref = compare_logits(tr_dir / f"{name}.bin", ftr_dir / f"{ref_name}.bin")
            eq_ok = cmp_ref["exact_bytes_equal"] and cmp_ref["nonfinite_elements"] == 0
        ok = (
            tc["full_replay"] == exp_replay
            and tc["reason"] == exp_reason
            and tc["reused"] == 0
            and tc["live_groups"] == 0
            and eq_ok
        )
        if not ok:
            all_ok = False
        tr_results[name] = {
            "ok": ok,
            "case": tc,
            "expected_full_replay": exp_replay,
            "expected_reason": exp_reason,
            "vs_fresh_ref": cmp_ref,
        }
        print(f"  {'PASS' if ok else 'FAIL'} {name}: replay={tc['reason']} reused={tc['reused']} eff_b={tc['eff_b']} exact={eq_ok}", flush=True)

    # Verify portable->metal matches fresh Metal seed (0.0 byte-identical!)
    # and record portable (binary64) vs Metal (binary32 fused2) difference.
    pm_vs_seed = compare_logits(tr_dir / "tr_portable_to_metal.bin", tr_dir / "tr_metal_seed_p.bin")
    p_vs_m = compare_logits(tr_dir / "tr_metal_to_portable.bin", tr_dir / "tr_portable_to_metal.bin")
    tr_results["portable_to_metal_vs_metal_seed"] = pm_vs_seed
    tr_results["portable_b64_vs_metal_f32_note"] = p_vs_m
    if not pm_vs_seed["exact_bytes_equal"]:
        all_ok = False
    print(f"  {'PASS' if pm_vs_seed['exact_bytes_equal'] else 'FAIL'} portable_to_metal_vs_metal_seed: max_abs={pm_vs_seed['max_abs_diff']} exact={pm_vs_seed['exact_bytes_equal']}", flush=True)
    print(f"  INFO portable_b64_vs_metal_f32: max_abs={p_vs_m['max_abs_diff']:.6f} max_rel={p_vs_m['max_scaled_rel_diff']:.6f} (confirms why cross-tier reuse must invalidate)", flush=True)

    (EVIDENCE / "numerical-validation.json").write_text(json.dumps({
        "ok": all(v["ok"] for v in comparisons.values()),
        "model": MODEL,
        "vocab_elements": VOCAB,
        "logit_bytes": VOCAB_BYTES,
        "cases": comparisons,
    }, indent=2) + "\n")
    (EVIDENCE / "transition-matrix.json").write_text(json.dumps({
        "ok": all(v["ok"] for k, v in tr_results.items() if k in expected_tr) and pm_vs_seed["exact_bytes_equal"],
        "cases": tr_results,
    }, indent=2) + "\n")

    assert all_ok, "One or more numerical or transition checks FAILED"
    print("NUMERICAL AND TRANSITION VERIFICATION: ALL PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
