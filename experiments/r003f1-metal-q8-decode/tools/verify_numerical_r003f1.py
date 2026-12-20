#!/usr/bin/env python3
"""R003.F.1 Milestone 2 — Verify complete 248,320-float logit equivalence on
BOTH Qwen3.5-0.8B and Qwen3.8-27B, plus archive unqualified simd_exp contrast.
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
TMP = ROOT / "build/tmp/r003f1"
PID_DIR = TMP / "pids"
LOGIT_BASE = TMP / "logits"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL_08B = os.environ.get("FORTHBRAIN_QWEN35_08B", str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"))
MODEL_27B = os.environ.get("FORTHBRAIN_QWEN38_27B", str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"))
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
    max_scaled_rel = 0.0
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
                srel = d / max(1.0, abs(a))
                if srel > max_scaled_rel:
                    max_scaled_rel = srel
    return {
        "ref": ref_path.name,
        "cand": cand_path.name,
        "bytes": len(cb),
        "byte_identical": byte_eq,
        "mismatches": mismatches,
        "nonfinite": nonfinite,
        "max_abs_diff": max_abs,
        "max_scaled_rel_diff": max_scaled_rel,
        "ref_top1": ref_top,
        "cand_top1": cand_top,
        "top1_match": (ref_top == cand_top),
    }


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


def run_probe(mtag: str, model: str, workers: int, tag: str, mode: str,
              batch: int, kernel: str = "opt", overlay_r002: bool = False) -> tuple[Path, str]:
    ldir = LOGIT_BASE / mtag / tag
    ldir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.pop("FORTHBRAIN_METAL_FAIL", None)
    env.update({
        "TMPDIR": str(TMP),
        "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "R003F1_MODEL": model,
        "R003F1_MODE": mode,
        "R003F1_KERNEL": kernel,
        "R003F1_BATCH": str(batch),
        "R003F1_LOGIT_DIR": str(ldir),
        "R003F1_CONTEXT": "1024",
        "R003F1_WORKERS": str(workers),
        "R003F1_OVERLAY_R002": "1" if overlay_r002 else "0",
        "FORTHBRAIN_METAL_WEIGHT_MODE": "nocopy",
    })
    cmd = [GFORTH, str(EXP / "forth/numerical-r003f1-probe.fs")]
    t0 = time.monotonic()
    code, out = bench_pids.run_recorded(
        cmd, env=env, cwd=ROOT, pid_dir=PID_DIR, timeout=600,
        task=f"r003f1-num-{mtag}-{tag}",
    )
    dt = time.monotonic() - t0
    (EVIDENCE / f"numerical-{mtag}-{tag}.log").write_text(out)
    print(f"  [{mtag}] probe {tag:18s} rc={code} wall={dt:.1f}s", flush=True)
    assert code == 0, f"probe {mtag}/{tag} failed:\n{out[-1500:]}"
    return ldir, out


def verify_model(mtag: str, model: str, workers: int) -> tuple[dict, dict]:
    comparisons = []
    streams = {}
    cases_meta = {}

    cpu_dir, cpu_out = run_probe(mtag, model, workers, "cpu_r002", "fresh_cpu", 8)
    streams.update({k: v["ids"] for k, v in parse_lines(cpu_out, "STREAM ").items()})
    cases_meta["cpu_r002"] = parse_lines(cpu_out, "CASE ")

    # Incumbent b1 reference (grouped B=16)
    b1_dir, b1_out = run_probe(mtag, model, workers, "metal_b1_b16", "fresh_metal_b", 16, kernel="b1")
    cases_meta["metal_b1_b16"] = parse_lines(b1_out, "CASE ")
    for s in range(4):
        c = compare_logits(cpu_dir / f"cpu_p17_s{s}.f32", b1_dir / f"mb_p17_s{s}.f32")
        c["group"] = f"metal_b1_b16:p17:s{s}"
        comparisons.append(c)

    # Optimized opt sync (B=1)
    sync_dir, sync_out = run_probe(mtag, model, workers, "metal_opt_sync", "fresh_metal_sync", 1, kernel="opt")
    cases_meta["metal_opt_sync"] = parse_lines(sync_out, "CASE ")
    for s in range(4):
        c = compare_logits(cpu_dir / f"cpu_p17_s{s}.f32", sync_dir / f"sync_p17_s{s}.f32")
        c["group"] = f"metal_opt_sync:p17:s{s}"
        comparisons.append(c)

    # Optimized opt across B=1,2,4,8,16,32 and R002 overlay B=16
    for bs, overlay in [(1, False), (2, False), (4, False), (8, False), (16, False), (32, False), (16, True)]:
        tag = f"metal_opt_r002_b{bs}" if overlay else f"metal_opt_b{bs}"
        mdir, mout = run_probe(mtag, model, workers, tag, "fresh_metal_b", bs, kernel="opt", overlay_r002=overlay)
        cases_meta[tag] = parse_lines(mout, "CASE ")
        if bs == 16 and not overlay:
            streams.update({k: v["ids"] for k, v in parse_lines(mout, "STREAM ").items()})
        p_tags = ["p17", "p16", "p55", "p25", "p17_edit"] if bs in (1, 8, 16) else ["p17"]
        for pt in p_tags:
            for s in range(4):
                c_cpu = compare_logits(cpu_dir / f"cpu_{pt}_s{s}.f32", mdir / f"mb_{pt}_s{s}.f32")
                c_cpu["group"] = f"{tag}:{pt}:s{s}:vs_cpu"
                comparisons.append(c_cpu)
        if bs == 16 and not overlay:
            for s in range(4):
                c_b1 = compare_logits(b1_dir / f"mb_p17_s{s}.f32", mdir / f"mb_p17_s{s}.f32")
                c_b1["group"] = f"{tag}:p17:s{s}:vs_b1"
                comparisons.append(c_b1)

    # Incremental reuse & kernel/backend transitions
    inc_dir, inc_out = run_probe(mtag, model, workers, "metal_inc", "inc_metal", 16, kernel="opt")
    inc_meta = parse_lines(inc_out, "INC ")
    trans_meta = parse_lines(inc_out, "TRANS ")
    for name, ref_file in [
        ("inc_repeat_s0", "cpu_p17_s0.f32"),
        ("inc_samp_s0", "cpu_p17_s0.f32"),
        ("inc_p25_s0", "cpu_p25_s0.f32"),
        ("inc_edit_s0", "cpu_p17_edit_s0.f32"),
        ("inc_recover_s0", "cpu_p17_s0.f32"),
        ("trans_opt_to_b1_s0", "cpu_p17_s0.f32"),
        ("trans_b1_to_opt_s0", "cpu_p17_s0.f32"),
        ("trans_b4_to_opt_s0", "cpu_p17_s0.f32"),
        ("trans_simd_to_opt_s0", "cpu_p17_s0.f32"),
        ("trans_n2m_s0", "cpu_p17_s0.f32"),
        ("trans_g2s_s0", "cpu_p17_s0.f32"),
        ("trans_s2g_s0", "cpu_p17_s0.f32"),
    ]:
        c = compare_logits(cpu_dir / ref_file, inc_dir / f"{name}.f32")
        c["group"] = name
        comparisons.append(c)

    # Unqualified contrast: simd_exp (free-order simd_sum)
    simd_dir, simd_out = run_probe(mtag, model, workers, "simd_exp", "simd_exp", 16, kernel="simd_exp")
    simd_streams = {k: v["ids"] for k, v in parse_lines(simd_out, "STREAM ").items()}
    simd_cmps = []
    for s in range(4):
        c = compare_logits(cpu_dir / f"cpu_p17_s{s}.f32", simd_dir / f"simd_p17_s{s}.f32")
        c["group"] = f"simd_exp:p17:s{s}:vs_cpu"
        simd_cmps.append(c)
    simd_eval = {
        "model": model,
        "mtag": mtag,
        "kernel": "q8_0_projection_simd_fast_r4",
        "qualified_for_tier": False,
        "all_byte_identical": all(c["byte_identical"] for c in simd_cmps),
        "any_nonfinite": any(c["nonfinite"] > 0 for c in simd_cmps),
        "max_abs_diff": max(c["max_abs_diff"] for c in simd_cmps),
        "max_scaled_rel_diff": max(c["max_scaled_rel_diff"] for c in simd_cmps),
        "r003bc_gates": {
            "nonfinite_zero": all(c["nonfinite"] == 0 for c in simd_cmps),
            "max_abs_le_0_25": max(c["max_abs_diff"] for c in simd_cmps) <= 0.25,
            "max_scaled_rel_le_0_05": max(c["max_scaled_rel_diff"] for c in simd_cmps) <= 0.05,
        },
        "greedy_stream_match_cpu": (simd_streams.get("simd_greedy") == streams.get("cpu_greedy")),
        "streams": {"cpu_greedy": streams.get("cpu_greedy"), "simd_greedy": simd_streams.get("simd_greedy")},
        "comparisons": simd_cmps,
    }

    # Check transition replay reasons
    expected_reasons = {
        "opt_to_b1": "state-invalidated",
        "b1_repeat": "none",
        "b1_to_opt": "state-invalidated",
        "opt_to_b4": "state-invalidated",
        "b4_repeat": "backend-unqualified",
        "b4_to_opt": "state-invalidated",
        "opt_to_simd": "state-invalidated",
        "simd_repeat": "backend-unqualified",
        "simd_to_opt": "state-invalidated",
        "m2n": "state-invalidated",
        "n2m": "state-invalidated",
        "g2s": "state-invalidated",
        "s2g": "state-invalidated",
    }
    trans_ok = all(trans_meta.get(k, {}).get("reason") == v for k, v in expected_reasons.items())
    all_byte_eq = all(c["byte_identical"] for c in comparisons)
    any_nonfinite = any(c["nonfinite"] > 0 for c in comparisons)
    stream_ok = (
        streams.get("cpu_greedy") == streams.get("metal_b16_greedy") and
        streams.get("cpu_seeded") == streams.get("metal_b16_seeded")
    )
    out = {
        "model": model,
        "vocab_size": VOCAB,
        "bytes_per_logit_vector": EXPECT_BYTES,
        "comparison_count": len(comparisons),
        "all_byte_identical": all_byte_eq,
        "any_nonfinite": any_nonfinite,
        "max_abs_diff_overall": max((c["max_abs_diff"] for c in comparisons), default=0.0),
        "max_scaled_rel_diff_overall": max((c["max_scaled_rel_diff"] for c in comparisons), default=0.0),
        "stream_match": stream_ok,
        "transitions_ok": trans_ok,
        "expected_transition_reasons": expected_reasons,
        "streams": streams,
        "cases_meta": cases_meta,
        "incremental_meta": inc_meta,
        "transition_meta": trans_meta,
        "comparisons": comparisons,
    }
    return out, simd_eval


def main() -> int:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    ok_all = True
    simd_all = {}
    for mtag, model, nw in [
        ("08b", MODEL_08B, 8),
        ("27b", MODEL_27B, 10),
    ]:
        print(f"\n=== Whole-model numerical qualification: {mtag} ===", flush=True)
        res, simd_ev = verify_model(mtag, model, nw)
        (EVIDENCE / f"numerical-validation-{mtag}.json").write_text(json.dumps(res, indent=2) + "\n")
        simd_all[mtag] = simd_ev
        print(f"  RESULT {mtag}: {res['comparison_count']} cmps, "
              f"byte_eq={res['all_byte_identical']}, max_abs={res['max_abs_diff_overall']}, "
              f"nonfin={res['any_nonfinite']}, stream={res['stream_match']}, "
              f"trans_ok={res['transitions_ok']}")
        if not res["transitions_ok"]:
            for k, v in res["expected_transition_reasons"].items():
                got = res["transition_meta"].get(k, {}).get("reason")
                if got != v:
                    print(f"    TRANS DIFF {k}: expected={v} got={got}")
        if not (res["all_byte_identical"] and not res["any_nonfinite"] and res["stream_match"] and res["transitions_ok"]):
            ok_all = False
            for c in res["comparisons"]:
                if not c["byte_identical"]:
                    print(f"    DIFF {c['group']}: max_abs={c['max_abs_diff']} mism={c['mismatches']}")
        print(f"  SIMD_EXP {mtag}: byte_eq={simd_ev['all_byte_identical']}, "
              f"max_abs={simd_ev['max_abs_diff']:.6f}, max_srel={simd_ev['max_scaled_rel_diff']:.6f}, "
              f"gates={simd_ev['r003bc_gates']}, greedy_eq={simd_ev['greedy_stream_match_cpu']}")

    (EVIDENCE / "simd-unqualified-eval.json").write_text(json.dumps(simd_all, indent=2) + "\n")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
