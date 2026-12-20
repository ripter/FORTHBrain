#!/usr/bin/env python3
"""Explicit B=1..32 qualification addendum on BOTH Qwen3.5-0.8B and Qwen3.8-27B."""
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
MODEL_08B = os.environ.get("FORTHBRAIN_QWEN35_08B", str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"))
MODEL_27B = os.environ.get("FORTHBRAIN_QWEN38_27B", str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"))
R003E_WORKLOADS = ROOT / "experiments/r003e-metal-qwen27b/evidence/workloads.json"

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)


def run_one(mtag: str, model: str, nw: int, mode: str, out_dir: Path,
            card_file: Path | None = None, debug: bool = False, fail_phase: str | None = None) -> str:
    env = os.environ.copy()
    env.pop("FORTHBRAIN_METAL_FAIL", None)
    env.update({
        "TMPDIR": str(TMP),
        "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "BQ_MODEL": model,
        "BQ_MODE": mode,
        "BQ_DIR": str(out_dir),
        "BQ_WORKERS": str(nw),
        "FORTHBRAIN_METAL_WEIGHT_MODE": "nocopy",
        "FORTHBRAIN_METAL_KERNEL": "opt",
    })
    if card_file:
        env["BQ_CARD"] = str(card_file)
    if debug:
        env["MTL_DEBUG_LAYER"] = "1"
    if fail_phase:
        env["FORTHBRAIN_METAL_FAIL"] = fail_phase
    code, out = bench_pids.run_recorded(
        [GFORTH, str(EXP / "forth/b32-qual-test.fs")],
        env=env, cwd=ROOT, pid_dir=PID_DIR, timeout=300,
        task=f"r003f2-b32q-{mtag}-{mode}",
    )
    (EVIDENCE / f"b32q-{mtag}-{mode}.log").write_text(out)
    assert code == 0, f"b32q {mtag}/{mode} failed:\n{out[-1500:]}"
    if debug and "Metal API Validation" in out and "Error" in out:
        raise AssertionError(f"Metal API Validation error in {mtag}/{mode}")
    return out


def main() -> int:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    qdir = TMP / "b32qual"
    qdir.mkdir(parents=True, exist_ok=True)
    r3e = json.loads(R003E_WORKLOADS.read_text())
    card27 = qdir / "card27.ids"
    card27.write_text(" ".join(str(x) for x in r3e["workloads"]["card185"]["token_ids"]) + "\n")
    card08 = qdir / "card08.ids"
    card08.write_text(" ".join(str(min(x, 100000)) for x in r3e["workloads"]["card185"]["token_ids"]) + "\n")

    results = {}
    all_ok = True
    for mtag, model, nw, cfile in [
        ("08b", MODEL_08B, 8, card08),
        ("27b", MODEL_27B, 10, card27),
    ]:
        mdir = qdir / mtag
        mdir.mkdir(parents=True, exist_ok=True)
        print(f"=== B=32 qual: {mtag} ===", flush=True)
        t0 = time.monotonic()
        qout = run_one(mtag, model, nw, "qual", mdir, card_file=cfile)
        dout = run_one(mtag, model, nw, "debug", mdir, debug=True)
        fout = run_one(mtag, model, nw, "fault", mdir, fail_phase="group_wait")
        dt = time.monotonic() - t0

        checks = {}
        for ref, cand in [
            ("b16_p17", "b32_p17"),
            ("b16_p55", "b32_p55"),
            ("b16_card", "b32_card"),
            ("b32_p17", "inc_b32_repeat"),
            ("inc_b32_ext25", "inc_b32_to_b16"),
            ("inc_b32_ext25", "inc_b16_to_b32"),
        ]:
            eq = (mdir / f"{ref}.f32").read_bytes() == (mdir / f"{cand}.f32").read_bytes()
            checks[f"{ref}=={cand}"] = eq
            if not eq:
                all_ok = False
        overmax_ok = "B32Q_OVERMAX ok=1 max_b=32 b33_rejected=1" in qout
        inc_lines = [ln for ln in qout.splitlines() if ln.startswith("B32Q_INC ")]
        case_lines = [ln for ln in qout.splitlines() if ln.startswith("B32Q_CASE ")]
        debug_ok = "PASS test=b32_debug live_bufs=0 live_grps=0" in dout
        fault_ok = "PASS test=b32_fault " in fout and "live_bufs=0 live_grps=0" in fout
        inc_ok = all("reason=none" in ln for ln in inc_lines) and len(inc_lines) == 4
        clean = "B32Q_DONE live_bufs=0 live_grps=0" in qout
        mok = all(checks.values()) and overmax_ok and debug_ok and fault_ok and inc_ok and clean
        if not mok:
            all_ok = False
        results[mtag] = {
            "ok": mok,
            "wall_s": round(dt, 2),
            "overmax_ok": overmax_ok,
            "logit_byte_eq_checks": checks,
            "case_lines": case_lines,
            "inc_lines": inc_lines,
            "inc_ok": inc_ok,
            "debug_layer_ok": debug_ok,
            "group_wait_fault_ok": fault_ok,
            "clean": clean,
        }
        print(f"  {mtag}: ok={mok} checks={checks} overmax={overmax_ok} inc={inc_ok} debug={debug_ok} fault={fault_ok}", flush=True)

    (EVIDENCE / "b32-qualification.json").write_text(json.dumps({
        "qualified_max_batch": 32,
        "all_ok": all_ok,
        "models": results,
    }, indent=2) + "\n")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
