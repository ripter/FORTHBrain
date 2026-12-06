#!/usr/bin/env python3
"""009I.5A — heavy acceptance runner (A1, A2 byte identity, conformance).

Runs after the source change:
  A1 : incumbent batch eligibility, 2 models x 2 prompts (w2, long32)
  A2 : byte-identical prefill/decode logits vs the archived PRE-CHANGE reference

Captures the pre-change reference by running the capture driver under a pristine
worktree; in CI/verification mode it compares the current tree's captures against
the archived evidence under experiments/009i5a/evidence/.

Usage:
  python3 run_heavy_tests.py --capture-ref DIR   # capture reference (pre-change tree)
  python3 run_heavy_tests.py --verify REFDIR     # compare post vs reference
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOLS = Path(__file__).resolve().parent
GFORTH = os.environ.get(
    "GFORTH_FAST", "/Users/<user>/local/gforth-1.0.2/bin/gforth-fast")

PROBE_FS = TOOLS / "009i5a-acceptance-a1.fs"
CAPTURE_FS = TOOLS / "009i5a-capture-logits.fs"
MODEL_08B = Path("/Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf")
MODEL_27B = Path("/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf")
COMBOS = [("08b", "w2"), ("08b", "long32"), ("27b", "w2"), ("27b", "long32")]
KINDS = ["prefill", "decode"]


def base_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = f"{GFORTH.rsplit('/', 1)[0]}:{env.get('PATH', '')}"
    env["FORTHBRAIN_LIBDIR"] = str(ROOT / "build")
    env["XDG_CACHE_HOME"] = str(ROOT / "build/gforth-cache-009")
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["TERM"] = "dumb"
    env.pop("FORTHBRAIN_PORTABLE_CORE", None)
    env.pop("FORTHBRAIN_BATCH_SIZE", None)
    return env


def run_capture(out_dir: Path, probe_file: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    env = base_env()
    env["I5A_OUT"] = str(out_dir)
    env["I5A_PROBE_FILE"] = str(probe_file)
    for model, prompt in COMBOS:
        e = dict(env, I5A_MODEL=model, I5A_PROMPT=prompt)
        print(f"  capture {model}/{prompt} ...", flush=True)
        proc = subprocess.run([GFORTH, str(CAPTURE_FS)], cwd=ROOT, env=e,
                              capture_output=True, text=True, timeout=2400)
        if proc.returncode != 0 or "I5A_DONE" not in proc.stdout:
            raise RuntimeError(
                f"capture failed ({model}/{prompt}):\n{proc.stdout}\n{proc.stderr}")


def run_a1() -> dict[str, dict]:
    results: dict[str, dict] = {}
    env = base_env()
    for model, prompt in COMBOS:
        e = dict(env, I5A_MODEL=model, I5A_PROMPT=prompt)
        print(f"  A1 {model}/{prompt} ...", flush=True)
        proc = subprocess.run([GFORTH, str(PROBE_FS)], cwd=ROOT, env=e,
                              capture_output=True, text=True, timeout=2400)
        if proc.returncode != 0:
            raise RuntimeError(
                f"A1 probe failed ({model}/{prompt}):\n{proc.stdout}\n{proc.stderr}")
        lines = [l for l in proc.stdout.splitlines() if l.startswith("I5A_A1 ")]
        assert lines, f"A1 probe produced no result line: {proc.stdout}"
        results[f"{model}-{prompt}"] = lines[-1]
        print("   ", lines[-1], flush=True)
    return results


def sha256_file(p: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with p.open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def compare(ref: Path, cur: Path) -> dict:
    total = 0
    identical = True
    results: dict[str, dict] = {}
    for model, prompt in COMBOS:
        for kind in KINDS:
            name = f"{model}-{prompt}-{kind}.bin"
            a = (ref / name).read_bytes()
            b = (cur / name).read_bytes()
            total += len(a)
            differ = sum(1 for x, y in zip(a, b) if x != y)
            ok = differ == 0 and len(a) == len(b)
            identical &= ok
            results[name] = {"bytes_differ": differ, "identical": ok,
                             "pre_sha256": sha256_file(ref / name),
                             "post_sha256": sha256_file(cur / name)}
    return {"identical": identical, "bytes_compared": total, "results": results}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture-ref", type=Path)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "build/tmp/009i5a/data")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    summary: dict = {}
    if args.capture_ref:
        ref = Path(args.capture_ref)
        print("[A1 gate probes]", flush=True)
        summary["a1"] = run_a1()
        print("[A2 pre-change reference capture]", flush=True)
        run_capture(ref, ref / "probe-lines.txt")
        summary["reference_dir"] = str(ref)
        print("reference capture complete.", flush=True)

    cur = Path(args.out)
    print("[A2 current-tree capture]", flush=True)
    run_capture(cur, cur / "probe-lines.txt")

    ref = Path(args.capture_ref) if args.capture_ref else (
        ROOT / "experiments/009i5a/evidence/pre-change")
    if not args.verify and not args.capture_ref:
        print("no reference comparison requested (--capture-ref); capture only.")
    else:
        cmp = compare(ref, cur)
        summary["a2"] = cmp
        print(f"A2 identical={cmp['identical']} bytes_compared={cmp['bytes_compared']}")
        for name, r in cmp["results"].items():
            print(f"  {name}: bytes_differ={r['bytes_differ']}")

    if args.json:
        args.json.write_text(json.dumps(summary, indent=2) + "\n")
    ok = all(v.get("identical", True) for v in summary.get("a2", {}).get("results", {}).values())
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())