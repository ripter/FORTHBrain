#!/usr/bin/env python3
"""009I.5A — A2 byte-identity verifier + run orchestrator.

Compares pre-change and post-change logit captures byte-for-byte:

    <model>-<prompt>-prefill.bin   (vocab*4 bytes, last prefill-token logits)
    <model>-<prompt>-decode.bin    (vocab*4 bytes, final decode-token logits)

model  in {08b, 27b}, prompt in {w2, long32}, nw 8/10 -> 8 files per side.

Also prints the gate probe report for the record.

Usage:
    python3 009i5a-verify-identity.py --pre DIR --post DIR
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CAPTURE_FS = Path(__file__).resolve().parent / "009i5a-capture-logits.fs"
GFORTH = os.environ.get(
    "GFORTH_FAST", "/Users/<user>/local/gforth-1.0.2/bin/gforth-fast")
EXPECTED_SHA = {
    "08b": "167183aecc0735359970e977c21a88c7d69112be06aa5d2df27c0d2a23662805",
    "27b": "af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377",
}

COMBOS = [("08b", "w2"), ("08b", "long32"), ("27b", "w2"), ("27b", "long32")]
FILES = ["prefill", "decode"]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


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


def capture(out_dir: Path, probe_file: Path | None = None) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    env = base_env()
    if probe_file:
        env["I5A_PROBE_FILE"] = str(probe_file)
    env["I5A_OUT"] = str(out_dir)
    produced: dict[str, Path] = {}
    for model, prompt in COMBOS:
        e = dict(env, I5A_MODEL=model, I5A_PROMPT=prompt)
        print(f"  capture {model} {prompt} ...", flush=True)
        proc = subprocess.run([GFORTH, str(CAPTURE_FS)], cwd=ROOT, env=e,
                              capture_output=True, text=True, timeout=2400)
        if proc.returncode != 0 or "I5A_DONE" not in proc.stdout:
            raise RuntimeError(
                f"capture failed ({model}/{prompt}):\n{proc.stdout}\n{proc.stderr}")
        for kind in FILES:
            produced[f"{model}-{prompt}-{kind}"] = out_dir / f"{model}-{prompt}-{kind}.bin"
    return produced


def compare(pre: dict[str, Path], post: dict[str, Path]) -> dict:
    results: dict[str, dict] = {}
    total_pre = 0
    total_08b = 0
    for model, prompt in COMBOS:
        for kind in FILES:
            key = f"{model}-{prompt}-{kind}"
            a = pre[key]
            b = post[key]
            ab = a.read_bytes()
            bb = b.read_bytes()
            if len(ab) != len(bb):
                raise RuntimeError(f"{key}: length mismatch "
                                   f"{len(ab)} vs {len(bb)}")
            differ = sum(1 for x, y in zip(ab, bb) if x != y)
            results[key] = {
                "pre_bytes": len(ab),
                "decode_bytes": len(ab),
                "bytes_differ": differ,
                "pre_sha256": hashlib.sha256(ab).hexdigest(),
                "post_sha256": hashlib.sha256(bb).hexdigest(),
                "identical": differ == 0,
            }
            total_pre += len(ab)
            if model == "08b":
                total_08b += len(ab)
            print(f"  {key}: bytes_differ={differ}")
    all_zero = all(v["identical"] for v in results.values())
    return {
        "identical": all_zero,
        "bytes_compared": total_pre,
        "combinations": len(results),
        "results": results,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--pre", type=Path)
    p.add_argument("--post", type=Path)
    p.add_argument("--capture-pre", action="store_true",
                   help="run the pre-change capture into --pre")
    p.add_argument("--capture-post", action="store_true",
                   help="run the post-change capture into --post")
    p.add_argument("--json", type=Path, help="write machine-readable results")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if not args.pre or not args.post:
        print("error: --pre and --post directories are required")
        return 2
    pre = Path(args.pre)
    post = Path(args.post)
    if args.capture_pre:
        cap_path = pre / "probe-lines.txt"
        print("[pre-change capture]", flush=True)
        produced = capture(pre, cap_path)
        (pre / "pre-manifest.json").write_text(
            __import__("json").dumps(
                {k: {"sha256": sha256_file(v)} for k, v in produced.items()},
                indent=2) + "\n")
    if args.capture_post:
        cap_path = post / "probe-lines.txt"
        print("[post-change capture]", flush=True)
        capture(post, cap_path)
    result = compare(_manifest(pre), _manifest(post))
    if args.json:
        args.json.write_text(
            __import__("json").dumps(result, indent=2) + "\n")
    print(f"A2 identical={result['identical']} "
          f"bytes_compared={result['bytes_compared']}")
    return 0 if result["identical"] else 1


def _manifest(d: Path) -> dict[str, Path]:
    produced: dict[str, Path] = {}
    for model, prompt in COMBOS:
        for kind in FILES:
            produced[f"{model}-{prompt}-{kind}"] = d / f"{model}-{prompt}-{kind}.bin"
    return produced


if __name__ == "__main__":
    sys.exit(main())