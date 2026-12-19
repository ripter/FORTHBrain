#!/usr/bin/env python3
"""012E — bounded Qwen3.8-27B direct-engine complete-logit validation.

Runs:
  1. pre-remediation baseline (b661e97) parity probe in an extracted scratch tree;
  2. HEAD parity probe in the repository checkout;
  3. an independent fresh process doing forced full replays of each phase's
     exact token history on HEAD;
  4. byte-level SHA-256 comparison of all complete FP32 logit vectors.

Configuration (identical for baseline, HEAD, and fresh):
  native backend, one worker, batch 1, greedy, capacity 32, state reuse enabled.

Raw binary captures stay under build/tmp/012e/captures/ (gitignored);
this script archives the digest rows, state counters, histories, and raw logs.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ASSIGN = ROOT / "experiments/012e-alpha2-release-preparation"
TMP = ROOT / "build/tmp/012e"
CAPTURES = TMP / "captures"
BASELINE_REV = "b661e97204ec6fcd0fd4b25917cc95a8d9e5f4b4"
MODEL_ENV = "FORTHBRAIN_QWEN38_27B"
EXPECTED_SHA = "af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377"
EXPECTED_BYTES = 31_457_991_680
PROBE = ASSIGN / "probes/qwen27b_parity.fs"
PHASES = ("prefill", "decode", "continuation", "edit")
VOCAB = 248_320
PHASE_BYTES = VOCAB * 4
RUN = runpy.run_path(str(ROOT / "tools/bench-pids.py"))["run_recorded"]
GFORTH = os.environ.get("FORTHBRAIN_GFORTH") or shutil.which("gforth-fast") or "gforth-fast"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def model_identity() -> dict:
    p = Path(os.environ[MODEL_ENV])
    filesize = p.stat().st_size
    digest = sha256(p)
    return {
        "path_env": MODEL_ENV,
        "filename": p.name,
        "bytes": filesize,
        "sha256": digest,
        "expected_bytes": EXPECTED_BYTES,
        "expected_sha256": EXPECTED_SHA,
        "identity_verified": filesize == EXPECTED_BYTES and digest == EXPECTED_SHA,
    }


def prepare_baseline() -> Path:
    dest = TMP / f"baseline-{BASELINE_REV[:7]}"
    marker = dest / "forthbrain.fs"
    if not marker.exists():
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True)
        tar = TMP / f"baseline-{BASELINE_REV[:7]}.tar"
        with tar.open("wb") as fh:
            subprocess.run(
                ["git", "archive", BASELINE_REV, "forthbrain.fs", "src",
                 "architectures", "backends", "chat", "tools", "tests/test-paths.fs"],
                cwd=ROOT, stdout=fh, check=True,
            )
        subprocess.run(["tar", "-xf", str(tar), "-C", str(dest)], check=True)
        tar.unlink()
        (dest / "build").mkdir(exist_ok=True)
        for lib in (ROOT / "build").glob("libforth*.dylib"):
            shutil.copy2(lib, dest / "build" / lib.name)
    return dest


def parse_parity_log(text: str) -> dict:
    states = {}
    histories = {}
    for line in text.splitlines():
        m = re.match(r"^(prefill|decode|continuation|edit)\s+used=(-?\d+)\s+sampled=(-?\d+)\s+reused=(-?\d+)\s+replay=(-?\d+)\s+batch=(-?\d+)$", line.strip())
        if m:
            states[m.group(1)] = {
                "used": int(m.group(2)), "sampled": int(m.group(3)),
                "reused": int(m.group(4)), "replay": int(m.group(5)),
                "batch": int(m.group(6)),
            }
        m = re.match(r"^history\s+(prefill|decode|continuation|edit)\s*=\s*(.*)$", line.strip())
        if m:
            histories[m.group(1)] = [int(x) for x in m.group(2).split(",") if x]
    return {"states": states, "histories": histories}


def run_parity(root: Path, capture: Path, task: str) -> dict:
    env = dict(os.environ)
    env["MODE"] = "native"
    env["MODEL_FILE"] = os.environ[MODEL_ENV]
    env["CAPTURE"] = str(capture)
    env["FORTHBRAIN_LIBDIR"] = str(root / "build")
    env["XDG_CACHE_HOME"] = str(TMP / "cache")
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["TERM"] = "xterm-256color"
    rc, text = RUN(
        [GFORTH, "forthbrain.fs", str(PROBE)],
        cwd=root, env=env, pid_dir=TMP / "pids", timeout=3600, task=task,
    )
    parsed = parse_parity_log(text)
    return {"exit_status": rc, "raw_text": text, **parsed}


def fresh_script(script_path: Path, histories: dict, capture_path: Path) -> None:
    lines = [
        "\\ 012E fresh-process forced full-replay complete-logit probe.",
        "Variable outfd",
        "Variable phase-count 0 phase-count !",
    ]
    for phase in PHASES:
        toks = histories[phase]
        lines.append(f"Create ids-{phase} " + " , ".join(str(t) for t in toks) + " ,")
    lines += [
        ": save-vector ( -- )",
        "  cgen-logits-buf fb-model-vocab 4 * outfd @ write-file throw ;",
        ": fresh-phase ( ids n la lu -- )",
        "  { ids n la lu }",
        "  ids n 0 fb-generate-tokens drop",
        "  fb-context-used n <> abort\" fresh used mismatch\"",
        "  fb-last-full-replay? 0= abort\" fresh path was not a full replay\"",
        "  save-vector",
        "  phase-count @ 1+ phase-count !",
        "  .\" fresh-phase=\" phase-count @ 0 .r .\" name=\" la lu type"
        " .\" used=\" fb-context-used 0 .r .\" replay=\" fb-last-full-replay? 0 .r cr ;",
        ": run ( -- )",
        "  fb-use-native",
        "  1 fb-set-workers 1 fb-set-batch-size",
        "  s\" MODEL_FILE\" getenv 32 fb-load",
        "  fb-sampler-greedy 0 fb-set-stream true fb-set-state-reuse",
        f"  s\" {capture_path}\" w/o create-file throw outfd !",
    ]
    for phase in PHASES:
        n = len(histories[phase])
        lines.append(f"  ids-{phase} {n} s\" {phase}\" fresh-phase")
    lines += [
        "  outfd @ close-file throw",
        "  .\" FRESH_PARITY_DONE phases=\" phase-count @ 0 .r cr",
        "  fb-close ;",
        "run bye",
    ]
    script_path.write_text("\n".join(lines) + "\n")


def run_fresh(histories: dict, capture: Path) -> dict:
    script = TMP / "fresh-27b.fs"
    fresh_script(script, histories, capture)
    env = dict(os.environ)
    env["MODEL_FILE"] = os.environ[MODEL_ENV]
    env["FORTHBRAIN_LIBDIR"] = str(ROOT / "build")
    env["XDG_CACHE_HOME"] = str(TMP / "cache")
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["TERM"] = "xterm-256color"
    rc, text = RUN(
        [GFORTH, "forthbrain.fs", str(script)],
        cwd=ROOT, env=env, pid_dir=TMP / "pids", timeout=3600,
        task="012e-27b-fresh-replay",
    )
    return {"exit_status": rc, "raw_text": text}


def phase_digests(path: Path) -> list[dict]:
    data = path.read_bytes()
    if len(data) != PHASE_BYTES * len(PHASES):
        raise SystemExit(f"{path}: size {len(data)} != {PHASE_BYTES * len(PHASES)}")
    rows = []
    off = 0
    for phase in PHASES:
        chunk = data[off:off + PHASE_BYTES]
        rows.append({"phase": phase, "bytes": len(chunk), "sha256": hashlib.sha256(chunk).hexdigest()})
        off += PHASE_BYTES
    return rows


def main() -> int:
    CAPTURES.mkdir(parents=True, exist_ok=True)
    (ASSIGN / "raw").mkdir(parents=True, exist_ok=True)
    ident = model_identity()
    if not ident["identity_verified"]:
        raise SystemExit(f"27B model provenance mismatch: {ident}")

    baseline_tree = prepare_baseline()
    baseline_cap = CAPTURES / "27b-baseline.bin"
    head_cap = CAPTURES / "27b-head.bin"
    fresh_cap = CAPTURES / "27b-fresh.bin"

    print("running baseline parity...", flush=True)
    base = run_parity(baseline_tree, baseline_cap, "012e-27b-baseline-parity")
    print("baseline exit", base["exit_status"], "states", base["states"], flush=True)
    (ASSIGN / "raw/27b-baseline-parity.log").write_text(base["raw_text"])

    print("running HEAD parity...", flush=True)
    head = run_parity(ROOT, head_cap, "012e-27b-head-parity")
    print("HEAD exit", head["exit_status"], "states", head["states"], flush=True)
    (ASSIGN / "raw/27b-head-parity.log").write_text(head["raw_text"])

    if base["exit_status"] != 0 or head["exit_status"] != 0:
        raise SystemExit("parity probe failed; see raw logs")
    if head["histories"].keys() != set(PHASES):
        raise SystemExit("missing histories in HEAD parity log")

    print("running independent fresh full-replay process...", flush=True)
    fresh = run_fresh(head["histories"], fresh_cap)
    print("fresh exit", fresh["exit_status"], flush=True)
    (ASSIGN / "raw/27b-fresh-replay.log").write_text(fresh["raw_text"])
    if fresh["exit_status"] != 0:
        raise SystemExit("fresh replay failed; see raw logs")

    base_dig = phase_digests(baseline_cap)
    head_dig = phase_digests(head_cap)
    fresh_dig = phase_digests(fresh_cap)
    for b, h, f in zip(base_dig, head_dig, fresh_dig):
        b["head_sha256"] = h["sha256"]
        b["fresh_sha256"] = f["sha256"]
        b["baseline_matches_head"] = b["sha256"] == h["sha256"]
        b["fresh_matches_head"] = f["sha256"] == h["sha256"]
        h["baseline_matches_head"] = b["baseline_matches_head"]
        h["fresh_matches_head"] = b["fresh_matches_head"]
        f["baseline_matches_head"] = b["baseline_matches_head"]
        f["fresh_matches_head"] = b["fresh_matches_head"]

    out = {
        "schema_version": "1.0.0",
        "assignment": "012E",
        "model_identity": ident,
        "configuration": "native backend, one worker, batch 1, greedy, capacity 32, "
                         "state reuse enabled, streaming off; fresh process per revision "
                         "and an independent fresh process for forced full replays",
        "baseline_revision": BASELINE_REV,
        "head_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "vocab_size": VOCAB,
        "phase_order": list(PHASES),
        "phases": base_dig,
        "baseline_states": base["states"],
        "head_states": head["states"],
        "histories": head["histories"],
        "baseline_states_equal_head": base["states"] == head["states"],
        "decode_commit_evidence": {
            "prefill_used": head["states"].get("prefill", {}).get("used"),
            "decode_used": head["states"].get("decode", {}).get("used"),
            "decode_sampled": head["states"].get("decode", {}).get("sampled"),
            "committed_decode_forwards": (head["states"].get("decode", {}).get("used", 0)
                                          - head["states"].get("prefill", {}).get("used", 0)),
            "continuation_reused": head["states"].get("continuation", {}).get("reused"),
            "continuation_sampled": head["states"].get("continuation", {}).get("sampled"),
            "edit_replay": head["states"].get("edit", {}).get("replay"),
            "note": "state counters and complete vectors are captured after an actual committed "
                    "decode forward (used increases 2 -> 3); prefill-only captures are not used "
                    "for decode equivalence.",
        },
        "all_phases_baseline_equal_head": all(p["baseline_matches_head"] for p in base_dig),
        "all_phases_fresh_equal_head": all(p["fresh_matches_head"] for p in fresh_dig),
        "compared_bytes_per_revision": PHASE_BYTES * len(PHASES),
        "differing_bytes_baseline_vs_head": 0 if all(p["baseline_matches_head"] for p in base_dig) else None,
        "differing_bytes_fresh_vs_head": 0 if all(p["fresh_matches_head"] for p in fresh_dig) else None,
        "raw_logs": ["raw/27b-baseline-parity.log", "raw/27b-head-parity.log", "raw/27b-fresh-replay.log"],
        "captures_location": "build/tmp/012e/captures (binary; digest rows above are the permanent record)",
    }
    out_path = ASSIGN / "27b-validation-results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0 if (out["all_phases_baseline_equal_head"] and out["all_phases_fresh_equal_head"]) else 1


if __name__ == "__main__":
    sys.exit(main())
