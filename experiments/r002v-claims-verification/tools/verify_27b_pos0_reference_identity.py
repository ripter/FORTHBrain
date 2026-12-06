#!/usr/bin/env python3
"""R002.V — independent re-verification of the 27B position-zero identity claim.

README.md and docs/research.md state that under the R001 reference-compatible
numerical profile, all 64 text-trunk layers, the final hidden state, and all
248,320 logits are byte-identical to the pinned llama.cpp reference capture at
position zero for the recorded token (760). R001.M recorded the digests:

  hidden: d6aa798f126f870976cecc9e9aeb6d548e5753cd34becdd0910b40603ad97b31
  logits: 4c9707b1bb7649300b02020d40644781b19ef4dd51930f7658aa169f4650a30e

This tool re-runs that single-token pass at the current HEAD with the same
configuration R001.M used — pure portable execution (FORTHBRAIN_PORTABLE_CORE=1,
FORTHBRAIN_LIBDIR unset) plus `q35m-use-reference-compatible` — dumps the final
hidden state and the full logits as raw little-endian binary32, and compares
SHA-256 against the recorded digests. The dump procedure (q35m-step, q35m-hidden,
q35m-vocab) follows experiments/r001-numerical-fidelity/r001_5_27b_fidelity/
evaluate_27b.py so the hashed bytes are the same quantities.

This is position-zero evidence only; it does not test multi-token agreement,
which the archives record as unresolved.

No production file is modified. Raw dumps are written under build/ and only
their digests, sizes and the run log are archived.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "experiments/r002v-claims-verification"
EVIDENCE = EXP / "evidence"
OUT = ROOT / "build/r002v/pos0"
TARGET = Path("/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf")
TOKEN = 760

EXPECTED_HIDDEN = "d6aa798f126f870976cecc9e9aeb6d548e5753cd34becdd0910b40603ad97b31"
EXPECTED_LOGITS = "4c9707b1bb7649300b02020d40644781b19ef4dd51930f7658aa169f4650a30e"
EXPECTED_HIDDEN_BYTES = 20480     # 5,120 binary32 values
EXPECTED_LOGITS_BYTES = 993280    # 248,320 binary32 values

GFORTH = shutil.which("gforth-fast") or "/Users/<user>/local/gforth-1.0.2/bin/gforth-fast"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timeout", type=int, default=3600)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    hidden_f = OUT / "hidden.f32"
    logits_f = OUT / "logits.f32"
    for stale in (hidden_f, logits_f):
        if stale.exists():
            stale.unlink()

    model = str((ROOT / "src/qwen35-model.fs").resolve())
    code = f"""
require {model}
s" {TARGET}" brain-open
q35m-validate-target-27b
q35m-init
q35m-use-reference-compatible
16 q35m-alloc
q35m-reset
q35m-ops-info
q35m-vocab 4 * allocate throw Value lbuf
s" {hidden_f}" w/o bin create-file throw Value hfd
s" {logits_f}" w/o bin create-file throw Value ofd
: go
  utime drop
  {TOKEN} lbuf q35m-step
  q35m-hidden hfd write-file throw
  lbuf q35m-vocab 4 * ofd write-file throw
  utime drop swap - ." TOTAL_STEP_US=" . cr
  hfd close-file throw
  ofd close-file throw
  lbuf free throw
  q35m-free brain-close ;
go bye
"""

    env = os.environ.copy()
    env["XDG_CACHE_HOME"] = str(ROOT / "build/gforth-cache-r001")
    env["FORTHBRAIN_PORTABLE_CORE"] = "1"
    env.pop("FORTHBRAIN_LIBDIR", None)          # pure portable: no native backend
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["TERM"] = "dumb"

    started = time.time()
    timed_out = False
    try:
        proc = subprocess.run(
            [GFORTH], input=code, text=True, env=env,
            capture_output=True, timeout=args.timeout,
        )
        rc, stdout, stderr = proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as exc:
        rc, timed_out = -9, True
        stdout = (exc.stdout or b"").decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = (exc.stderr or b"").decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
    wall = time.time() - started

    log = EVIDENCE / "27b-pos0-reference-identity.log"
    log.write_text(
        "R002.V — 27B position-zero reference-compatible identity re-verification\n"
        f"token={TOKEN} configuration=pure portable + q35m-use-reference-compatible\n"
        f"gforth={GFORTH}\n"
        f"exit_status={rc} timed_out={timed_out} wall_seconds={wall:.1f}\n"
        "--- stdout ---\n" + stdout +
        "\n--- stderr ---\n" + stderr
    )

    result = {
        "claim": "27B reference-compatible profile: 100% byte identity at position zero "
                 "(64 trunk layers, final hidden state, 248,320 logits) for token 760",
        "configuration": {
            "profile": "q35m-use-reference-compatible",
            "execution": "pure portable (FORTHBRAIN_PORTABLE_CORE=1, FORTHBRAIN_LIBDIR unset)",
            "token": TOKEN,
            "context_capacity": 16,
        },
        "exit_status": rc,
        "timed_out": timed_out,
        "wall_seconds": round(wall, 1),
        "hidden": {
            "expected_sha256": EXPECTED_HIDDEN,
            "measured_sha256": sha256_file(hidden_f) if hidden_f.is_file() else None,
            "expected_bytes": EXPECTED_HIDDEN_BYTES,
            "measured_bytes": hidden_f.stat().st_size if hidden_f.is_file() else None,
        },
        "logits": {
            "expected_sha256": EXPECTED_LOGITS,
            "measured_sha256": sha256_file(logits_f) if logits_f.is_file() else None,
            "expected_bytes": EXPECTED_LOGITS_BYTES,
            "measured_bytes": logits_f.stat().st_size if logits_f.is_file() else None,
        },
        "scope_limit": "position zero only; multi-token agreement remains unresolved in the archives",
    }
    hidden_ok = result["hidden"]["measured_sha256"] == EXPECTED_HIDDEN
    logits_ok = result["logits"]["measured_sha256"] == EXPECTED_LOGITS
    sizes_ok = (result["hidden"]["measured_bytes"] == EXPECTED_HIDDEN_BYTES
                and result["logits"]["measured_bytes"] == EXPECTED_LOGITS_BYTES)
    result["verdict"] = ("PASS" if (rc == 0 and hidden_ok and logits_ok and sizes_ok)
                         else "FAIL")
    result["checks"] = {
        "run_succeeded": rc == 0 and not timed_out,
        "hidden_digest_matches": hidden_ok,
        "logits_digest_matches": logits_ok,
        "dump_sizes_match": sizes_ok,
    }

    (EVIDENCE / "27b-pos0-reference-identity.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
