#!/usr/bin/env python3
"""Capture the execution environment for an experiment archive.

Writes environment.json into the experiment directory given as argv[1]
(default: this tool's own experiment). Read-only with respect to the
repository; it only queries the host and the Git working tree.
"""
from __future__ import annotations

import json
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def run(*argv: str) -> str:
    try:
        return subprocess.check_output(argv, cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def run_merged(*argv: str) -> str:
    """Like run(), but keeps stderr (gforth prints its version banner there)."""
    try:
        proc = subprocess.run(argv, cwd=ROOT, text=True, capture_output=True)
        return (proc.stdout + proc.stderr).strip()
    except OSError:
        return "unavailable"


def sysctl(name: str) -> str:
    return run("sysctl", "-n", name)


def main() -> int:
    if len(sys.argv) > 1:
        target = (ROOT / sys.argv[1]).resolve()
    else:
        target = Path(__file__).resolve().parents[1]
    target.mkdir(parents=True, exist_ok=True)

    import numpy  # noqa: PLC0415  (import here so a missing numpy is visible)

    models = {
        "smollm2_135m_q4_0": ROOT / "build/models/SmolLM2-135M-Instruct-Q4_0.gguf",
        "qwen35_0_8b_q8_k_xl": Path("/Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"),
        "qwen38_27b_q8_k_xl": Path("/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"),
    }
    model_info = {}
    for key, path in models.items():
        model_info[key] = {
            "path": str(path),
            "present": path.is_file(),
            "bytes": path.stat().st_size if path.is_file() else None,
        }

    env = {
        "experiment": target.name,
        "captured_utc": run("date", "-u", "+%Y-%m-%dT%H:%M:%SZ"),
        "git": {
            "head": run("git", "rev-parse", "HEAD"),
            "head_subject": run("git", "log", "-1", "--pretty=%s"),
            "branch": run("git", "rev-parse", "--abbrev-ref", "HEAD"),
            "status_porcelain": run("git", "status", "--porcelain"),
        },
        "host": {
            "cpu_brand": sysctl("machdep.cpu.brand_string"),
            "logical_cpus": sysctl("hw.ncpu"),
            "performance_cores": sysctl("hw.perflevel0.physicalcpu"),
            "efficiency_cores": sysctl("hw.perflevel1.physicalcpu"),
            "memory_bytes": sysctl("hw.memsize"),
            "feat_dotprod": sysctl("hw.optional.arm.FEAT_DotProd"),
            "feat_i8mm": sysctl("hw.optional.arm.FEAT_I8MM"),
            "feat_bf16": sysctl("hw.optional.arm.FEAT_BF16"),
            "platform": platform.platform(),
            "macos": run("sw_vers", "-productVersion"),
            "macos_build": run("sw_vers", "-buildVersion"),
        },
        "toolchain": {
            "gforth": run_merged("gforth-fast", "--version").splitlines()[0]
            if run_merged("gforth-fast", "--version") else "unavailable",
            "clang": run("clang", "--version").splitlines()[0] if run("clang", "--version") else "unavailable",
            "python": sys.version.split()[0],
            "numpy": numpy.__version__,
        },
        "models": model_info,
        "environment_notes": [
            "A pre-existing orphaned bare 'gforth-fast' process (PID 46634, PPID 1, "
            "no script argument, no model open) was spinning at 100% CPU for ~95 minutes "
            "before this round. It was terminated with user approval before any timed "
            "measurement; see evidence/00-pre-round-orphan-process.txt in the R002.B archive.",
            "No local model advisor, LLM server, or competing benchmark was run during timed passes.",
        ],
    }

    out = target / "environment.json"
    out.write_text(json.dumps(env, indent=2) + "\n")
    print(f"wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
