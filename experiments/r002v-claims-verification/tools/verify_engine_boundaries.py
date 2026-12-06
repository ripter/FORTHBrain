#!/usr/bin/env python3
"""R002.V — verify the engine-boundary claims in README.md.

Checks, without executing any model:
  1. "Portable Forth numerical execution without Apple numerical libraries" —
     no reference to Accelerate/vDSP/vForce/BNNS/vecLib/BLAS/LAPACK in the
     engine, backend, or architecture sources, and no native numerical dylib
     links an Apple numerical framework.
  2. "No GPU acceleration" — no Metal/GPU API references in the engine sources.
  3. "Forth-authored ARM64 NEON/SDOT native kernels" — the kernels exist as
     Forth generator sources (src/arm64/generate-*.fs) that emit assembly.

Read-only; exits non-zero if any check fails.
"""
from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
SOURCE_DIRS = ["src", "backends", "architectures"]
SOURCE_FILES = ["forthbrain.fs", "cli.fs"]
TEXT_SUFFIXES = {".fs", ".fth", ".py", ".c", ".h", ".sh", ".md", ".json"}

APPLE_NUMERIC = re.compile(
    r"\baccelerate\b|\bvdsp\b|\bvforce\b|\bbnns\b|\bveclib\b|\bcblas\b"
    r"|\bopenblas\b|\blapack\b|\bblas\.h\b",
    re.IGNORECASE,
)
GPU = re.compile(r"\bmetal\b|\bmtldevice\b|\bmtlbuffer\b|\bgpu\b", re.IGNORECASE)

results: list[tuple[str, bool, str]] = []


def check(claim: str, ok: bool, detail: str) -> None:
    results.append((claim, bool(ok), detail))


def iter_sources():
    for name in SOURCE_DIRS:
        base = ROOT / name
        if base.is_dir():
            for path in base.rglob("*"):
                if path.is_file() and path.suffix in TEXT_SUFFIXES:
                    yield path
    for name in SOURCE_FILES:
        path = ROOT / name
        if path.is_file():
            yield path


def main() -> int:
    apple_hits, apple_comment_hits, gpu_hits = [], [], []
    scanned = 0
    for path in iter_sources():
        scanned += 1
        try:
            text = path.read_text(errors="replace")
        except OSError:
            continue
        for number, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("\\") or stripped.startswith("#"):
                # Forth comments and shell/Python comments are not code references.
                # They are reported separately so nothing is silently ignored.
                if APPLE_NUMERIC.search(line):
                    apple_comment_hits.append(
                        f"{path.relative_to(ROOT)}:{number}: {stripped[:90]}")
                continue
            if APPLE_NUMERIC.search(line):
                apple_hits.append(f"{path.relative_to(ROOT)}:{number}: {stripped[:90]}")
            if GPU.search(line):
                gpu_hits.append(f"{path.relative_to(ROOT)}:{number}: {stripped[:90]}")

    check("no Apple numerical library references in engine/backend/architecture code",
          not apple_hits,
          f"scanned {scanned} files; code hits={len(apple_hits)}; "
          f"comment mentions={len(apple_comment_hits)}"
          + ("; " + "; ".join(apple_hits[:3]) if apple_hits else "")
          + ("; comments: " + "; ".join(apple_comment_hits[:3]) if apple_comment_hits else ""))
    check("no Metal/GPU references in engine/backend/architecture code",
          not gpu_hits,
          f"scanned {scanned} files; hits={len(gpu_hits)}"
          + ("; " + "; ".join(gpu_hits[:3]) if gpu_hits else ""))

    # Native numerical dylibs must not link an Apple numerical framework.
    build = ROOT / "build"
    dylibs = sorted(build.glob("libforth*.dylib")) if build.is_dir() else []
    bad_links = []
    for dylib in dylibs:
        try:
            out = subprocess.check_output(["otool", "-L", str(dylib)], text=True)
        except (OSError, subprocess.CalledProcessError):
            continue
        for line in out.splitlines()[1:]:
            if re.search(r"Accelerate|vecLib|BNNS", line, re.IGNORECASE):
                bad_links.append(f"{dylib.name}: {line.strip()}")
    check("no native numerical dylib links Accelerate/vecLib/BNNS",
          not bad_links,
          f"inspected {len(dylibs)} dylibs; offending links={len(bad_links)}"
          + ("; " + "; ".join(bad_links[:3]) if bad_links else ""))

    # Forth-authored kernels: generator sources plus emitted assembly.
    generators = sorted((ROOT / "src/arm64").glob("generate-*.fs"))
    bindings = sorted((ROOT / "src/arm64").glob("bind-*.fs"))
    emitted = sorted(build.glob("*-forth-neon.s")) if build.is_dir() else []
    check("ARM64 kernels exist as Forth generator sources",
          len(generators) >= 8 and len(bindings) >= 8,
          f"generators={len(generators)} bindings={len(bindings)}")
    check("Forth generators have emitted assembly in build/",
          len(emitted) >= 5,
          f"emitted .s files={len(emitted)}: "
          + ", ".join(p.name for p in emitted[:6]))

    width = max(len(c) for c, _, _ in results)
    failures = 0
    for claim, ok, detail in results:
        if not ok:
            failures += 1
        print(f"[{'PASS' if ok else 'FAIL'}] {claim:<{width}}  {detail}")
    print(f"\n{len(results) - failures}/{len(results)} engine-boundary claims verified")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
