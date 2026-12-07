"""Compare freshly generated 009I.5A.4 native assembly and libraries against the
pre-existing canonical build outputs, and record independent build provenance."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
MINE = ROOT / "build/tmp/009i5a4/build"
REF = ROOT / "build"

GENERATORS = {
    "": ("libforthneon", "dot"),
    "-q4_0-q8_0": ("libforth_q4q8", "dot-q4_0-q8_0"),
    "-gemv-q4_0-q8_0": ("libforth_gemv_q4q8", "gemv-q4_0-q8_0"),
    "-q8_0-q8_0": ("libforth_q8_0", "q8_0-q8_0"),
    "-q4_1-q8_1": ("libforth_q4_1", "q4_1-q8_1"),
    "-quantize": ("libforth_quantize", "quantize"),
    "-attn-cached": ("libforth_attn_cached", "attn-cached"),
    "-f16": ("libforth_f16", "f16"),
    "-bf16": ("libforth_bf16", "bf16"),
    "-ssm": ("libforth_ssm", "ssm"),
    "-gemm": ("libforth_gemm", "gemm"),
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


out = {
    "clang_version": subprocess.check_output(["clang", "--version"], text=True).splitlines()[0],
    "gforth_version": subprocess.check_output(["gforth-fast", "--version"], text=True).strip(),
    "libraries": {},
}
for _, (library, stem) in GENERATORS.items():
    asm = MINE / "native" / f"{stem}-forth-neon.s"
    dylib = MINE / "native" / f"{library}.dylib"
    ref_asm = REF / f"{stem}-forth-neon.s"
    ref_dylib = REF / f"{library}.dylib"
    out["libraries"][library] = {
        "assembly_sha256": digest(asm),
        "object_sha256": digest(MINE / "native" / f"{stem}-forth-neon.o"),
        "dylib_sha256": digest(dylib),
        "canonical_build_assembly_sha256": digest(ref_asm) if ref_asm.is_file() else None,
        "canonical_build_dylib_sha256": digest(ref_dylib) if ref_dylib.is_file() else None,
    }
    out["libraries"][library]["assembly_matches_canonical_build"] = (
        out["libraries"][library]["assembly_sha256"]
        == out["libraries"][library]["canonical_build_assembly_sha256"])

(MINE / "build-manifest.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
