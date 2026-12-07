"""Regenerate the Forth-authored ARM64 NEON native libraries into a private
009I.5A.4 build directory and record provenance.

Independent of the 009I.5A.3 build outputs: assembly is regenerated from the
current src/arm64/generate*.fs sources and compiled here.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("build", type=Path)
    args = parser.parse_args()
    root = args.checkout.resolve()
    build = args.build.resolve()
    native = build / "native"
    native.mkdir(parents=True, exist_ok=True)
    cache = build / "generator-cache"
    env = dict(os.environ, XDG_CACHE_HOME=str(cache))
    manifest = {"generated": {}}

    def run(command, **kwargs):
        print("+", " ".join(map(str, command)), flush=True)
        subprocess.run(command, cwd=root, check=True, env=env, **kwargs)

    for generator, (library, stem) in GENERATORS.items():
        assembly = native / f"{stem}-forth-neon.s"
        obj = assembly.with_suffix(".o")
        dylib = native / f"{library}.dylib"
        with assembly.open("xb") as output:
            run(["gforth", f"src/arm64/generate{generator}.fs"], stdout=output)
        run(["clang", "-c", "-arch", "arm64", "-mcpu=native+dotprod", assembly, "-o", obj])
        run(["clang", "-arch", "arm64", "-dynamiclib", obj,
             "-install_name", f"build/{dylib.name}", "-o", dylib])
        link = build / dylib.name
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(dylib.relative_to(build))
        manifest["generated"][dylib.name] = {
            "assembly": digest(assembly),
            "object": digest(obj),
            "dylib": digest(dylib),
        }

    manifest["clang_version"] = subprocess.check_output(
        ["clang", "--version"], text=True).splitlines()[0]
    manifest["gforth_version"] = subprocess.check_output(
        ["gforth", "--version"], text=True).splitlines()[0]
    (build / "build-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("manifest:", build / "build-manifest.json")


if __name__ == "__main__":
    main()
