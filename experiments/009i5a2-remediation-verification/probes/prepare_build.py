"""Prepare private native outputs and test reference inputs in a source checkout."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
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
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relocate_reference(root, reference, copy, manifest):
    old_rpath = str(reference / "pinned-llama-build/bin")
    load_commands = subprocess.check_output(["otool", "-l", copy], text=True)
    if old_rpath in load_commands:
        local_rpath = os.path.relpath(root / "build/pinned-llama-build/bin", copy.parent)
        subprocess.run(["install_name_tool", "-rpath", old_rpath,
                        f"@loader_path/{local_rpath}", copy], check=True)
        subprocess.run(["codesign", "-f", "-s", "-", copy], check=True)
    manifest[str(copy.relative_to(root / "build"))] = digest(copy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("reference_build", type=Path)
    args = parser.parse_args()
    root = args.checkout.resolve()
    reference = args.reference_build.resolve()
    build = root / "build"
    scratch = build / "tmp/009i5a2"
    native = scratch / "native"
    native.mkdir(parents=True, exist_ok=True)
    assert build.resolve() != reference

    def run(command, **kwargs):
        print("+", " ".join(map(str, command)), flush=True)
        subprocess.run(command, cwd=root, check=True, **kwargs)

    env = dict(os.environ, XDG_CACHE_HOME=str(scratch / "generator-cache"))
    manifest = {"generated": {}, "reference_copies": {}, "staged_reference_sha256": {}}
    for generator, (library, stem) in GENERATORS.items():
        assembly = native / f"{stem}-forth-neon.s"
        obj = assembly.with_suffix(".o")
        dylib = native / f"{library}.dylib"
        with assembly.open("xb") as output:
            run(["gforth", f"src/arm64/generate{generator}.fs"], env=env, stdout=output)
        run(["clang", "-c", "-arch", "arm64", "-mcpu=native+dotprod", assembly, "-o", obj])
        # A relative install name resolves inside each checkout when a test
        # removes FORTHBRAIN_LIBDIR but retains cached native bindings.
        run(["clang", "-arch", "arm64", "-dynamiclib", obj,
             "-install_name", f"build/{dylib.name}", "-o", dylib])
        (build / dylib.name).symlink_to(dylib.relative_to(build))
        old_asm = reference / assembly.name
        manifest["generated"][dylib.name] = {
            "assembly": digest(assembly),
            "assembly_matches_preexisting": old_asm.is_file() and digest(assembly) == digest(old_asm),
            "dylib": digest(dylib),
            "preexisting_dylib": digest(reference / dylib.name),
        }

    for path in sorted(reference.iterdir()):
        reference_runner = path.name.startswith("llama-") and os.access(path, os.X_OK)
        comparison_library = path.suffix == ".dylib" and not path.name.startswith("libforth")
        if path.is_file() and (reference_runner or comparison_library):
            copy = build / path.name
            shutil.copy2(path, copy)
            manifest["reference_copies"][path.name] = digest(path)
            relocate_reference(root, reference, copy, manifest["staged_reference_sha256"])
    shutil.copytree(reference / "pinned-llama-build/bin",
                    build / "pinned-llama-build/bin", symlinks=True)
    shutil.copytree(reference / "pinned-ggml-source", build / "pinned-ggml-source",
                    ignore=shutil.ignore_patterns(".git"))
    (build / "models").mkdir(exist_ok=True)
    for model in sorted((reference / "models").glob("*.gguf")):
        (build / "models" / model.name).symlink_to(model)
    for fixture in ("r001_1/ggml_ops_harness", "scratch-009g3/refstep/t0/l_out-0.bin"):
        copy = build / fixture
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(reference / fixture, copy)
        manifest["reference_copies"][fixture] = digest(reference / fixture)
        if os.access(copy, os.X_OK):
            relocate_reference(root, reference, copy, manifest["staged_reference_sha256"])

    for name in ("regression-cache", "gforth-cache-009", "gforth-cache-r001"):
        cache = scratch / name
        run(["sh", "tools/cli/ensure-gforth-libcc.sh"],
            env=dict(os.environ, XDG_CACHE_HOME=str(cache)))
        if name != "regression-cache":
            (build / name).symlink_to(cache.relative_to(build))
    (scratch / "build-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
