#!/usr/bin/env python3
"""Rebuild only the 008A quantizer in a private temp tree; compare selected blocks."""
import ctypes as ct
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = "9aaac83fe10c77da3a2855675a7783766f63d5db"
BUILD = ROOT / "build"
TEMP = "/private/var/folders/7q/gswjs6k54fx6y9pk9kj4vksm0000gn/T/opencode"


def run(cmd, **kwargs):
    return subprocess.run(cmd, check=True, capture_output=True, **kwargs)


def bind(lib, name, result):
    f = getattr(lib, name)
    f.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t]
    f.restype = result
    return f


def encode(fn, x, size):
    out = np.full(size, 0xa5, dtype=np.uint8)
    rc = fn(x.ctypes.data, out.ctypes.data, len(x))
    return rc, bytes(out)


def describe(b):
    d, s = struct.unpack_from("<HH", b)
    return {"d_hex": f"{d:04x}", "s_hex": f"{s:04x}",
            "q_first_8_signed": list(struct.unpack_from("<8b", b, 4)),
            "sha_or_bytes": b.hex()}


def main():
    with tempfile.TemporaryDirectory(prefix="008c-q81-", dir=TEMP) as td:
        scratch = Path(td)
        archive = run(["git", "archive", BASE, "src",
                       "experiments/008a-independent-review/quant-edge.fs"], cwd=ROOT).stdout
        run(["tar", "-xf", "-", "-C", td], input=archive)
        old_build = scratch / "build"
        old_build.mkdir()
        for lib in BUILD.glob("*.dylib"):
            if lib.name != "libforth_quantize.dylib":
                (old_build / lib.name).symlink_to(lib)
        asm = run(["gforth", "src/arm64/generate-quantize.fs"], cwd=scratch).stdout
        (old_build / "old.s").write_bytes(asm)
        run(["clang", "-c", "-arch", "arm64", "-mcpu=native+dotprod",
             str(old_build / "old.s"), "-o", str(old_build / "old.o")])
        run(["clang", "-arch", "arm64", "-dynamiclib", str(old_build / "old.o"),
             "-o", str(old_build / "libforth_quantize.dylib")])
        env = dict(os.environ, FORTHBRAIN_LIBDIR=str(old_build),
                   XDG_CACHE_HOME=str(scratch / "cache"), TMPDIR=str(scratch))
        env.pop("FORTHBRAIN_UPDATE_ARCHIVES", None)
        old_edge = run(["gforth-fast", "-e",
                        "include src/model-forward.fs "
                        "include experiments/008a-independent-review/quant-edge.fs"],
                       cwd=scratch, env=env, text=True)
        assert "finite_2048_q4_1_dot NaN" in old_edge.stdout
        assert "finite_2048_d_s_portable_native 19464 31744 19464 31744" in old_edge.stdout

        old = bind(ct.CDLL(str(old_build / "libforth_quantize.dylib")),
                   "quantize_f32_q8_1_forth_neon", None)
        new = bind(ct.CDLL(str(BUILD / "libforth_quantize.dylib")),
                   "quantize_f32_q8_1_forth_neon", ct.c_int)
        ggml = bind(ct.CDLL(str(BUILD / "libggml_opt_driver.dylib")),
                    "ggml_quant_q8_1", None)
        rng = np.random.default_rng(812)
        cases = {
            "uniform_2047": np.full(32, 2047, dtype=np.float32),
            "uniform_2048": np.full(32, 2048, dtype=np.float32),
            "mixed_cancel_3000": np.array([3000]*16 + [-3000]*16, dtype=np.float32),
            "ordinary_seed812": rng.normal(0, 1.5, 32).astype(np.float32),
            "tiny_uniform_1e-37": np.full(32, 1e-37, dtype=np.float32),
            "tiny_mixed_zero": np.array([1e-37]*8 + [-1e-37]*8 + [0.0]*16, dtype=np.float32),
            "nonfinite_nan": np.array([np.nan] + [1.0]*31, dtype=np.float32),
        }
        lines = [f"include {ROOT / 'src/model-forward.fs'}",
                 ': sv ( a n ca u -- ) w/o create-file throw dup >r write-file throw r> close-file throw ;']
        for i, (name, x) in enumerate(cases.items()):
            (scratch / f"in{i}").write_bytes(x.tobytes())
            lines += [
                f"create x{i} {x.nbytes} allot create q{i} {len(x)//32*36} allot",
                f's" {scratch / f"in{i}"}" r/o open-file throw value f{i}',
                f"x{i} {x.nbytes} f{i} read-file throw drop f{i} close-file throw",
                f'." PORTABLE_{i}=" x{i} q{i} {len(x)} quantize-f32>q8_1-scalar-checked . cr',
                f'q{i} {len(x)//32*36} s" {scratch / f"q{i}"}" sv',
            ]
        lines += ["bye"]
        source = scratch / "new-check.fs"
        source.write_text("\n".join(lines) + "\n")
        env["FORTHBRAIN_LIBDIR"] = str(BUILD)
        probe = run(["gforth-fast", str(source)], cwd=ROOT, env=env, text=True)
        statuses = {
            int(line.split("=")[0].split("_")[1]): int(line.split("=")[1])
            for line in probe.stdout.splitlines() if line.startswith("PORTABLE_")
        }
        result = {}
        for i, (name, x) in enumerate(cases.items()):
            _, old_bytes = encode(old, x, 36)
            status, current = encode(new, x, 36)
            _, ref = encode(ggml, x, 36)
            portable = (scratch / f"q{i}").read_bytes()
            result[name] = {
                "native_status": status, "portable_status": statuses[i],
                "current_native_equals_previous_native": current == old_bytes,
                "current_portable_equals_native": portable == current if status == 0 else None,
                "current_equals_ggml": current == ref if status == 0 else None,
                "current": describe(current) if status == 0 else None,
                "previous_native": describe(old_bytes),
                "pinned_ggml": describe(ref),
            }
            assert statuses[i] == status
        assert result["uniform_2048"]["native_status"] == 3
        assert result["nonfinite_nan"]["native_status"] == 1
        for name in ("uniform_2047", "mixed_cancel_3000", "ordinary_seed812"):
            assert result[name]["current_native_equals_previous_native"]
            assert result[name]["current_portable_equals_native"]
            assert result[name]["current_equals_ggml"]
        assert result["tiny_uniform_1e-37"]["native_status"] == 0
        assert result["tiny_uniform_1e-37"]["current_native_equals_previous_native"]
        assert result["tiny_uniform_1e-37"]["current_portable_equals_native"]
        assert not result["tiny_uniform_1e-37"]["current_equals_ggml"]
        print(json.dumps({
            "baseline_commit": BASE,
            "old_reviewer_probe_stdout": old_edge.stdout,
            "old_reviewer_probe_stderr": old_edge.stderr,
            "new_portable_probe_stdout": probe.stdout,
            "cases": result,
            "note": "Old native quantizer is rebuilt from 008A Git source in a private temporary tree. Current build and pinned GGML are pre-existing local artifacts; no archives are written.",
        }, indent=2))


if __name__ == "__main__":
    main()
