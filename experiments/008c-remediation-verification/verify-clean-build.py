#!/usr/bin/env python3
"""Exercise README clean build in an isolated 008B export, never in an archive."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
BASE = "9dbd531eaf57eed1e2f0840467f6f593879bdea6"
TEMP = "/private/var/folders/7q/gswjs6k54fx6y9pk9kj4vksm0000gn/T/opencode"
LLAMA = "/Users/<user>/dev/llama.cpp"
MODEL = ROOT / "build/models/SmolLM2-135M-Instruct-Q4_0.gguf"


def hashes(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (root / "experiments").rglob("*") if p.is_file()}


def main():
    expected = "bcc3af2849ad6095af57e9b5cd43775256efdc66e306acb529172f92d0c04b03"
    assert hashlib.sha256(MODEL.read_bytes()).hexdigest() == expected
    archive = subprocess.run(["git", "archive", BASE], cwd=ROOT,
                             capture_output=True, check=True).stdout
    with tempfile.TemporaryDirectory(prefix="008c-clean-", dir=TEMP) as td:
        root = Path(td)
        subprocess.run(["tar", "-xf", "-", "-C", td], input=archive, check=True)
        (root / "build/models").mkdir(parents=True)
        (root / "build/models" / MODEL.name).symlink_to(MODEL)
        before = hashes(root)
        env = dict(os.environ, LLAMA_SOURCE=LLAMA, JOBS="4",
                   FORTHBRAIN_LIBDIR=str(root / "build"),
                   XDG_CACHE_HOME=str(root / "build/gforth-cache"),
                   OPENBLAS_NUM_THREADS="1", TMPDIR=td)
        env.pop("FORTHBRAIN_UPDATE_ARCHIVES", None)
        build = subprocess.run(["sh", "bench/build-all.sh"], cwd=root, env=env,
                               capture_output=True, text=True, timeout=360)
        tests = None
        if build.returncode == 0:
            tests = subprocess.run(
                [sys.executable, "-m", "unittest", "-v", "tests.test_remediation_008b",
                 "tests.test_act_probe.TestActProbe.test_01_observation_interventions_guards_and_oracle_match"],
                cwd=root, env=env, capture_output=True, text=True, timeout=180)
        tiny = None
        if build.returncode == 0:
            tiny_source = """
import ctypes as c, json, numpy as n
x = n.full(32, 1e-37, dtype=n.float32)
libs = [c.CDLL('build/libforth_quantize.dylib'), c.CDLL('build/libggml_opt_driver.dylib')]
f, g = libs[0].quantize_f32_q8_1_forth_neon, libs[1].ggml_quant_q8_1
for fn in (f, g): fn.argtypes = [c.c_void_p, c.c_void_p, c.c_size_t]
f.restype = c.c_int
g.restype = None
a, b = n.zeros(36, dtype=n.uint8), n.zeros(36, dtype=n.uint8)
status = f(x.ctypes.data, a.ctypes.data, 32)
g(x.ctypes.data, b.ctypes.data, 32)
print(json.dumps({'native_status': status, 'forth_hex': a.tobytes().hex(), 'ggml_hex': b.tobytes().hex(), 'bytes_equal': bool(n.array_equal(a, b))}))
assert status == 0 and not n.array_equal(a, b)
"""
            tiny = subprocess.run([sys.executable, "-c", tiny_source], cwd=root, env=env,
                                  capture_output=True, text=True, timeout=30)
        after = hashes(root)
        changed = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
        log = ROOT / "experiments/008c-remediation-verification/clean-build-verified.log"
        log.write_text("$ LLAMA_SOURCE=/Users/<user>/dev/llama.cpp JOBS=4 sh bench/build-all.sh\n"
                       + build.stdout + build.stderr +
                       ("\n$ python3 -m unittest -v tests.test_remediation_008b "
                        "tests.test_act_probe.TestActProbe.test_01_observation_interventions_guards_and_oracle_match\n"
                        + tests.stdout + tests.stderr if tests else "\nTests not run: build failed.\n")
                       + ("\n$ independently compare tiny Q8_1 block against freshly built GGML\n"
                          + tiny.stdout + tiny.stderr if tiny else ""))
        result = {
            "baseline": BASE, "isolated_export": True, "hermetic": False,
            "model_sha256": expected, "model_reused_via_symlink": True,
            "local_llama_source": LLAMA,
            "build_command": "LLAMA_SOURCE=/Users/<user>/dev/llama.cpp JOBS=4 sh bench/build-all.sh",
            "build_exit": build.returncode,
            "test_command": "python3 -m unittest -v tests.test_remediation_008b tests.test_act_probe.TestActProbe.test_01_observation_interventions_guards_and_oracle_match",
            "test_exit": tests.returncode if tests else None,
            "fresh_build_tiny_q8_1_probe_exit": tiny.returncode if tiny else None,
            "fresh_build_tiny_q8_1_probe": json.loads(tiny.stdout) if tiny and tiny.returncode == 0 else None,
            "archive_files_checked": len(before), "archive_changes": changed,
            "raw_log": "experiments/008c-remediation-verification/clean-build-verified.log",
        }
        print(json.dumps(result, indent=2))
        if build.returncode or not tests or tests.returncode or not tiny or tiny.returncode or changed:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
