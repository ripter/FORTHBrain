"""Experiment 009HR.1 — correctness and memory-safety remediation tests.

Focused regression coverage for the confirmed 009H.R findings:

* F01/F02 public continuation and rebuild transaction boundaries;
* F05 component-reset invalidation and F06 reallocation readiness;
* F04 native DeltaNet scalar-tail widths not divisible by four;
* convolution ABI preservation across the external exp call;
* exception identity and stack hygiene on recurrent and attention failures;
* recurrent Q8 activation-scratch sizing derived from validated dimensions;
* the 27B configuration guard remains enabled.
"""
from __future__ import annotations

import ctypes
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
import sys as _fb_sys
if str(Path(__file__).resolve().parents[1]) not in _fb_sys.path:
    _fb_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import fb_config


import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.gguf_ref import parse_gguf_independent  # noqa: E402

SMALL = fb_config.qwen08b_model()
TARGET = fb_config.qwen27b_model()
TARGET_JSON = (ROOT / "experiments/009hr-independent-engineering-review/target.json")
BUILD = ROOT / "build" / "009hr1-remediation"
GFORTH = shutil.which("gforth-fast") or shutil.which("gforth")


def forth_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items()
           if k not in {"FORTHBRAIN_LIBDIR", "FORTHBRAIN_PORTABLE_CORE"}}
    env["FORTHBRAIN_PORTABLE_CORE"] = "1"
    env["FORTHBRAIN_QWEN35_08B"] = str(SMALL)
    env["XDG_CACHE_HOME"] = str(ROOT / "build" / "gforth-cache-009")
    env["OPENBLAS_NUM_THREADS"] = "1"
    return env


def run_forth_file(path: Path, timeout: int = 900) -> str:
    p = subprocess.run([GFORTH, str(path)], cwd=ROOT, env=forth_env(),
                       capture_output=True, text=True, timeout=timeout)
    out = p.stdout + p.stderr
    if p.returncode != 0 or "error:" in out or "Backtrace" in out:
        raise AssertionError(f"{path.name} failed rc={p.returncode}\n{out[-5000:]}")
    return out


def parse_lines(text: str) -> dict[str, str]:
    d: dict[str, str] = {}
    for line in text.splitlines():
        for part in re.split(r"\s+(?=[A-Z][A-Z0-9_]*=)", line.strip()):
            if "=" in part:
                k, v = part.split("=", 1)
                d[k.strip()] = v.strip()
    return d


def nums(text: str) -> list[int]:
    return [int(x) for x in text.split()]


def build_ssm_lib() -> Path:
    BUILD.mkdir(parents=True, exist_ok=True)
    asm = BUILD / "ssm.s"
    obj = BUILD / "ssm.o"
    lib = BUILD / "libforth_ssm.dylib"
    with asm.open("w") as f:
        subprocess.run([GFORTH, "src/arm64/generate-ssm.fs"], cwd=ROOT,
                       stdout=f, check=True, timeout=120)
    subprocess.run(["clang", "-c", "-arch", "arm64", str(asm), "-o", str(obj)],
                   cwd=ROOT, check=True, timeout=120)
    subprocess.run(["clang", "-arch", "arm64", "-dynamiclib", str(obj), "-o", str(lib)],
                   cwd=ROOT, check=True, timeout=120)
    return lib


def load_ssm(lib: Path):
    dll = ctypes.CDLL(str(lib))
    delta = dll.ssm_delta_f32_forth_neon
    delta.argtypes = [ctypes.c_void_p] * 8
    delta.restype = None
    conv = dll.ssm_conv_f32_forth_neon
    conv.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_size_t, ctypes.c_size_t]
    conv.restype = None
    return delta, conv


def fill(n: int, seed: int) -> np.ndarray:
    return ((((np.arange(n) + seed) % 137) - 31).astype(np.float32)
            * np.float32(0.001))


def delta_reference(st: np.ndarray, q: np.ndarray, k: np.ndarray, v: np.ndarray,
                    decay: np.ndarray, beta: np.ndarray, steps: int):
    nv, sk = v.shape
    nk = k.shape[0]
    M = st.astype(np.float64).copy()
    out = np.zeros((nv, sk), dtype=np.float32)
    for _ in range(steps):
        for h in range(nv):
            hk = h % nk
            Mh = (M[h] * decay[h]).astype(np.float32).astype(np.float64)
            pred = Mh @ k[hk].astype(np.float64)
            d = ((v[h].astype(np.float64) - pred)
                 * float(beta[h])).astype(np.float32).astype(np.float64)
            Mh = (Mh + np.outer(d, k[hk].astype(np.float64)))
            Mh = Mh.astype(np.float32).astype(np.float64)
            M[h] = Mh
            out[h] = (Mh @ q[hk].astype(np.float64) / np.sqrt(sk)).astype(np.float32)
    return M.astype(np.float32), out


def conv_reference(x: np.ndarray, hist: np.ndarray, w: np.ndarray, cd: int, kk: int):
    nh = kk - 1
    out = np.empty(cd, dtype=np.float32)
    newhist = np.empty(max(1, cd * nh), dtype=np.float32)
    for ch in range(cd):
        acc = np.float64(0.0)
        for t in range(nh):
            acc += np.float64(hist[ch * nh + t]) * np.float64(w[ch * kk + t])
        acc += np.float64(x[ch]) * np.float64(w[ch * kk + nh])
        y = acc / (1.0 + math.exp(-acc))
        out[ch] = np.float32(y)
        for t in range(max(0, nh - 1)):
            newhist[ch * nh + t] = hist[ch * nh + t + 1]
        if nh:
            newhist[ch * nh + nh - 1] = x[ch]
    return out, newhist


@unittest.skipUnless(sys.platform == "darwin" and platform.machine() == "arm64",
                     "ARM64 macOS native SSM build required")
class Test009HR1Native(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if GFORTH is None:
            raise unittest.SkipTest("gforth not found")
        cls.lib = build_ssm_lib()
        cls.delta, cls.conv = load_ssm(cls.lib)

    def test_01_delta_unaligned_analytic_tail(self):
        # Zero state, v=2, k=3, beta=1, decay=1: every corrected entry is 6.
        for sk in (1, 2, 3, 5, 6, 7, 9, 13, 17, 31, 33, 127, 129):
            state = np.zeros((1, sk, sk), dtype=np.float32)
            vec = np.float32
            ones = np.full(sk, 1.0, dtype=vec)
            keys = np.full(sk, 3.0, dtype=vec)
            values = np.full(sk, 2.0, dtype=vec)
            out = np.zeros(sk, dtype=np.float32)
            dims = np.array([1, 1, sk], dtype=np.uint64)
            self.delta(state.ctypes.data, ones.ctypes.data, keys.ctypes.data,
                       values.ctypes.data,
                       np.array([1.0], dtype=np.float64).ctypes.data,
                       np.array([1.0], dtype=np.float32).ctypes.data,
                       out.ctypes.data, dims.ctypes.data)
            np.testing.assert_array_equal(
                state, np.full((1, sk, sk), 6.0, dtype=np.float32),
                err_msg=f"sk={sk}")
            expected_out = np.float32(6.0 * math.sqrt(sk))
            self.assertLessEqual(float(np.abs(out - expected_out).max()), 1e-5,
                                 f"sk={sk}")

    def test_02_delta_unaligned_multistep_reference(self):
        for nv, nk, sk in ((1, 1, 1), (2, 1, 3), (3, 1, 5), (2, 2, 7),
                           (3, 2, 6), (5, 3, 13)):
            state = fill(nv * sk * sk, 0).reshape(nv, sk, sk).copy()
            st_ref, out_ref = delta_reference(
                state, fill(nk * sk, 1).reshape(nk, sk),
                fill(nk * sk, 2).reshape(nk, sk),
                fill(nv * sk, 3).reshape(nv, sk),
                np.full(nv, 0.9, dtype=np.float64),
                np.full(nv, np.float32(0.5), dtype=np.float32), 3)
            q = fill(nk * sk, 1).reshape(nk, sk)
            k = fill(nk * sk, 2).reshape(nk, sk)
            v = fill(nv * sk, 3).reshape(nv, sk)
            decay = np.full(nv, 0.9, dtype=np.float64)
            beta = np.full(nv, np.float32(0.5), dtype=np.float32)
            out = np.zeros((nv, sk), dtype=np.float32)
            dims = np.array([nv, nk, sk], dtype=np.uint64)
            for _ in range(3):
                self.delta(state.ctypes.data, q.ctypes.data, k.ctypes.data,
                           v.ctypes.data, decay.ctypes.data, beta.ctypes.data,
                           out.ctypes.data, dims.ctypes.data)
            self.assertLessEqual(float(np.abs(state - st_ref).max()), 1e-6,
                                 (nv, nk, sk))
            self.assertLessEqual(float(np.abs(out - out_ref).max()), 1e-6,
                                 (nv, nk, sk))

    def test_03_convolution_abi_shapes(self):
        for kk in (1, 2, 3, 4, 5, 8):
            for cd in (1, 3, 5, 7, 13, 17, 31, 33):
                nh = kk - 1
                x = fill(cd, 0)
                hist = fill(cd * nh, 1)
                w = fill(cd * kk, 7)
                out = np.zeros(cd, dtype=np.float32)
                newhist = np.zeros(max(1, cd * nh), dtype=np.float32)
                self.conv(x.ctypes.data, hist.ctypes.data, out.ctypes.data,
                          newhist.ctypes.data, w.ctypes.data, cd, kk)
                ref, ref_new = conv_reference(x, hist, w, cd, kk)
                self.assertLessEqual(float(np.abs(out - ref).max()), 1e-6,
                                     f"cd={cd} kk={kk}")
                np.testing.assert_array_equal(newhist[:cd * nh],
                                              ref_new[:cd * nh],
                                              err_msg=f"cd={cd} kk={kk}")

    def test_04_generated_assembly_abi_guard(self):
        asm = (BUILD / "ssm.s").read_text()
        conv = asm.split("_ssm_conv_f32_forth_neon:", 1)[1]
        before_exp, after_exp = conv.split("bl _exp", 1)
        self.assertIn("str d8, [sp, #-16]!", before_exp)
        # x11 is caller-saved across _exp; it must be reconstructed from the
        # callee-saved history base (x21) and tap count (x27).
        self.assertIn("add x11, x21, x27, lsl #2", after_exp.split("\n", 3)[1])
        self.assertIn("ldr d8, [sp], #16", after_exp)


class Test009HR1Forth(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if GFORTH is None:
            raise unittest.SkipTest("gforth not found")
        if not SMALL.exists():
            raise unittest.SkipTest("0.8B fixture not present")

    def test_01_public_state_transactions(self):
        d = parse_lines(run_forth_text("tests/qwen-remediation-009hr1.fs"))
        self.assertEqual(d["OPEN_OK"], "1")
        self.assertEqual(d["F01_EXC"], "-777")
        self.assertEqual(d["F01_LEN"], "1")
        self.assertEqual(d["F01_PENDING"], "11")
        self.assertEqual(d["F01_VALID"], "0")
        self.assertEqual(nums(d["F01_HIST_AFTER_FAIL"]), [9419])
        self.assertNotEqual(d["F01_DIRECT_RETRY_EXC"], "0")
        self.assertEqual(d["F01_DIRECT_RETRY_LEN"], "1")
        self.assertEqual(d["F01_REBUILD_LEN"], "1")
        self.assertEqual(d["F01_REBUILD_VALID"], "1")
        self.assertEqual(nums(d["F01_RETRY_HIST"]), nums(d["REF_CONT_HIST"]))
        self.assertEqual(d["F01_RETRY_NEXT"], d["REF_CONT_NEXT"])
        self.assertEqual(d["F01_RETRY_LEN"], d["REF_CONT_LEN"])

        self.assertEqual(d["F02_EXC"], "-888")
        self.assertEqual(d["F02_LEN"], "3")
        self.assertEqual(d["F02_VALID"], "0")
        self.assertEqual(nums(d["F02_HIST_AFTER_FAIL"]),
                         nums(d["F02_BEFORE_HIST"]))
        self.assertEqual(d["F02_RETRY_LEN"], "3")
        self.assertEqual(d["F02_RETRY_VALID"], "1")
        self.assertEqual(nums(d["F02_RETRY_HIST"]), nums(d["REF3_REBUILD_HIST"]))
        self.assertEqual(nums(d["F02_CONT_HIST"]), nums(d["REF3_CONT_HIST"]))
        self.assertEqual(d["F02_CONT_NEXT"], d["REF3_CONT_NEXT"])

        self.assertEqual(d["F05_BEFORE_VALID"], "1")
        self.assertEqual(d["F05_AFTER_RRESET_LEN"], "3")
        self.assertEqual(d["F05_RECURRENT_LEN"], "0")
        self.assertEqual(d["F05_AFTER_RRESET_VALID"], "0")
        self.assertNotEqual(d["F05_CONT_REJECTED_EXC"], "0")
        self.assertEqual(d["F05_CONT_LEN"], "3")
        self.assertEqual(d["F05_RESTORED_VALID"], "1")
        self.assertEqual(nums(d["F05_RESTORED_HIST"]), nums(d["F02_BEFORE_HIST"]))

        self.assertEqual(d["F06_READY"], "1")
        self.assertEqual(d["F06_TOK_PRESENT"], "1")
        self.assertEqual(d["F06_NORM_PRESENT"], "1")
        self.assertGreaterEqual(int(d["ACCESSOR_COUNT"]), 1)
        self.assertNotEqual(d["ACCESSOR_OOB_EXC"], "0")
        self.assertNotEqual(d["ACCESSOR_NEG_EXC"], "0")
        self.assertEqual(d["CLOSED"], "1")

    def test_02_exception_identity_and_stack_hygiene(self):
        d = parse_lines(run_forth_text("tests/qwen-exception-009hr1.fs"))
        self.assertEqual(d["RECURRENT_EXC"], "-888")
        self.assertEqual(d["RECURRENT_DEPTH"], "0")
        self.assertEqual(d["RECURRENT_VALID"], "0")
        self.assertEqual(d["RECURRENT_LEN"], "0")
        self.assertEqual(d["ATTENTION_EXC"], "-777")
        self.assertEqual(d["ATTENTION_DEPTH"], "0")
        self.assertEqual(d["ATTENTION_VALID"], "0")
        self.assertEqual(d["ATTENTION_LEN"], "0")

    def test_03_q8_scratch_sizing(self):
        text = run_forth_text("tests/qwen-scratch-009hr1.fs")
        d = parse_lines(text)
        for dim in (1, 2, 31, 32, 33, 1024, 3584, 4096, 5120, 6144,
                    10240, 17408):
            expected = ((dim + 31) // 32) * 34
            self.assertEqual(int(d[f"SCRATCH_{dim}"]), expected, dim)
        invalid_lines = [line for line in text.splitlines()
                         if line.startswith("INVALID_EXC=")]
        self.assertEqual(len(invalid_lines), 2)
        self.assertTrue(all(int(line.split("=", 1)[1]) != 0
                            for line in invalid_lines))

        target = json.loads(TARGET_JSON.read_text())
        meta = target["metadata"]
        dm = int(meta["qwen35.embedding_length"])
        dff = int(meta["qwen35.feed_forward_length"])
        s_k = int(meta["qwen35.ssm.state_size"])
        nk = int(meta["qwen35.ssm.group_count"])
        nv = int(meta["qwen35.ssm.time_step_rank"])
        conv_dim = 2 * s_k * nk + s_k * nv
        value_dim = s_k * nv
        self.assertEqual((dm, dff, conv_dim, value_dim), (5120, 17408, 10240, 6144))
        self.assertGreater(dff, conv_dim)
        required = max(dm, dff, conv_dim, value_dim)
        expected = ((required + 31) // 32) * 34
        self.assertEqual(expected, 18496)
        self.assertEqual(int(d[f"SCRATCH_{required}"]), expected)
        old = (max(dm, conv_dim) // 32) * 34
        self.assertEqual(old, 10880)
        self.assertGreater(expected, old)

        if SMALL.exists():
            info = parse_gguf_independent(SMALL)
            kv = {k: v[1] for k, v in info.kv.items()}
            dm = int(kv["qwen35.embedding_length"])
            dff = int(kv["qwen35.feed_forward_length"])
            s_k = int(kv["qwen35.ssm.state_size"])
            nk = int(kv["qwen35.ssm.group_count"])
            nv = int(kv["qwen35.ssm.time_step_rank"])
            conv_dim = 2 * s_k * nk + s_k * nv
            value_dim = s_k * nv
            required = max(dm, dff, conv_dim, value_dim)
            expected = ((required + 31) // 32) * 34
            self.assertEqual(int(d[f"SCRATCH_{required}"]), expected)
            self.assertGreaterEqual(expected, ((dff + 31) // 32) * 34)

        # conv_dim > d_ff synthetic case.
        synthetic = max(1024, 2048, 4096, 2048)
        self.assertEqual(int(d[f"SCRATCH_{synthetic}"]), 4352)

    def test_04_27b_selection_metadata_only_after_graduation(self):
        """010A graduation: the Qwen3.8-27B is a supported configuration, so
        ordinary arch-select now succeeds; the selection stays metadata-only
        (no model-state allocation happens at selection time)."""
        if not TARGET.exists():
            self.skipTest("27B inspection model not present")
        d = parse_lines(run_forth_text("tests/qwen-guard-009hr1.fs", timeout=300))
        self.assertEqual(d["GUARD_EXC"], "0")
        self.assertEqual(d["SELECTED"], "qwen35-0.8b")
        self.assertEqual(d["MODEL_ALLOC_ABSENT"], "-1")  # Forth true
        self.assertEqual(d["GUARD_DONE"], "1")

    def test_05_tokenizer_extent_helpers(self):
        text = run_forth_text("tests/qwen-tokenizer-extent-009hr1.fs")
        d = parse_lines(text)
        self.assertEqual(d["MAP_VALID"], "1")
        self.assertEqual(d["MAP_BEFORE"], "0")
        self.assertEqual(d["MAP_PAST_END"], "0")
        self.assertEqual(d["MAP_OVERFLOW"], "0")
        id_lines = [line for line in text.splitlines()
                    if line.startswith("ID_EXC=")]
        self.assertEqual(len(id_lines), 3)
        values = [int(line.split("=", 1)[1]) for line in id_lines]
        self.assertEqual(values[0], 0)   # 99 < 100
        self.assertNotEqual(values[1], 0)  # 100 is out of range
        self.assertEqual(values[2], 0)   # -1 means "absent"
        self.assertEqual(d["TOKENIZER_EXTENT_DONE"], "1")

    def test_06_failed_architecture_lookup_preserves_selection(self):
        d = parse_lines(run_forth_text("tests/qwen-arch-select-009hr1.fs"))
        self.assertEqual(d["LOAD_FIXTURE"], "1")
        self.assertEqual(d["BEFORE"], "fixture")
        self.assertEqual(d["LOAD_MISSING"], "0")
        self.assertEqual(d["AFTER"], "fixture")
        self.assertEqual(d["PRESERVED"], "1")
        self.assertEqual(d["ARCH_SELECT_DONE"], "1")


def run_forth_text(rel: str, timeout: int = 900) -> str:
    return run_forth_file(ROOT / rel, timeout=timeout)


if __name__ == "__main__":
    unittest.main()
