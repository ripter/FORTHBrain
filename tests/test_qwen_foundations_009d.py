"""Experiment 009D — BF16 and Qwen35 text-processing foundations."""
from __future__ import annotations

import os
from pathlib import Path
import sys as _fb_sys
if str(Path(__file__).resolve().parents[1]) not in _fb_sys.path:
    _fb_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import fb_config

import re
import struct
import subprocess
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
QWEN = fb_config.qwen27b_model()
SMOL = BUILD / "models/SmolLM2-135M-Instruct-Q4_0.gguf"
REF_TOK = BUILD / "llama-capture-tok-gen"
TEMPLATE = ROOT / "experiments/009d-qwen-foundations/qwen-chat-template.txt"
START = "dbb038e685ea2874fb07b92c0bd0a19eed705984"


def env(**kw):
    e = dict(os.environ, XDG_CACHE_HOME=str(BUILD / "gforth-cache-009"),
             OPENBLAS_NUM_THREADS="1")
    e.pop("FORTHBRAIN_PORTABLE_CORE", None)
    e.pop("FORTHBRAIN_LIBDIR", None)
    for k, v in kw.items():
        if v is None:
            e.pop(k, None)
        else:
            e[k] = str(v)
    return e


def run(cmd, e=None, timeout=900, **kw):
    p = subprocess.run(cmd, cwd=ROOT, env=e or env(), capture_output=True,
                       text=True, timeout=timeout, **kw)
    return p.returncode, p.stdout + p.stderr


def run_forth(script, e=None):
    rc, out = run(["gforth-fast", str(ROOT / script)], e or env())
    if rc != 0:
        raise AssertionError(f"{script} failed rc={rc}\n{out[-5000:]}")
    return out


class TestQwenFoundations009D(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not SMOL.exists():
            raise unittest.SkipTest(f"SmolLM2 reference model missing: {SMOL}")
        if not QWEN.exists():
            raise unittest.SkipTest(f"Qwen reference model missing: {QWEN}")
        if not REF_TOK.exists():
            raise unittest.SkipTest(f"pinned tokenizer reference tool missing: {REF_TOK}")

        # Build the independent pinned-GGML BF16 helper if needed.
        cls.bf16_ref = BUILD / "bf16-check"
        libdir = BUILD / "pinned-llama-build/bin"
        inc = BUILD / "pinned-ggml-source/ggml/include"
        if not cls.bf16_ref.exists():
            p = subprocess.run(
                ["clang", "-O2", f"-I{inc}", str(ROOT / "reference/bf16-check.c"),
                 f"-L{libdir}", "-lggml-base", f"-Wl,-rpath,{libdir}",
                 "-o", str(cls.bf16_ref)], cwd=ROOT, capture_output=True, text=True,
            )
            if p.returncode != 0:
                raise unittest.SkipTest(f"cannot build BF16 reference helper: {p.stderr[-2000:]}")

        cls.tmp = Path(tempfile.mkdtemp(prefix="fb-009d-"))
        cls.bfout = cls.tmp / "bf16"
        cls.bfout.mkdir()
        rc, out = run(["gforth-fast", str(ROOT / "tests/bf16-qwen-009d.fs")],
                      env(FB_OUT=cls.bfout))
        if rc != 0:
            raise AssertionError(f"BF16 fixture failed rc={rc}\n{out[-5000:]}")
        cls.bf16_out = out

        cls.tok_sel_qwen = run_forth("tests/tokenizer-selection-009d.fs",
                                     env(FB_MODEL=QWEN))
        cls.tok_sel_smol = run_forth("tests/tokenizer-selection-009d.fs",
                                     env(FB_MODEL=SMOL))
        cls.chat = run_forth("tests/qwen-chat-009d.fs")

    @classmethod
    def tearDownClass(cls):
        import shutil
        shutil.rmtree(cls.tmp, ignore_errors=True)

    # ---- BF16 ---------------------------------------------------------
    def test_01_bf16_pinned_conversion_and_rounding(self):
        o = self.bfout
        conv_in = o / "conv-u16.bin"
        conv_in.write_bytes(np.array(
            [0x0000, 0x8000, 0x3f80, 0xbf80, 0x0001, 0x007f, 0x0080,
             0x7f80, 0xff80, 0x7fc0], dtype="<u2").tobytes())
        rc, out = run([str(self.bf16_ref), "decode", str(conv_in), str(o / "pinned-conv.bin")])
        self.assertEqual(rc, 0, out)
        forth_bits = np.fromfile(o / "bf16-conv.bin", dtype="<u4")
        pinned_bits = np.fromfile(o / "pinned-conv.bin", dtype="<u4")
        self.assertTrue(np.array_equal(forth_bits, pinned_bits),
                        f"BF16 decode mismatch: {forth_bits} != {pinned_bits}")

        vals = np.array([1.0, -0.0, 1.0, 1e-40, 1e-38,
                         3.38953139e38, 3.38953140e38, -1.0,
                        np.inf, -np.inf, np.nan], dtype="<f4")
        (o / "round-in.f32").write_bytes(vals.tobytes())
        rc, out = run([str(self.bf16_ref), "round", str(o / "round-in.f32"), str(o / "pinned-round.bin")])
        self.assertEqual(rc, 0, out)
        self.assertTrue(np.array_equal(np.fromfile(o / "bf16-round.bin", dtype="<u2"),
                                       np.fromfile(o / "pinned-round.bin", dtype="<u2")))

    def test_02_bf16_real_tensor_row_dot_and_gemv(self):
        from tests.gguf_ref import parse_gguf_independent
        info = parse_gguf_independent(QWEN)
        t = next(t for t in info.tensors if t.name == "output.weight")
        with QWEN.open("rb") as f:
            f.seek(t.file_offset)
            raw = f.read(8 * 5120 * 2)
        self.assertEqual(len(raw), 8 * 5120 * 2)
        (self.bfout / "weight8.bf16").write_bytes(raw)
        x = ((np.arange(5120) % 17) - 8) * 0.125
        (self.bfout / "x.f32").write_bytes(x.astype("<f4").tobytes())

        bf = np.frombuffer(raw, dtype="<u2").reshape(8, 5120)
        W = ((bf.astype(np.uint32) << 16).view(np.float32)).astype(np.float64)
        row = ((bf[0].astype(np.uint32) << 16).view(np.float32))
        got_row = np.fromfile(self.bfout / "bf16-row.bin", dtype="<f4")
        self.assertTrue(np.array_equal(got_row, row))
        got_dot = float(np.fromfile(self.bfout / "bf16-dot.bin", dtype="<f4")[0])
        self.assertAlmostEqual(got_dot, float(W[0] @ x), delta=1e-6)
        got_y = np.fromfile(self.bfout / "bf16-gemv.bin", dtype="<f4")
        self.assertLessEqual(float(np.max(np.abs(got_y - (W @ x)))), 5e-7)

        rc, out = run([str(self.bf16_ref), "dot", str(self.bfout / "weight8.bf16"),
                       str(self.bfout / "x.f32"), "5120"])
        self.assertEqual(rc, 0, out)
        pinned_dot = float(out.strip().splitlines()[-1])
        self.assertAlmostEqual(got_dot, pinned_dot, delta=1e-6)
        rc, out = run([str(self.bf16_ref), "gemv", str(self.bfout / "weight8.bf16"),
                       str(self.bfout / "x.f32"), "8", "5120",
                       str(self.bfout / "pinned-gemv.bin")])
        self.assertEqual(rc, 0, out)
        pinned_y = np.fromfile(self.bfout / "pinned-gemv.bin", dtype="<f4")
        self.assertLessEqual(float(np.max(np.abs(got_y - pinned_y))), 0.0)

    # ---- tokenizer selection -----------------------------------------
    def test_03_tokenizer_selection_is_metadata_driven(self):
        self.assertIn("QWEN_MARKER_BEFORE=0", self.tok_sel_qwen)
        self.assertIn("QWEN_MARKER_AFTER=1", self.tok_sel_qwen)
        self.assertIn("PRE_MODE=1", self.tok_sel_qwen)
        self.assertIn("EOS=248046", self.tok_sel_qwen)
        self.assertIn("QWEN_MARKER_BEFORE=0", self.tok_sel_smol)
        self.assertIn("QWEN_MARKER_AFTER=0", self.tok_sel_smol)
        self.assertIn("PRE_MODE=0", self.tok_sel_smol)

    # ---- tokenizer exactness -----------------------------------------
    def test_04_qwen35_token_ids_and_decoded_bytes(self):
        cases = [
            "Hello, world!",
            "  leading\tand\nnewlines  ",
            "don't can't I'll we've he'd",
            "你好，世界！",
            "こんにちは、世界。",
            "e\u0301 and e\u0301\u0323",
            "👋🏽 👨‍👩‍👧‍👦 🇺🇳",
            "int main() { return 0; }",
            '{"a":1,"b":[true,null]}',
            "\n\n\r\n",
            "a" * 1000,
            " <|<|im_start|>user\nHi<|<|im_end|>\n",
        ]
        with tempfile.TemporaryDirectory(dir=self.tmp) as td:
            for idx, text in enumerate(cases):
                inp = Path(td) / f"in{idx}.txt"
                inp.write_text(text)
                rc, ref = run([str(REF_TOK), "--encode", str(QWEN), "0", "1", str(inp)])
                self.assertEqual(rc, 0, ref)
                ref_ids = [int(x) for ln in ref.splitlines()
                           if ln.startswith("IDS=") for x in ln[4:].split(",") if x]
                ref_hex = next(ln[10:] for ln in ref.splitlines()
                               if ln.startswith("DEC_HEX_0="))
                dec = Path(td) / f"dec{idx}.bin"
                fout = run_forth("tests/qwen-tokenize-009d.fs",
                                 env(FB_QWEN_MODEL=QWEN, FB_INPUT=inp, FB_DEC=dec))
                got_ids = [int(x) for ln in fout.splitlines()
                           if ln.startswith("TOK_IDS=") for x in ln[8:].split(",") if x]
                self.assertEqual(got_ids, ref_ids, f"case {idx}: {text!r}")
                self.assertEqual(dec.read_bytes().hex(), ref_hex, f"decode case {idx}: {text!r}")

    def test_05_qwen_eog_configuration(self):
        eog_input = self.tmp / "eog.txt"
        eog_input.write_text("Hello")
        fout = run_forth("tests/qwen-tokenize-009d.fs",
                         env(FB_QWEN_MODEL=QWEN, FB_INPUT=eog_input,
                             FB_DEC=self.tmp / "eog.bin"))
        self.assertIn("EOS=248046", fout)
        self.assertIn("EOG_EOS=1", fout)

    # ---- chat serialization ------------------------------------------
    def test_06_qwen_text_chat_matches_gguf_template(self):
        from jinja2 import Environment, StrictUndefined
        if not TEMPLATE.exists():
            self.skipTest("Qwen template reference archive missing")
        def rx(msg): raise RuntimeError(msg)
        env_j = Environment(undefined=StrictUndefined)
        env_j.globals["raise_exception"] = rx
        tmpl = env_j.from_string(TEMPLATE.read_text())

        def render(msgs, think, effort="xhigh", preserve=True):
            for m in msgs:
                m.setdefault("tool_calls", [])
                m.setdefault("reasoning_content", "")
            return tmpl.render(messages=msgs, add_generation_prompt=True,
                               enable_thinking=think, reasoning_effort=effort,
                               tools=None, preserve_thinking=preserve).encode().hex()

        expected = {
            "sys2-nothink": render([
                {"role": "system", "content": "You are helpful."},
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Hello, 世界!"}], False),
            "user-nothink": render([{"role": "user", "content": "Hello, 世界!"}], False),
            "think-xhigh": render([{"role": "user", "content": "Hello"}], True, "xhigh"),
            "think-medium": render([{"role": "user", "content": "Hello"}], True, "medium"),
            "think-low": render([{"role": "user", "content": "Hello"}], True, "low"),
            "multi": render([
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "u1"},
                {"role": "assistant", "content": "a1"},
                {"role": "user", "content": "u2"}], False),
            "multi-nopreserve": render([
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "u1"},
                {"role": "assistant", "content": "a1"},
                {"role": "user", "content": "u2"}], False, preserve=False),
            "trim": render([
                {"role": "system", "content": "  leading and trailing  "},
                {"role": "user", "content": "   hello   "}], False),
        }
        got = {}
        for line in self.chat.splitlines():
            m = re.match(r"CASE=(\S+?)LEN=(\d+) HEX=([0-9a-fA-F]+)", line)
            if m:
                got[m.group(1)] = m.group(3).lower()
        for key, want in expected.items():
            self.assertIn(key, got)
            self.assertEqual(got[key], want, f"chat case {key} differs from GGUF template")

    def test_07_previous_archives_present(self):
        files = subprocess.check_output(
            ["git", "ls-tree", "-r", "--name-only", START, "--", "experiments"],
            cwd=ROOT, text=True).splitlines()
        self.assertGreater(len(files), 0)
        for rel in files:
            self.assertTrue((ROOT / rel).exists(), f"missing archive {rel}")


if __name__ == "__main__":
    unittest.main()
