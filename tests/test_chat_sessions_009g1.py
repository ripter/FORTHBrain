"""Experiment 009G.1 — reusable chat sessions and selective serializers.

Independently verifies:
  1. Exact `tokenizer.chat_template` identity for SmolLM2, Qwen3.5-0.8B, and
     Qwen3.8-27B against the actual GGUF files (bytes, length, FNV-1a 32,
     SHA-256), and that chat/templates/*.txt are exact copies.
  2. Supported serialization cases match Jinja2 rendering of each exact GGUF
     template byte-for-byte.
  3. Capability queries and explicit rejection of unsupported settings.
  4. Serializer sources are loaded only when selected, and the session works
     without CLI or neural-engine code.
  5. Exact-byte template selection rejects a one-byte corruption and a
     one-byte truncation even when length/fingerprint would otherwise pass.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import sys as _fb_sys
if str(Path(__file__).resolve().parents[1]) not in _fb_sys.path:
    _fb_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import fb_config

import re
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.gguf_ref import parse_gguf_independent  # noqa: E402

SMOL = ROOT / "build/models/SmolLM2-135M-Instruct-Q4_0.gguf"
Q08 = fb_config.qwen08b_model()
Q27 = fb_config.qwen27b_model()
START = "507e7621ae1e72d2df4fa93232b41a436878f7f6"

EXPECTED = {
    "smollm2": {
        "path": SMOL,
        "bytes": 368,
        "fnv1a32": 0x09739D7A,
        "sha256": "872be49dbb638044ad01b60388f48d469ff2980e5f0dccdc22ec907db54d0788",
        "template_file": ROOT / "chat/templates/smollm2.txt",
    },
    "qwen35-0.8b": {
        "path": Q08,
        "bytes": 7816,
        "fnv1a32": 0x84B954B8,
        "sha256": "7f0e529032c25183bcd66c7f238da2d377f43be754a94e2725a58c4e16d2ed67",
        "template_file": ROOT / "chat/templates/qwen35-0.8b.txt",
    },
    "qwen38-27b": {
        "path": Q27,
        "bytes": 9993,
        "fnv1a32": 0x41E4534D,
        "sha256": "12827f24b742ea4e80cdc12dbcf9622227056b9f797252a3149263d4f9aaadce",
        "template_file": ROOT / "chat/templates/qwen38-27b.txt",
    },
}


def fnv1a32(data: bytes) -> int:
    h = 0x811C9DC5
    for byte in data:
        h ^= byte
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def env():
    e = dict(os.environ, XDG_CACHE_HOME=str(ROOT / "build/gforth-cache-009"),
             OPENBLAS_NUM_THREADS="1")
    e.pop("FORTHBRAIN_PORTABLE_CORE", None)
    e.pop("FORTHBRAIN_LIBDIR", None)
    return e


def run_forth(script: str, timeout: int = 300):
    proc = subprocess.run(["gforth-fast", str(ROOT / script)], cwd=ROOT, env=env(),
                          capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise AssertionError(f"{script} failed rc={proc.returncode}\n{proc.stdout + proc.stderr}")
    return proc.stdout + proc.stderr


def jinja_env():
    from jinja2 import Environment, StrictUndefined

    def raise_exception(msg):
        raise RuntimeError(msg)

    e = Environment(undefined=StrictUndefined)
    e.globals["raise_exception"] = raise_exception
    return e


def norm_messages(msgs):
    out = []
    for m in msgs:
        m = dict(m)
        m.setdefault("tool_calls", [])
        m.setdefault("reasoning_content", "")
        out.append(m)
    return out


def smollm2_expected():
    tmpl = jinja_env().from_string(EXPECTED["smollm2"]["template_file"].read_text())

    def render(msgs):
        return tmpl.render(messages=norm_messages(msgs),
                           add_generation_prompt=True).encode().hex()

    return {
        "smol-user": render([{"role": "user", "content": "Hello"}]),
        "smol-multi": render([
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u2"},
        ]),
        "smol-space": render([{"role": "user", "content": "   spaced  "}]),
        "smol-sys2-space": render([
            {"role": "system",
             "content": "You are a helpful AI assistant named SmolLM, trained by Hugging Face"},
            {"role": "system", "content": "   A  "},
            {"role": "system", "content": "  B "},
            {"role": "user", "content": "u"},
        ]),
    }


def qwen08_expected():
    tmpl = jinja_env().from_string(EXPECTED["qwen35-0.8b"]["template_file"].read_text())

    def render(msgs, think):
        return tmpl.render(messages=norm_messages(msgs), add_generation_prompt=True,
                           enable_thinking=think, tools=None).encode().hex()

    return {
        "q08-user-nothink": render(
            [{"role": "user", "content": "Hello, 世界!"}], False),
        "q08-user-think": render([{"role": "user", "content": "Hello"}], True),
        "q08-system": render([
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
        ], False),
        "q08-multi-historical": render([
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u2"},
        ], False),
        "q08-trailing-assistant": render([
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
        ], False),
        "q08-trim": render([
            {"role": "system", "content": "  leading and trailing  "},
            {"role": "user", "content": "   hello   "},
        ], False),
    }


def qwen27_expected():
    tmpl = jinja_env().from_string(EXPECTED["qwen38-27b"]["template_file"].read_text())

    def render(msgs, think=False, effort="xhigh", preserve=True):
        return tmpl.render(messages=norm_messages(msgs), add_generation_prompt=True,
                           enable_thinking=think, reasoning_effort=effort,
                           tools=None, preserve_thinking=preserve).encode().hex()

    return {
        "q27-sys2-nothink": render([
            {"role": "system", "content": "You are helpful."},
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Hello, 世界!"},
        ], False),
        "q27-user-nothink": render(
            [{"role": "user", "content": "Hello, 世界!"}], False),
        "q27-think-xhigh": render([{"role": "user", "content": "Hello"}], True, "xhigh"),
        "q27-think-medium": render([{"role": "user", "content": "Hello"}], True, "medium"),
        "q27-think-low": render([{"role": "user", "content": "Hello"}], True, "low"),
        "q27-sys2-space": render([
            {"role": "system", "content": "   A  "},
            {"role": "system", "content": "  B "},
            {"role": "user", "content": "u"},
        ], False),
        "q27-multi": render([
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u2"},
        ], False, preserve=True),
        "q27-multi-nopreserve": render([
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u2"},
        ], False, preserve=False),
        "q27-trim": render([
            {"role": "system", "content": "  leading and trailing  "},
            {"role": "user", "content": "   hello   "},
        ], False),
    }


EXPECTED_BY_MODEL = {
    "smollm2": smollm2_expected,
    "qwen35-0.8b": qwen08_expected,
    "qwen38-27b": qwen27_expected,
}


class TestChatSessions009G1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for spec in EXPECTED.values():
            if not spec["path"].exists():
                raise unittest.SkipTest(f"missing GGUF {spec['path']}")
        cls.out = run_forth("tests/chat-session-009g1.fs")
        cls.flags = {}
        cls.cases = {}
        for line in cls.out.splitlines():
            m = re.match(r"CASE=(\S+?)LEN=(\d+) HEX=([0-9a-fA-F]+)", line)
            if m:
                cls.cases[m.group(1)] = (int(m.group(2)), m.group(3).lower())
                continue
            m = re.match(r"([A-Z0-9_]+)=(-?\d+)", line)
            if m:
                cls.flags[m.group(1)] = int(m.group(2))
            m = re.match(r"(ACTIVE_[A-Z0-9_]+)=(\S+)", line)
            if m:
                cls.flags[m.group(1)] = m.group(2)
            m = re.match(r"SEL_BY_TEMPLATE_(\S+?)=(\d+) ACTIVE=(\S+)", line)
            if m:
                cls.flags[f"SEL_{m.group(1)}"] = int(m.group(2))
                cls.flags[f"ACTIVE_BY_TEMPLATE_{m.group(1)}"] = m.group(3)

    # ---- identities ------------------------------------------------------
    def test_01_template_identities_match_actual_gguf(self):
        for name, spec in EXPECTED.items():
            with self.subTest(model=name):
                info = parse_gguf_independent(spec["path"])
                self.assertIn("tokenizer.chat_template", info.kv)
                data = info.kv["tokenizer.chat_template"][1].encode("utf-8")
                self.assertEqual(len(data), spec["bytes"])
                self.assertEqual(fnv1a32(data), spec["fnv1a32"])
                self.assertEqual(hashlib.sha256(data).hexdigest(), spec["sha256"])
                self.assertEqual(spec["template_file"].read_bytes(), data,
                                 f"{spec['template_file']} is not exact GGUF bytes")

    # ---- serialization vs Jinja2 ----------------------------------------
    def assert_case(self, key, expected_hex):
        self.assertIn(key, self.cases)
        got_len, got_hex = self.cases[key]
        self.assertEqual(got_len * 2, len(got_hex), key)
        self.assertEqual(got_hex, expected_hex, key)

    def _check_model(self, name):
        expected = EXPECTED_BY_MODEL[name]()
        for key, want in expected.items():
            self.assert_case(key, want)

    def test_02_smollm2_matches_gguf_template(self):
        self._check_model("smollm2")

    def test_03_qwen35_08b_matches_gguf_template(self):
        self._check_model("qwen35-0.8b")

    def test_04_qwen38_27b_matches_gguf_template(self):
        self._check_model("qwen38-27b")

    # ---- capabilities and rejection -------------------------------------
    def test_05_capabilities_and_unsupported_settings(self):
        f = self.flags
        self.assertEqual(f["CLI_ABSENT"], 1)
        self.assertEqual(f["ENGINE_ABSENT"], 1)
        self.assertEqual(f["NO_SELECT_BUILD_REJECT"], 1)
        self.assertEqual(f["UNKNOWN_ID_REJECT"], 1)
        self.assertEqual(f["ACTIVE_SMOLLM2"], "smollm2")
        self.assertEqual(f["SMOLLM2_DEFAULT_CAP"], 1)
        self.assertEqual(f["SMOLLM2_THINKING_CAP"], 0)
        self.assertEqual(f["SMOLLM2_THINKING_REJECT"], 1)
        self.assertEqual(f["ACTIVE_Q08"], "qwen35-0.8b")
        self.assertEqual(f["Q08_THINKING_CAP"], 1)
        self.assertEqual(f["Q08_EFFORT_CAP"], 0)
        self.assertEqual(f["Q08_PRESERVE_CAP"], 0)
        self.assertEqual(f["Q08_EFFORT_REJECT"], 1)
        self.assertEqual(f["Q08_PRESERVE_REJECT"], 1)
        self.assertEqual(f["Q08_MULTISYS_REJECT"], 1)
        self.assertEqual(f["ACTIVE_Q27"], "qwen38-27b")
        self.assertEqual(f["Q27_THINKING_CAP"], 1)
        self.assertEqual(f["Q27_EFFORT_CAP"], 1)
        self.assertEqual(f["Q27_PRESERVE_CAP"], 1)
        self.assertEqual(f["Q27_EFFORT_INVALID_REJECT"], 1)
        self.assertEqual(f["Q27_THINKING_INVALID_REJECT"], 1)
        self.assertEqual(f["Q08_NO_USER_REJECT"], 1)
        self.assertEqual(f["Q08_REASONING_REJECT"], 1)

    def test_06_selective_loading(self):
        self.assertEqual(self.flags["QWEN27_WORD_BEFORE_SELECT"], 0,
                         "qwen27 serializer initialized before selection")

    def test_07_exact_identity_selection_and_corruption(self):
        self.assertEqual(self.flags["SEL_SMOLLM2"], 1)
        self.assertEqual(self.flags["ACTIVE_BY_TEMPLATE_SMOLLM2"], "smollm2")
        self.assertEqual(self.flags["SEL_Q08"], 1)
        self.assertEqual(self.flags["ACTIVE_BY_TEMPLATE_Q08"], "qwen35-0.8b")
        self.assertEqual(self.flags["SEL_Q27"], 1)
        self.assertEqual(self.flags["ACTIVE_BY_TEMPLATE_Q27"], "qwen38-27b")
        self.assertEqual(self.flags["CORRUPT_REJECT"], 1)
        self.assertEqual(self.flags["SHORT_REJECT"], 1)

    def test_08_previous_archives_present(self):
        files = subprocess.check_output(
            ["git", "ls-tree", "-r", "--name-only", START, "--", "experiments"],
            cwd=ROOT, text=True).splitlines()
        self.assertGreater(len(files), 0)
        for rel in files:
            self.assertTrue((ROOT / rel).exists(), f"missing archive {rel}")


if __name__ == "__main__":
    unittest.main()
