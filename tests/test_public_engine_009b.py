"""Experiment 009B — public engine, CLI, and embedding acceptance tests."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
MODEL = BUILD / "models/SmolLM2-135M-Instruct-Q4_0.gguf"
START_COMMIT = "5b654ccd10fc18b429fbd37123c1024794e4c9e1"


def base_env(*, libdir=True, portable=False):
    env = dict(os.environ, XDG_CACHE_HOME=str(BUILD / "gforth-cache-009"),
               OPENBLAS_NUM_THREADS="1")
    env.pop("FORTHBRAIN_UPDATE_ARCHIVES", None)
    if libdir and not portable:
        env["FORTHBRAIN_LIBDIR"] = str(BUILD)
    else:
        env.pop("FORTHBRAIN_LIBDIR", None)
    if portable:
        env["FORTHBRAIN_PORTABLE_CORE"] = "1"
    else:
        env.pop("FORTHBRAIN_PORTABLE_CORE", None)
    return env


def run_fs(script: Path, env=None, cwd=ROOT):
    proc = subprocess.run(
        ["gforth-fast", str(script)], cwd=cwd, env=env or base_env(),
        capture_output=True, text=True, timeout=600,
    )
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        raise AssertionError(f"{script.name} failed rc={proc.returncode}\n{out[-5000:]}")
    return out


def run_cli(input_text: str, env=None):
    proc = subprocess.run(
        ["gforth", "cli.fs"], cwd=ROOT, env=env or base_env(),
        input=input_text, capture_output=True, text=True, timeout=600,
    )
    return proc.returncode, proc.stdout + proc.stderr


class TestPublicEngineCLI009B(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert MODEL.exists(), f"missing model {MODEL}"
        cls.engine_load = run_fs(ROOT / "tests/engine-load-only.fs")
        cls.embed = run_fs(ROOT / "examples/embed-engine.fs")
        cls.conv = run_fs(ROOT / "tests/cli-conversation-009b.fs")
        cls.commands = run_fs(ROOT / "tests/cli-commands-009b.fs")
        cls.chat_format = run_fs(ROOT / "tests/chat-format-009b.fs")

        # Portable engine in an isolated tree without native numerical libraries.
        cls.iso = Path(tempfile.mkdtemp(prefix="fb-009b-engine-portable-"))
        shutil.copytree(ROOT / "src", cls.iso / "src")
        shutil.copytree(ROOT / "architectures", cls.iso / "architectures")
        shutil.copy2(ROOT / "forthbrain.fs", cls.iso / "forthbrain.fs")
        (cls.iso / "tests").mkdir()
        shutil.copy2(ROOT / "tests/engine-portable-009b.fs", cls.iso / "tests")
        (cls.iso / "build/models").mkdir(parents=True)
        os.symlink(MODEL, cls.iso / "build/models" / MODEL.name)
        (cls.iso / "cache").mkdir()
        env = base_env(libdir=False, portable=True)
        env["XDG_CACHE_HOME"] = str(cls.iso / "cache")
        cls.portable = run_fs(cls.iso / "tests/engine-portable-009b.fs", env=env, cwd=cls.iso)
        cls.portable_artifacts = list(cls.iso.rglob("*.dylib")) + list(cls.iso.rglob("libforth*"))

        # Unsupported architecture: patched copy of the reference GGUF.
        cls.badmodel = Path(tempfile.mkdtemp(prefix="fb-009b-badarch-")) / "bad.gguf"
        raw = bytearray(MODEL.read_bytes())
        i = raw.find(b"llama")
        assert i > 0
        raw[i:i + 5] = b"qwen2"
        cls.badmodel.write_bytes(bytes(raw))
        env_bad = base_env()
        env_bad["FB_BAD_MODEL"] = str(cls.badmodel)
        cls.badarch = run_fs(ROOT / "tests/engine-badarch-009b.fs", env=env_bad)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.iso, ignore_errors=True)
        shutil.rmtree(cls.badmodel.parent, ignore_errors=True)

    def test_01_engine_loads_without_cli(self):
        self.assertIn("ENGINE_LOAD_OK", self.engine_load)
        self.assertIn("FB_LOADED=0", self.engine_load)
        self.assertIn("CLI_ABSENT=1", self.engine_load)

    def test_02_noninteractive_embedding_without_cli(self):
        self.assertIn("EMBED_GEN_TOKENS=2", self.embed)
        self.assertIn("CLI_WORD_ABSENT=1", self.embed)
        self.assertIn("EMBED_OK", self.embed)

    def test_03_portable_engine_without_native_libraries(self):
        self.assertEqual(self.portable_artifacts, [], f"native artifacts leaked: {self.portable_artifacts}")
        self.assertIn("ENGINE_PORTABLE_OK", self.portable)
        self.assertIn("q4=gemv-q4-q8-scalar", self.portable)
        self.assertIn("attn=causal-gqa-attn-cached-f32", self.portable)

    def test_04_multi_turn_conversation_and_history(self):
        out = self.conv
        self.assertIn("TURNS=4", out)
        self.assertIn("PREFIX_MATCH=1", out)
        self.assertIn("CONVERSATION_OK", out)
        self.assertRegex(out, r"ASSISTANT1=\[.+\]")
        self.assertRegex(out, r"ASSISTANT2=\[.+\]")

    def test_05_cli_commands_and_lifecycle(self):
        out = self.commands
        self.assertIn("unknown command: /bogus", out)
        self.assertIn("REJECTED=", out)
        self.assertIn("AFTER_LOAD=1", out)
        self.assertIn("TURNS_AFTER_NEW=0", out)
        self.assertIn("AFTER_UNLOAD=0", out)
        self.assertIn("AFTER_RELOAD=1", out)
        self.assertIn("CLI_COMMANDS_OK", out)

    def test_06_cli_startup_without_brain_and_eof(self):
        rc, out = run_cli("/help\n/quit\n")
        self.assertEqual(rc, 0, out[-3000:])
        self.assertIn("FORTHBrain", out)
        self.assertIn("No Brain loaded", out)
        self.assertIn("/load [NAME|PATH]", out)
        self.assertIn("Sampling", out)
        self.assertIn("Session", out)
        self.assertIn("unloaded", out)
        rc, out = run_cli("")
        self.assertEqual(rc, 0, out[-3000:])

    def test_07_live_forth_repl_and_return(self):
        rc, out = run_cli("/load\n/forth\n\n1 2 + .\nchat-resume\n/quit\n")
        self.assertEqual(rc, 0, out[-4000:])
        self.assertIn("Forth REPL", out)
        self.assertIn(" 3 ", out)
        self.assertIn("returned to chat", out)

    def test_08_unsupported_architecture_rejected(self):
        self.assertIn("BADARCH_REJECTED=", self.badarch)
        self.assertIn("LOADED_AFTER_BAD=0", self.badarch)

    def test_09_previous_archives_unchanged(self):
        files = subprocess.check_output(
            ["git", "ls-tree", "-r", "--name-only", START_COMMIT, "--", "experiments"],
            cwd=ROOT, text=True,
        ).splitlines()
        self.assertGreater(len(files), 0)
        for rel in files:
            self.assertTrue((ROOT / rel).exists(), f"missing archive {rel}")

    def test_10_cli_auto_detects_native_libraries(self):
        rc, out = run_cli("/load\n/quit\n", env=base_env(libdir=False))
        self.assertEqual(rc, 0, out[-3000:])
        self.assertIn("q4=gemv-q4-q8-forth-fused4", out)
        self.assertNotIn("q4=gemv-q4-q8-scalar", out)

    def test_11_cli_reports_slow_portable_fallback(self):
        rc, out = run_cli("/load\n/quit\n", env=base_env(libdir=False, portable=True))
        self.assertEqual(rc, 0, out[-3000:])
        self.assertIn("q4=gemv-q4-q8-scalar", out)
        self.assertIn("portable execution is active", out)

    def test_12_cli_chat_template_matches_verified_formatter(self):
        self.assertIn("MATCH=1", self.chat_format)
        self.assertIn("CHAT_FORMAT_DONE", self.chat_format)

    def test_13_chat_response_starts_on_new_line(self):
        rc, out = run_cli("/load\n/max-tokens 2\nHello\n/quit\n")
        self.assertEqual(rc, 0, out[-3000:])
        self.assertRegex(out, r"fb> Hello\s*\n")

    def test_14_sampling_settings_are_readable_from_cli_and_forth(self):
        rc, out = run_cli("/max-tokens\n/forth\nsampling\nmax-tokens .\nchat-resume\n/quit\n")
        self.assertEqual(rc, 0, out[-3000:])
        self.assertIn("max_tokens=512", out)
        self.assertIn(" 512  ok", out)

    def test_15_forth_sampling_setters_update_cli_settings(self):
        rc, out = run_cli(
            "/forth\n64 max-tokens!\nmax-tokens .\n"
            "0.2e sampling-temperature!\nsampling-temperature f.\n"
            "8 sampling-top-k!\nsampling-top-k .\n"
            "0.9e sampling-top-p!\nsampling-top-p f.\n"
            "77 sampling-seed!\nsampling-seed .\n"
            "0.3e temperature!\ntemperature f.\nsampling-settings\n"
            "chat-resume\n/quit\n"
        )
        self.assertEqual(rc, 0, out[-3000:])
        self.assertIn(" 64  ok", out)
        self.assertIn("0.2  ok", out)
        self.assertIn(" 8  ok", out)
        self.assertIn("0.9  ok", out)
        self.assertIn(" 77  ok", out)
        self.assertIn("max_tokens=64", out)
        self.assertIn("temperature=0.3", out)
        self.assertIn("top-k=8", out)
        self.assertIn("top-p=0.9", out)
        self.assertIn("seed=77", out)

    def test_16_quit_and_bye_exit_cleanly(self):
        for command in ("/quit\n", "/bye\n", "/forth\nbye\n"):
            rc, out = run_cli(command)
            self.assertEqual(rc, 0, out[-2000:])


if __name__ == "__main__":
    unittest.main()
