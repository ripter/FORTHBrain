"""Experiment 009G.3 — Qwen3.5-0.8B generation through the public engine.

The focused test runs the actual public-engine generation contract script
(tests/qwen-generation-009g3.fs), compares a bounded greedy sequence and a
teacher-forced logits vector with the pinned llama.cpp reference, checks
architecture/tokenizer selective loading, and exercises the CLI without a full
slow response.

Acceptance criteria are fixed before the run and reuse the 009G.2 complete-model
logit bounds unchanged:

  logits : max abs <= 0.5, max rel <= 3e-2, cosine >= 0.9995,
           top-1 exact, top-5 set exact
  greedy : complete-sequence agreement with pinned llama.cpp for the bounded run
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.qwen35_generation_ref import (  # noqa: E402
    BUILD, COS_TOL, LOGIT_ABS_TOL, LOGIT_REL_TOL, PINNED, REFGEN, ROOT as R,
    SMALL, SMALL_SHA, START, TARGET, env, forth_logits_script, llama_forced,
    llama_greedy, llama_tokenize, metrics, parse_flags, run_cli, run_fs_file,
    run_gforth, topk,
)
from tests.test_chat_sessions_009g1 import jinja_env, norm_messages  # noqa: E402

OUT_DIR = ((ROOT / "experiments/009g3-qwen-generation-cli")
           if os.environ.get("FORTHBRAIN_UPDATE_ARCHIVES") == "1"
           else (BUILD / "test-reports/009g3-qwen-generation-cli"))


def ids_after(text: str, key: str) -> list[int]:
    for line in text.splitlines():
        if key in line:
            rest = line.split(key, 1)[1]
            return [int(x) for x in rest.split() if x.lstrip("-").isdigit()]
    raise AssertionError(f"missing {key} in output")


@unittest.skipUnless(SMALL.exists() and (ROOT / "tests/qwen-generation-009g3.fs").exists(),
                     "reference Brain missing")
class TestQwenGeneration009G3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        cls.tmp = Path(tempfile.mkdtemp(prefix="qwen35-009g3-"))
        cls.metrics = {}
        digest = hashlib.sha256()
        with open(SMALL, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
        cls.sha = digest.hexdigest()

        cls.prompt_txt = cls.tmp / "chat-prompt.txt"
        cls.gen_out = run_fs_file(
            ROOT / "tests/qwen-generation-009g3.fs", timeout=900,
            extra_env={"FB_PROMPT_OUT": str(cls.prompt_txt)})
        cls.gen = parse_flags(cls.gen_out)
        cls.hybrid_out = run_fs_file(
            ROOT / "tests/qwen-hybrid-009g3.fs", timeout=900)
        cls.hybrid = parse_flags(cls.hybrid_out)

        cls.llama_greedy2 = llama_greedy(2, [9419])
        cls.forth_greedy = ids_after(cls.gen_out, "GREEDY_IDS=")
        cls.llama_hello_tok = llama_tokenize("Hello")
        cls.chat_text = cls.prompt_txt.read_text()
        cls.llama_chat_ids = llama_tokenize(cls.chat_text)
        cls.forth_chat_ids = ids_after(cls.gen_out, "CHAT_IDS=")

        cls.tf_forth_path = cls.tmp / "forth_tf.bin"
        cls.tf_out = run_gforth(forth_logits_script([9419], cls.tf_forth_path, 8), timeout=600)
        cls.tf_flags = parse_flags(cls.tf_out)
        cls.tf_llama_path = cls.tmp / "llama_tf.bin"
        cls.tf_llama = llama_forced([9419], cls.tf_llama_path)
        cls.tf_forth = np.fromfile(cls.tf_forth_path, dtype="<f4").reshape(1, -1).astype(np.float64)

        cls.sel_smol = run_fs_file(ROOT / "tests/selective-load-009g3.fs", timeout=300,
                                   extra_env={"FB_SELECT_MODEL": str(
                                       ROOT / "build/models/SmolLM2-135M-Instruct-Q4_0.gguf")})
        cls.sel_qwen = run_fs_file(ROOT / "tests/selective-load-009g3.fs", timeout=300,
                                   extra_env={"FB_SELECT_MODEL": str(SMALL)})

        cls.cli_basic = run_cli(
            "/brains\n/load qwen35-0.8b\n/info\n/thinking\n/context\n/unload\n/quit\n",
            extra_env={"FORTHBRAIN_QWEN35_08B": str(SMALL)}, timeout=300)[1]
        cls.cli_switch = run_cli(
            "/load smollm2\n/load qwen35-0.8b\n/load smollm2\n/quit\n",
            extra_env={"FORTHBRAIN_LIBDIR": str(BUILD)}, timeout=300)[1]
        if TARGET.exists():
            cls.cli_27b = run_cli(f"/load {TARGET}\n/quit\n", timeout=300)[1]
        else:
            cls.cli_27b = None

    @classmethod
    def tearDownClass(cls):
        (OUT_DIR / "metrics.json").write_text(json.dumps(cls.metrics, indent=2) + "\n")
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_01_identity_and_registration(self):
        self.assertEqual(self.sha, SMALL_SHA)
        flags = self.gen
        self.assertEqual(flags.get("OPEN_OK"), 1)
        self.assertEqual(flags.get("ARCH"), "qwen35-0.8b")
        self.assertEqual(flags.get("LAYERS"), 24)
        self.assertEqual(flags.get("WIDTH"), 1024)
        self.assertEqual(flags.get("VOCAB"), 248320)
        catalog = (ROOT / "architectures/catalog.txt").read_text()
        self.assertIn("qwen35-0.8b|qwen35|architectures/qwen35/arch.fs", catalog)
        self.metrics["identity"] = {
            "model": str(SMALL), "sha256": self.sha, "bytes": SMALL.stat().st_size,
            "pinned_llama": PINNED, "architecture": "qwen35-0.8b",
            "layers": 24, "width": 1024, "vocab": 248320,
        }

    def test_02_tokenization_eog_chat(self):
        f = self.gen
        self.assertEqual(f.get("TOK_NP"), 1)
        self.assertEqual(f.get("TOK0"), 9419)
        self.assertEqual(self.llama_hello_tok, [9419])
        self.assertEqual(f.get("EOG_EOS"), 1)
        self.assertEqual(f.get("EOG_ENDOFTEXT"), 1)
        self.assertEqual(f.get("EOG_IMSTART"), 0)
        self.assertEqual(f.get("EOG_THINK"), 0)
        self.assertEqual(f.get("CHAT_ID"), "qwen35-0.8b")
        self.assertEqual(f.get("THINKING_DEFAULT"), 0)
        self.assertEqual(f.get("CHAT_NP"), 13)
        self.assertEqual(self.forth_chat_ids, self.llama_chat_ids)

        tmpl = jinja_env().from_string(
            (ROOT / "chat/templates/qwen35-0.8b.txt").read_text())
        expected = tmpl.render(
            messages=norm_messages([{"role": "user", "content": "Hi"}]),
            add_generation_prompt=True, enable_thinking=False, tools=None).encode()
        self.assertEqual(self.chat_text.encode(), expected)
        self.metrics["tokenization"] = {
            "raw_hello_ids": [9419], "chat_bytes": len(expected),
            "chat_ids": self.forth_chat_ids,
            "eog": {"eos": 248046, "endoftext": 248044,
                    "im_start_not_eog": 248045},
            "template_identity_match": True,
        }

    def test_03_greedy_generation_and_stream(self):
        self.assertEqual(self.gen.get("GREEDY_N"), 2)
        self.assertEqual(self.forth_greedy, self.llama_greedy2["tokens"])
        self.assertEqual(self.forth_greedy, [11, 271])
        self.assertEqual(self.gen.get("GREEDY_STOP"), 0)
        self.assertEqual(self.gen.get("GREEDY_USED"), 2)
        self.assertEqual(self.gen.get("GREEDY_CACHE_VALID"), 1)
        self.assertEqual(self.gen.get("STREAM_DECODE_MATCH"), 1)
        self.assertEqual(self.gen.get("USED_EQ_PREFILL_PLUS_ONE"), 1)
        stream = ids_after(self.gen_out, "STREAM_BYTES=")
        self.assertEqual(bytes(stream), b",\n\n")
        self.metrics["greedy"] = {
            "prompt_ids": [9419], "max_new": 2,
            "forth": self.forth_greedy, "llama": self.llama_greedy2["tokens"],
            "complete_sequence_equal": True,
            "llama_steps": self.llama_greedy2["steps"],
            "stream_bytes_hex": bytes(stream).hex(),
            "context_used_after": self.gen.get("GREEDY_USED"),
        }

    def test_04_lifecycle_and_hybrid_state(self):
        f = self.gen
        for name in ("REPLAY_MATCH", "CONT_MATCH", "EXHAUST_REJECT",
                     "EXHAUST_KEEPS_VALID", "HOOK_INVALID", "INVALID_CONT_REJECT",
                     "RESTORED_VALID", "SEED_MATCH", "MAX0_CONT_REJECT", "CLOSED"):
            self.assertEqual(f.get(name), 1, name)
        self.assertEqual(f.get("RESTORED_GEN_N"), 1)
        self.assertEqual(f.get("MAX0_N"), 0)
        self.assertEqual(f.get("MAX0_STOP"), 0)
        seed1 = ids_after(self.gen_out, "SEED1_IDS=")
        seed2 = ids_after(self.gen_out, "SEED2_IDS=")
        self.assertEqual(seed1, seed2)
        self.assertEqual(len(seed1), 3)
        self.assertEqual(f.get("CONT_FIRST"), self.forth_greedy[0])
        self.assertEqual(f.get("CONT_SECOND"), self.forth_greedy[1])
        self.metrics["hybrid_state"] = {
            "replay_bit_equal": True, "continuation_match": True,
            "context_exhaustion_rejected_without_change": True,
            "hook_change_invalidates": True, "invalid_continue_rejected": True,
            "restore_and_reset_valid": True, "seeded_sequence": seed1,
            "max0_stop_reason": f.get("MAX0_STOP"),
        }

    def test_05_teacher_forced_logits_match_pinned(self):
        self.assertEqual(self.tf_flags.get("TF_LEN"), 1)
        self.assertEqual(self.tf_flags.get("TF_VALID"), 1)
        got = self.tf_forth[0]
        ref = self.tf_llama["logits"][0]
        m = metrics(got, ref)
        self.assertLessEqual(m["max_abs"], LOGIT_ABS_TOL)
        self.assertLessEqual(m["max_rel"], LOGIT_REL_TOL)
        self.assertGreaterEqual(m["cosine"], COS_TOL)
        self.assertEqual(int(np.argmax(got)), int(np.argmax(ref)))
        self.assertEqual(set(topk(got)), set(topk(ref)))
        self.metrics["teacher_forced"] = {
            "tokens": [9419], "criteria": {
                "max_abs": LOGIT_ABS_TOL, "max_rel": LOGIT_REL_TOL,
                "cosine_min": COS_TOL, "top1_exact": True, "top5_set_exact": True,
            },
            **m, "top1_forth": int(np.argmax(got)),
            "top1_llama": int(np.argmax(ref)),
            "top5_forth": topk(got), "top5_llama": topk(ref),
        }

    def test_06_selective_loading(self):
        s = parse_flags(self.sel_smol)
        q = parse_flags(self.sel_qwen)
        self.assertEqual(s.get("ARCH"), "smollm2")
        self.assertEqual(s.get("MODEL_QWEN35"), 0)
        self.assertEqual(s.get("ARCH_QWEN35"), 0)
        self.assertEqual(s.get("TOKENIZER_PRE_QWEN"), 0)
        self.assertEqual(s.get("CHAT_QWEN35"), 0)
        self.assertEqual(s.get("MODEL_SMOLLM2"), 1)
        self.assertEqual(s.get("ARCH_SMOLLM2"), 1)

        self.assertEqual(q.get("ARCH"), "qwen35-0.8b")
        self.assertEqual(q.get("MODEL_QWEN35"), 1)
        self.assertEqual(q.get("ARCH_QWEN35"), 1)
        self.assertEqual(q.get("TOKENIZER_PRE_QWEN"), 1)
        self.assertEqual(q.get("CHAT_QWEN35"), 0)
        self.assertEqual(q.get("MODEL_SMOLLM2"), 0)
        self.assertEqual(q.get("ARCH_SMOLLM2"), 0)
        self.metrics["selective_loading"] = {"smollm2": s, "qwen35": q}

    def test_07_cli_without_generation(self):
        out = self.cli_basic
        self.assertIn("No Brain loaded.", out)
        self.assertIn("qwen35-0.8b", out)
        self.assertIn("smollm2", out)
        self.assertIn("model loaded", out)
        self.assertIn("layers=24", out)
        self.assertIn("qwen35-0.8b", out)
        self.assertIn("thinking=off", out)
        self.assertIn("thinking: off (serializer qwen35-0.8b)", out)
        self.assertIn("context_used=0  capacity=2048", out)
        self.assertIn("unloaded", out)

        sw = self.cli_switch
        self.assertIn("model loaded", sw)
        self.assertIn("arch: one architecture per process", sw)
        self.assertEqual(sw.count("model loaded"), 2)
        self.metrics["cli"] = {
            "qwen_load_alias": "qwen35-0.8b",
            "default_thinking": "off",
            "context_capacity": 2048,
            "switch_diagnostic": "arch: one architecture per process",
        }

    def test_08_graduated_27b_loads_through_ordinary_load(self):
        """010A graduation: the Qwen3.8-27B loads through the ordinary
        /load command (previously the experimental opt-in was required)."""
        if self.cli_27b is None:
            self.skipTest("27B inspection model not present")
        self.assertIn("model loaded", self.cli_27b)
        self.assertIn("config=qwen35-27b", self.cli_27b)
        self.assertIn("class=supported", self.cli_27b)
        self.metrics["graduated_27b"] = {
            "ordinary_load": True, "config": "qwen35-27b",
            "class": "supported",
        }

    def test_09_hybrid_rebuild_and_pending_accounting(self):
        h = self.hybrid
        self.assertEqual(h.get("OPEN_OK"), 1)
        self.assertEqual(h.get("BASELINE_IDS"), 11)
        self.assertEqual(h.get("BASELINE_USED"), 3)
        self.assertEqual(h.get("REPLAY_MATCH"), 1)
        self.assertEqual(h.get("BEFORE_REBUILD_USED"), 2)
        self.assertEqual(h.get("AFTER_REBUILD_USED"), 2)
        self.assertEqual(h.get("REBUILD_LEN_KEPT"), 1)
        self.assertEqual(h.get("AFTER_REBUILD_VALID"), 1)
        self.assertEqual(h.get("REBUILD_MATCH"), 1)
        self.assertEqual(h.get("LIMIT1_USED"), 1)
        self.assertEqual(h.get("LIMIT1_PENDING_CONT_OK"), 1)
        self.assertEqual(h.get("POST_CONT_USED"), 2)
        self.assertEqual(h.get("CLOSED"), 1)
        self.metrics["hybrid_rebuild"] = {
            "flags": h,
            "criteria": {
                "rebuild_from_committed_history": True,
                "continuation_after_rebuild_exact": True,
                "pending_token_accounting": True,
            },
        }

    def test_10_previous_archives_present(self):
        files = subprocess.check_output(
            ["git", "ls-tree", "-r", "--name-only", START, "--", "experiments"],
            cwd=ROOT, text=True).splitlines()
        self.assertGreater(len(files), 0)
        for rel in files:
            self.assertTrue((ROOT / rel).exists(), f"missing archive {rel}")


if __name__ == "__main__":
    unittest.main()
