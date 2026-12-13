#!/usr/bin/env python3
"""010A.1 — model lifecycle and admission regression drivers.

Drives tests/model-lifecycle-010a1.fs (finding F1: the public engine
information surface across loaded / unloaded / failed-loading states) and
tests/model-admission-010a1.fs / tests/model-admission-qwen35-010a1.fs
(finding F2: complete structural tensor admission for the three supported
configurations), using synthetic GGUF fixtures with tensor directories
(tests/gguf_synth.py) and the recorded local model weights as positive
controls.

The lifecycle suite additionally compares logit captures before and after a
failed replacement to prove generation remains byte-stable after recovery.
"""
from __future__ import annotations

import os
import struct
import unittest
from pathlib import Path
import sys as _fb_sys
if str(Path(__file__).resolve().parents[1]) not in _fb_sys.path:
    _fb_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import fb_config


ROOT = Path(__file__).resolve().parents[1]
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location(
    "bench_pids", ROOT / "tools" / "bench-pids.py")
bench_pids = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench_pids)
PID_DIR = ROOT / "build/tmp/010a1/pids"

GFORTH = fb_config.resolve_gforth(fast=True)
SMALL = ROOT / "build/models/SmolLM2-135M-Instruct-Q4_0.gguf"
QWEN08 = fb_config.qwen08b_model()
QWEN27 = fb_config.qwen27b_model()
TMP = ROOT / "build/tmp/010a1/tests"
FIX = TMP / "fix"
OUT = TMP / "out"

from tests.gguf_synth import (  # noqa: E402
    GGML_TYPE_BLOCK, GGML_TYPE_SIZE, arch_kv, kv_f32, kv_i32_array,
    kv_str_array, kv_string, kv_u32, synth_gguf_tensors, tensor_nbytes,
)


def base_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = f"{GFORTH.rsplit('/', 1)[0]}:{env.get('PATH', '')}"
    env["FORTHBRAIN_LIBDIR"] = str(ROOT / "build")
    env["XDG_CACHE_HOME"] = str(ROOT / "build/gforth-cache-010")
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["TERM"] = "dumb"
    env.pop("FORTHBRAIN_PORTABLE_CORE", None)
    env.pop("FORTHBRAIN_BATCH_SIZE", None)
    return env


def run_fs(script: Path, env_extra: dict | None = None,
           timeout: int = 1800) -> str:
    env = base_env()
    if env_extra:
        env.update(env_extra)
    rc, combined = bench_pids.run_recorded(
        [GFORTH, str(script)], env=env, cwd=ROOT, pid_dir=PID_DIR,
        timeout=timeout, task=f"010a1-{script.stem}")
    if rc != 0:
        raise AssertionError(f"{script.name} exited {rc}:\n"
                             f"{combined[-6000:]}")
    return combined


# --- SmolLM2-135M fixture layouts -------------------------------------------
# The validated dimension set (also used by architectures/smollm2/arch.fs).
SM2_KV = arch_kv("llama", tokenizer_pre="smollm", extra={
    "llama.block_count": 30,
    "llama.embedding_length": 576,
    "llama.feed_forward_length": 1536,
    "llama.attention.head_count": 9,
    "llama.attention.head_count_kv": 3,
    "llama.vocab_size": 49152,
    "llama.context_length": 8192,
})

SM2_BLOCK = [
    ("attn_norm.weight", 0, (576,)), ("ffn_norm.weight", 0, (576,)),
    ("attn_q.weight", 2, (576, 576)), ("attn_k.weight", 2, (576, 192)),
    ("attn_v.weight", 2, (576, 192)), ("attn_output.weight", 2, (576, 576)),
    ("ffn_gate.weight", 2, (576, 1536)), ("ffn_up.weight", 2, (576, 1536)),
    ("ffn_down.weight", 2, (1536, 576)),
]


def sm2_full_tensors(selector=None) -> list:
    """The complete 273-tensor SmolLM2-135M layout. selector(block, suffix,
    type, dims) -> (type, dims) | None drops the tensor when None."""
    out = [("token_embd.weight", 8, (576, 49152)),
           ("output_norm.weight", 0, (576,))]
    for blk in range(30):
        for suffix, ty, dims in SM2_BLOCK:
            if selector is None:
                out.append((f"blk.{blk}.{suffix}", ty, dims))
            else:
                res = selector(blk, suffix, ty, dims)
                if res is not None:
                    out.append((f"blk.{blk}.{suffix}", res[0], res[1]))
    return out


# --- Qwen3.5-0.8B fixtures --------------------------------------------------
QWEN08_KV = arch_kv("qwen35", tokenizer_pre="qwen35", extra={
    "qwen35.block_count": 24,
    "qwen35.embedding_length": 1024,
    "qwen35.feed_forward_length": 3584,
    "qwen35.attention.head_count": 8,
    "qwen35.attention.head_count_kv": 2,
    "qwen35.attention.key_length": 256,
    "qwen35.attention.value_length": 256,
    "qwen35.full_attention_interval": 4,
    "qwen35.ssm.state_size": 128,
    "qwen35.ssm.group_count": 16,
    "qwen35.ssm.time_step_rank": 16,
    "qwen35.ssm.conv_kernel": 4,
    "qwen35.ssm.inner_size": 2048,
    "qwen35.context_length": 262144,
    "qwen35.rope.dimension_count": 64,
})

Q8_FULL = [
    ("attn_norm.weight", 0, (1024,)), ("post_attention_norm.weight", 0, (1024,)),
    ("attn_q.weight", 1, (1024, 4096)), ("attn_k.weight", 1, (1024, 512)),
    ("attn_v.weight", 8, (1024, 512)), ("attn_output.weight", 8, (2048, 1024)),
    ("attn_q_norm.weight", 0, (256,)), ("attn_k_norm.weight", 0, (256,)),
    ("ffn_gate.weight", 1, (1024, 3584)), ("ffn_up.weight", 1, (1024, 3584)),
    ("ffn_down.weight", 1, (3584, 1024)),
]
Q8_REC = [
    ("attn_norm.weight", 0, (1024,)), ("post_attention_norm.weight", 0, (1024,)),
    ("attn_qkv.weight", 8, (1024, 6144)), ("attn_gate.weight", 1, (1024, 2048)),
    ("ssm_beta.weight", 1, (1024, 16)), ("ssm_alpha.weight", 1, (1024, 16)),
    ("ssm_out.weight", 1, (2048, 1024)),
    ("ffn_gate.weight", 8, (1024, 3584)), ("ffn_up.weight", 8, (1024, 3584)),
    ("ffn_down.weight", 8, (3584, 1024)),
    ("ssm_conv1d.weight", 0, (4, 6144)), ("ssm_dt.bias", 0, (16,)),
    ("ssm_a", 0, (16,)), ("ssm_norm.weight", 0, (128,)),
]


def qwen08_full_tensors(selector=None) -> list:
    out = [("token_embd.weight", 1, (1024, 248320)),
           ("output_norm.weight", 0, (1024,))]
    for blk in range(24):
        layout = Q8_FULL if (blk + 1) % 4 == 0 else Q8_REC
        for suffix, ty, dims in layout:
            if selector is None:
                out.append((f"blk.{blk}.{suffix}", ty, dims))
            else:
                res = selector(blk, suffix, ty, dims)
                if res is not None:
                    out.append((f"blk.{blk}.{suffix}", res[0], res[1]))
    return out


# --- Qwen3.8-27B profile metadata (complete, zero tensors) -------------------
def qwen27b_profile_kvs() -> list:
    kvs = arch_kv("qwen35", tokenizer_pre="qwen35", extra={})
    for key, val in {
        "qwen35.block_count": 65,
        "qwen35.nextn_predict_layers": 1,
        "qwen35.embedding_length": 5120,
        "qwen35.feed_forward_length": 17408,
        "qwen35.attention.head_count": 24,
        "qwen35.attention.head_count_kv": 4,
        "qwen35.attention.key_length": 256,
        "qwen35.attention.value_length": 256,
        "qwen35.full_attention_interval": 4,
        "qwen35.ssm.state_size": 128,
        "qwen35.ssm.group_count": 16,
        "qwen35.ssm.time_step_rank": 48,
        "qwen35.ssm.inner_size": 6144,
        "qwen35.ssm.conv_kernel": 4,
        "qwen35.rope.dimension_count": 64,
        "qwen35.context_length": 262144,
        "tokenizer.ggml.bos_token_id": 248044,
        "tokenizer.ggml.eos_token_id": 248046,
        "tokenizer.ggml.padding_token_id": 248055,
    }.items():
        kvs.append((key, 0, kv_u32(key, val)))
    kvs.append(("qwen35.rope.freq_base", 0, kv_f32("qwen35.rope.freq_base", 1e7)))
    kvs.append(("qwen35.attention.layer_norm_rms_epsilon", 0, kv_f32(
        "qwen35.attention.layer_norm_rms_epsilon", 1e-6)))
    kvs.append(("qwen35.rope.dimension_sections", 0, kv_i32_array(
        "qwen35.rope.dimension_sections", [11, 11, 10, 0])))
    kvs.append(("tokenizer.ggml.tokens", 0, kv_str_array(
        "tokenizer.ggml.tokens", ["x"] * 248320)))
    kvs.append(("tokenizer.ggml.token_type", 0, kv_i32_array(
        "tokenizer.ggml.token_type", [2] * 248320)))
    kvs.append(("tokenizer.ggml.merges", 0, kv_str_array(
        "tokenizer.ggml.merges", ["a b"] * 247587)))
    return kvs


def prepare_fixtures() -> dict[str, str]:
    FIX.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    paths = {
        "FB_ML_SMOLLM2": str(SMALL),
        "FB_ML_QWEN08": str(QWEN08),
        "FB_ML_OUT": str(OUT),
    }
    # bad-magic file (garbage body) for the swap-contract negative
    bad = FIX / "bad-magic.gguf"
    bad.write_bytes(b"NOPE" + bytes(512))
    paths["FB_ML_BAD_MAGIC"] = str(bad)

    # F2 smollm2 fixtures
    zero = FIX / "sm2-zero.gguf"
    synth_gguf_tensors(zero, SM2_KV, [])
    paths["FB_AD_ZERO"] = str(zero)

    missing = FIX / "sm2-missing.gguf"
    sel = lambda b, s, t, d: None if (b, s) == (29, "ffn_down.weight") else (t, d)
    synth_gguf_tensors(missing, SM2_KV, sm2_full_tensors(sel))
    paths["FB_AD_MISSING"] = str(missing)

    wrongdim = FIX / "sm2-wrongdim.gguf"
    sel = lambda b, s, t, d: (t, (576, 12345)) if s == "attn_q.weight" and b == 0 else (t, d)
    synth_gguf_tensors(wrongdim, SM2_KV, sm2_full_tensors(sel))
    paths["FB_AD_WRONGDIM"] = str(wrongdim)

    wrongfmt = FIX / "sm2-wrongfmt.gguf"
    sel = lambda b, s, t, d: (0, d) if s in ("attn_q.weight",) and b == 3 else (t, d)
    synth_gguf_tensors(wrongfmt, SM2_KV, sm2_full_tensors(sel))
    paths["FB_AD_WRONGFMT"] = str(wrongfmt)

    # a structurally complete valid-layout file must pass preflight
    invalid = FIX / "sm2-invalid.gguf"
    synth_gguf_tensors(invalid, SM2_KV, sm2_full_tensors())
    paths["FB_AD_INVALID"] = str(invalid)

    # F2 qwen35-0.8b fixtures
    qzero = FIX / "q08-zero.gguf"
    synth_gguf_tensors(qzero, QWEN08_KV, [])
    paths["FB_QAD_ZERO"] = str(qzero)

    qmissing = FIX / "q08-missing.gguf"
    sel = lambda b, s, t, d: None if (b, s) == (3, "attn_q.weight") else (t, d)
    synth_gguf_tensors(qmissing, QWEN08_KV, qwen08_full_tensors(sel))
    paths["FB_QAD_MISSING"] = str(qmissing)

    qwrongdim = FIX / "q08-wrongdim.gguf"
    tensors = [("token_embd.weight", 1, (768, 248320)),
               ("output_norm.weight", 0, (1024,))] + qwen08_full_tensors()[2:]
    synth_gguf_tensors(qwrongdim, QWEN08_KV, tensors)
    paths["FB_QAD_WRONGDIM"] = str(qwrongdim)

    qwrongfmt = FIX / "q08-wrongfmt.gguf"
    tensors = [("token_embd.weight", 3, (1024, 248320)),
               ("output_norm.weight", 0, (1024,))] + qwen08_full_tensors()[2:]
    synth_gguf_tensors(qwrongfmt, QWEN08_KV, tensors)
    paths["FB_QAD_WRONGFMT"] = str(qwrongfmt)

    # F2 27B: complete validated profile metadata, zero tensors
    q27 = FIX / "q27-profile-zerotensors.gguf"
    synth_gguf_tensors(q27, qwen27b_profile_kvs(), [])
    paths["FB_QAD_27PROFILE"] = str(q27)

    return paths


class TestModelLifecycle010A1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = prepare_fixtures()

    @unittest.skipUnless(SMALL.exists(), "SmolLM2 reference Brain missing")
    def test_failed_replacement_information_surface(self):
        out = run_fs(ROOT / "tests/model-lifecycle-010a1.fs", self.env)
        self.assertIn("MODEL_LIFECYCLE_010A1_OK", out)
        self.assertNotIn("Invalid memory address", out)
        # the original failure diagnostic must survive unchanged through
        # both the fb-load and the fb-open replacement paths
        self.assertIn("diag1=[cgen: max-seq must be in [1, 4096]]", out)
        self.assertIn("diag2=[cgen: max-seq must be in [1, 4096]]", out)
        # the loaded/unloaded surface must be reported (no stale identity)
        self.assertIn("fb_loaded=0", out)

    @unittest.skipUnless(SMALL.exists(), "SmolLM2 reference Brain missing")
    def test_generation_byte_stable_after_recovery(self):
        base = (OUT / "baseline-logits.bin").read_bytes()
        rec = (OUT / "recovered-logits.bin").read_bytes()
        self.assertEqual(base, rec,
                         "generation after failed-replacement recovery must "
                         "be byte-identical to the pre-failure baseline")


class TestModelAdmission010A1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = prepare_fixtures()

    @unittest.skipUnless(SMALL.exists(), "SmolLM2 reference Brain missing")
    def test_smollm2_complete_admission(self):
        out = run_fs(ROOT / "tests/model-admission-010a1.fs", self.env)
        self.assertIn("MODEL_ADMISSION_010A1_OK", out)
        # symptom-specific detail lines for each rejection class:
        # missing required tensor / wrong dimension / unsupported format
        self.assertIn("required tensor token_embd.weight is missing", out)
        self.assertIn("required tensor blk.29.ffn_down.weight is missing", out)
        self.assertIn("second dimension 12345", out)
        self.assertIn("has unsupported format", out)

    @unittest.skipUnless(QWEN08.is_file(), "Qwen3.5-0.8B model not present")
    def test_qwen35_complete_admission(self):
        out = run_fs(ROOT / "tests/model-admission-qwen35-010a1.fs",
                     self.env, timeout=2400)
        self.assertIn("MODEL_ADMISSION_QWEN35_010A1_OK", out)
        self.assertIn("class=supported", out)
        self.assertIn("config=qwen35-0.8b", out)
        # symptom-specific detail lines for the 0.8B rejection classes
        self.assertIn("required tensor token_embd.weight is missing", out)
        self.assertIn("required tensor blk.3.attn_q.weight is missing", out)
        self.assertIn("unsupported format", out)
        # 27B profile admission rejects the zero-tensor profile file
        self.assertIn("no validated configuration", out)

    @unittest.skipUnless(QWEN27.is_file(), "Qwen3.8-27B model not present")
    def test_qwen27b_profile_fixture_built(self):
        # the fixture itself is created by setUpClass; this guard just
        # verifies it exists and is the advertised size class
        p = TMP / "fix" / "q27-profile-zerotensors.gguf"
        self.assertGreater(p.stat().st_size, 1_000_000)


if __name__ == "__main__":
    unittest.main()