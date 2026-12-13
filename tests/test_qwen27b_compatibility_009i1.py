"""Experiment 009I.1 — Qwen3.8-27B compatibility-foundation validation.

Covers:
  * exact target profile recognition and text-trunk/MTP separation;
  * Q8_0 embedding row lookup against independent Python decoding;
  * synthetic Q8_0 blocks with zero/negative/positive signed values;
  * untied BF16 vocabulary projection and final RMSNorm;
  * target-shaped allocation accounting, release and injected failures;
  * rejection of inconsistent NextN metadata.

The target model is never executed as a transformer; only isolated embedding
rows, one final norm and one vocabulary projection are evaluated.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import struct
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

from tests.gguf_ref import (  # noqa: E402
    GGUF_TYPE_FLOAT32,
    GGUF_TYPE_INT32,
    GGUF_TYPE_STRING,
    GGUF_TYPE_UINT32,
    build_synthetic_gguf,
    pack_kv_array,
    pack_kv_scalar,
    parse_gguf_independent,
)

TARGET = fb_config.qwen27b_model()
SMALL = fb_config.qwen08b_model()
PROFILE_JSON = ROOT / "experiments/009i1-qwen27b-compatibility/target-model-profile.json"
BUILD = ROOT / "build/009i1"
GFORTH = shutil.which("gforth-fast") or shutil.which("gforth")

EMBED_TOKENS = [0, 1, 760, 3841, 13477, 37550, 33075, 248044, 248046, 248055, 248319]


def forth_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items()
           if k not in {"FORTHBRAIN_LIBDIR", "FORTHBRAIN_PORTABLE_CORE"}}
    env["FORTHBRAIN_PORTABLE_CORE"] = "1"
    env["FORTHBRAIN_QWEN38_27B"] = str(TARGET)
    env["XDG_CACHE_HOME"] = str(ROOT / "build/gforth-cache-009")
    env["OPENBLAS_NUM_THREADS"] = "1"
    return env


def run_forth(path: Path, timeout: int = 900) -> str:
    p = subprocess.run([GFORTH, str(path)], cwd=ROOT, env=forth_env(),
                       capture_output=True, text=True, timeout=timeout)
    out = p.stdout + p.stderr
    if p.returncode != 0 or "error:" in out or "Backtrace" in out:
        raise AssertionError(f"{path.name} failed rc={p.returncode}\n{out[-6000:]}")
    return out


def parse_flags(text: str) -> dict[str, str]:
    d: dict[str, str] = {}
    for line in text.splitlines():
        for part in re.split(r"\s+(?=[A-Z][A-Z0-9_]*=)", line.strip()):
            if "=" in part:
                k, v = part.split("=", 1)
                d[k.strip()] = v.strip()
    return d


def metrics(got: np.ndarray, ref: np.ndarray) -> dict:
    got64 = got.astype(np.float64)
    ref64 = ref.astype(np.float64)
    diff = np.abs(got64 - ref64)
    denom = np.maximum(np.abs(ref64), 1e-12)
    return {
        "max_abs": float(diff.max()),
        "max_row_relative": float((diff / denom).max()),
        "cosine": float(np.dot(got64, ref64) /
                        (np.linalg.norm(got64) * np.linalg.norm(ref64))),
        "bit_equal": bool(np.array_equal(got.view(np.uint32), ref.view(np.uint32))),
    }


def decode_q8_0_row(raw: bytes, k: int) -> np.ndarray:
    blocks = k // 32
    out = np.empty(k, dtype=np.float32)
    for b in range(blocks):
        blk = raw[b * 34:(b + 1) * 34]
        d = np.frombuffer(blk[:2], dtype="<f2")[0].astype(np.float32)
        q = np.frombuffer(blk[2:], dtype=np.int8).astype(np.float32)
        out[b * 32:(b + 1) * 32] = d * q
    return out


class Test009I1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if GFORTH is None:
            raise unittest.SkipTest("gforth not found")
        if not TARGET.exists():
            raise unittest.SkipTest("27B target not present")
        BUILD.mkdir(parents=True, exist_ok=True)
        cls.target = parse_gguf_independent(TARGET)
        cls.by_name = {t.name: t for t in cls.target.tensors}
        cls.results: dict[str, object] = {}
        cls._write_synthetic_q8()

    @staticmethod
    def _write_synthetic_q8() -> None:
        # Two blocks: block 0 exercises the signed extremes and zero; block 1
        # exercises an all-zero lane, small magnitudes and a different scale.
        q0 = np.array([-127, -100, -64, -1, 0, 1, 64, 100, 127,
                       0, -127, 127, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6, -7, 7,
                       -8, 8, -9, 9, -10, 10, -11, 11], dtype=np.int8)
        q1 = np.array([0] * 8 + [1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6,
                                 7, -7, 8, -8, 9, -9, 10, -10, 11, -11, 12, -12],
                      dtype=np.int8)
        raw = (struct.pack("<e", 0.5) + q0.tobytes() +
               struct.pack("<e", 0.25) + q1.tobytes())
        (BUILD / "synthetic-q8.bin").write_bytes(raw)
        expected = np.concatenate([
            np.float32(0.5) * q0.astype(np.float32),
            np.float32(0.25) * q1.astype(np.float32),
        ])
        (BUILD / "synthetic-q8-expected.bin").write_bytes(expected.astype("<f4").tobytes())

    def test_01_profile_matches_extracted_json(self):
        prof = json.loads(PROFILE_JSON.read_text())
        self.assertTrue(prof["identity"]["sha256_matches"])
        self.assertTrue(prof["identity"]["bytes_match"])
        self.assertEqual(prof["text_trunk"]["trunk_layers"], 64)
        self.assertEqual(prof["text_trunk"]["recurrent_count"], 48)
        self.assertEqual(prof["text_trunk"]["full_attention_count"], 16)
        self.assertEqual(prof["text_trunk"]["full_attention_layers"],
                         list(range(3, 64, 4)))
        self.assertEqual(prof["mtp"]["tensor_count"], 15)
        self.assertEqual(prof["tensor_contracts"]["token_embd.weight"]["type"], "q8_0")
        self.assertEqual(prof["tensor_contracts"]["output.weight"]["type"], "bf16")
        self.assertEqual(prof["tensor_contracts"]["output.weight"]["dims"], [5120, 248320])
        self.assertEqual(prof["size_reconciliation"]["data_offset_plus_aligned"],
                         prof["identity"]["file_bytes"])
        self.results["profile"] = {
            "trunk": prof["text_trunk"]["trunk_layers"],
            "mtp_tensors": prof["mtp"]["tensor_count"],
            "trunk_tensor_bytes": prof["tensor_summary"]["trunk_tensor_bytes"],
        }

    def test_02_profile_and_mtp_separation(self):
        out = run_forth(ROOT / "tests/qwen27b-profile-009i1.fs", timeout=300)
        f = parse_flags(out)
        self.assertNotEqual(int(f["PROFILE"]), 0)
        self.assertEqual(f["PROFILE_VALIDATED"], "1")
        self.assertEqual(int(f["TRUNK"]), 64)
        self.assertEqual(int(f["ALL"]), 65)
        self.assertEqual(int(f["NEXTN"]), 1)
        self.assertEqual(int(f["NFULL"]), 16)
        self.assertEqual(int(f["NLINEAR"]), 48)
        self.assertEqual(int(f["LAYERS_ACCESSOR"]), 64)
        self.assertEqual(int(f["MTP_TENSORS"]), 15)
        self.assertEqual(int(f["FULL0"]), 1)
        self.assertEqual(int(f["FULL1"]), 1)
        self.assertEqual(int(f["REC62"]), 0)
        self.assertEqual((int(f["S_K"]), int(f["N_K"]), int(f["N_V"])), (128, 16, 48))
        self.assertEqual((int(f["KEY_DIM"]), int(f["VALUE_DIM"]), int(f["CONV_DIM"]),
                          int(f["KERNEL"])), (2048, 6144, 10240, 4))
        self.assertEqual(int(f["Q8_FFN_DOWN_SCRATCH"]), 18496)
        self.assertNotEqual(int(f["MTP_FULL_EXC"]), 0)
        self.assertNotEqual(int(f["MTP_REC_EXC"]), 0)
        self.assertEqual(f["PROFILE_DONE"], "1")
        self.results["separation"] = f

    def test_03_q8_0_embedding_rows(self):
        out = run_forth(ROOT / "tests/qwen27b-embedding-009i1.fs", timeout=300)
        f = parse_flags(out)
        self.assertEqual(int(f["TOK_TYPE"]), 8)
        self.assertEqual(int(f["ROW_BYTES"]), 5440)
        self.assertEqual(int(f["VOCAB"]), 248320)
        emb = self.by_name["token_embd.weight"]
        self.assertEqual(int(f["TOK_NBYTES"]), emb.nbytes)
        self.assertEqual(int(f["TOK_NE0"]), 5120)
        self.assertEqual(int(f["TOK_NE1"]), 248320)
        with TARGET.open("rb") as fh:
            rows = []
            for tok in EMBED_TOKENS:
                self.assertEqual(int(f[f"EMB_{tok}_OFF"]), tok * 5440)
                fh.seek(emb.file_offset + tok * 5440)
                raw = fh.read(5440)
                got = np.fromfile(BUILD / f"emb-{tok}.bin", dtype="<f4")
                ref = decode_q8_0_row(raw, 5120)
                self.assertEqual(got.shape, (5120,))
                self.assertTrue(np.array_equal(got.view(np.uint32), ref.view(np.uint32)),
                                f"token {tok} byte mismatch")
                rows.append({"token": tok, "bit_equal": True,
                             "max_abs": float(np.abs(got.astype(np.float64) -
                                                     ref.astype(np.float64)).max())})
        for bad in (-1, 248320, 1000000000):
            self.assertNotEqual(int(f[f"INVALID_{bad}_EXC"]), 0)
        got_syn = np.fromfile(BUILD / "synthetic-q8-decoded.bin", dtype="<f4")
        ref_syn = np.fromfile(BUILD / "synthetic-q8-expected.bin", dtype="<f4")
        self.assertTrue(np.array_equal(got_syn.view(np.uint32), ref_syn.view(np.uint32)))
        self.assertTrue(np.any(ref_syn < 0) and np.any(ref_syn > 0) and np.any(ref_syn == 0))
        self.assertEqual(f["SYNTH_OK"], "1")
        self.assertEqual(f["EMBEDDING_DONE"], "1")
        self.results["embedding"] = {"rows": rows, "synthetic_bit_equal": True}

    def test_04_untied_bf16_projection(self):
        out = run_forth(ROOT / "tests/qwen27b-output-009i1.fs", timeout=300)
        f = parse_flags(out)
        self.assertEqual(int(f["TIED"]), 0)
        self.assertNotEqual(int(f["OUT_TID"]), int(f["TOK_TID"]))
        self.assertEqual(int(f["OUT_TYPE"]), 30)
        self.assertEqual((int(f["OUT_NE0"]), int(f["OUT_NE1"])), (5120, 248320))
        self.assertEqual(int(f["OUT_NBYTES"]), 2542796800)
        self.assertEqual(int(f["NORM_TYPE"]), 0)
        self.assertEqual(int(f["NORM_NE0"]), 5120)
        self.assertEqual(int(f["VOCAB"]), 248320)
        self.assertEqual(int(f["LOGITS_BYTES"]), 248320 * 4)
        self.assertIn("gemv-bf16-f32", f["BF16_DISPATCH"])

        d = 5120
        i = np.arange(d, dtype=np.int64)
        x = ((i * 37) % 101 - 50).astype(np.float64) / 100.0
        x32 = x.astype(np.float32)

        norm = self.by_name["output_norm.weight"]
        with TARGET.open("rb") as fh:
            fh.seek(norm.file_offset)
            w = np.frombuffer(fh.read(norm.nbytes), dtype="<f4").astype(np.float64)
        eps = float(np.float32(9.999999974752427e-07))
        inv = 1.0 / np.sqrt(np.mean(x32.astype(np.float64) ** 2) + eps)
        ref_norm = (x32.astype(np.float64) * inv * w).astype(np.float32)
        got_norm = np.fromfile(BUILD / "output-norm.bin", dtype="<f4")
        norm_m = metrics(got_norm, ref_norm)
        self.assertLessEqual(norm_m["max_abs"], 1e-6)

        outw = self.by_name["output.weight"]
        M, K = outw.dims[1], outw.dims[0]
        ref_logits = np.empty(M, dtype=np.float32)
        chunk = 1024
        mm = np.memmap(TARGET, dtype="<u2", mode="r",
                       offset=outw.file_offset, shape=(M, K))
        xn = ref_norm.astype(np.float64)
        for r0 in range(0, M, chunk):
            r1 = min(M, r0 + chunk)
            bits = np.asarray(mm[r0:r1], dtype=np.uint32) << 16
            bf = bits.view(np.float32).astype(np.float64)
            ref_logits[r0:r1] = (bf @ xn).astype(np.float32)
        del mm
        got_logits = np.fromfile(BUILD / "output-logits.bin", dtype="<f4")
        self.assertEqual(got_logits.shape, (M,))
        self.assertTrue(np.all(np.isfinite(got_logits)))
        log_m = metrics(got_logits, ref_logits)
        top1 = int(np.argmax(got_logits))
        ref_top1 = int(np.argmax(ref_logits))
        top5 = set(np.argsort(got_logits)[-5:].tolist())
        ref_top5 = set(np.argsort(ref_logits)[-5:].tolist())
        self.assertEqual(top1, ref_top1)
        self.assertEqual(top5, ref_top5)
        # Bounded BF16 GEMV contract: one FP32 rounding per dot product.
        self.assertLessEqual(log_m["max_abs"], 1e-4)
        self.assertGreaterEqual(log_m["cosine"], 0.999999)
        self.results["projection"] = {
            "norm": norm_m, "logits": log_m, "top1": top1,
            "top5": sorted(top5), "out_tid": int(f["OUT_TID"]),
            "tok_tid": int(f["TOK_TID"]),
        }

    def test_05_allocation_accounting_and_release(self):
        out = run_forth(ROOT / "tests/qwen27b-allocation-009i1.fs", timeout=600)
        f = parse_flags(out)
        self.assertEqual(int(f["TRUNK"]), 64)
        self.assertEqual(int(f["NFULL"]), 16)
        self.assertEqual(int(f["NLINEAR"]), 48)
        self.assertEqual(int(f["KV_PER_POSITION"]), 16 * 2 * 1024 * 4)
        d = 5120
        for cap in (128, 512):
            def g(name: str) -> int:
                return int(f[f"CAP_{cap}_{name}"])
            alloc = g("ALLOC")
            kv = g("KV")
            rec = g("RECSTATE")
            fscratch = g("FSCRATCH")
            rscratch = g("RSCRATCH")
            self.assertEqual(g("Q8LEN"), 18496)
            self.assertEqual(int(f["Q8REQ_17408"]), 18496)
            self.assertEqual(g("MEM"), kv + rec + d * 8 + cap * 8)
            self.assertEqual(alloc, kv + rec + fscratch + rscratch + d * 8 + cap * 8)
            self.assertEqual(g("STATE"), kv + rec + cap * 8)
            self.assertEqual(g("LEGACY_SCRATCH"), d * 8)
            self.assertGreater(fscratch, 0)
            self.assertGreater(rscratch, 0)
            self.assertEqual(g("READY"), 1)
            self.assertNotEqual(g("VALID"), 0)
            self.assertEqual(g("READY_AFTER_FREE"), 0)
            for k in ("X_ZERO", "Y_ZERO", "FSCRATCH_ZERO", "RSCRATCH_ZERO",
                      "KV_ZERO", "REC_ZERO"):
                self.assertNotEqual(g(k), 0, (cap, k))
        self.assertEqual(f["ALLOCATION_DONE"], "1")
        self.results["allocation"] = f

    def test_06_partial_failure_cleanup(self):
        out = run_forth(ROOT / "tests/qwen27b-alloc-failure-009i1.fs", timeout=900)
        f = parse_flags(out)
        self.assertEqual(f["FAILURE_DONE"], "1")
        injected = int(f["INJECTED"])
        self.assertEqual(injected, 10)
        for n in (1, 2, 3, 4, 5, 8, 12, 20, 30, 40):
            code = int(f[f"FAIL_AT_{n}_EXC"])
            self.assertNotEqual(code, 0, n)
            self.assertEqual(int(f[f"FAIL_AT_{n}_READY"]), 0)
            self.assertEqual(int(f[f"FAIL_AT_{n}_VALID"]), 0)
            for k in ("X", "Y", "KV", "REC"):
                self.assertEqual(int(f[f"FAIL_AT_{n}_{k}"]), 0, (n, k))
            self.assertEqual(int(f[f"FAIL_AT_{n}_DEPTH"]), 0)
            self.assertEqual(int(f[f"RETRY_AFTER_{n}_READY"]), 1)
            self.assertNotEqual(int(f[f"RETRY_AFTER_{n}_VALID"]), 0)
            self.assertEqual(int(f[f"RETRY_AFTER_{n}_LEN"]), 0)
        self.results["failure"] = {"injected": injected, "flags": f}

    def test_07_inconsistent_nextn_metadata_rejected(self):
        # Minimal qwen35 metadata; no valid trunk tensors are needed because
        # each case must be rejected by metadata consistency checks first.
        base = [
            pack_kv_scalar("general.architecture", GGUF_TYPE_STRING, "qwen35"),
            pack_kv_scalar("qwen35.embedding_length", GGUF_TYPE_UINT32, 1024),
            pack_kv_scalar("qwen35.feed_forward_length", GGUF_TYPE_UINT32, 3584),
            pack_kv_scalar("qwen35.attention.head_count", GGUF_TYPE_UINT32, 8),
            pack_kv_scalar("qwen35.attention.head_count_kv", GGUF_TYPE_UINT32, 2),
            pack_kv_scalar("qwen35.attention.key_length", GGUF_TYPE_UINT32, 256),
            pack_kv_scalar("qwen35.attention.value_length", GGUF_TYPE_UINT32, 256),
            pack_kv_scalar("qwen35.rope.dimension_count", GGUF_TYPE_UINT32, 64),
            pack_kv_array("qwen35.rope.dimension_sections", GGUF_TYPE_INT32,
                          [11, 11, 10, 0]),
            pack_kv_scalar("qwen35.attention.layer_norm_rms_epsilon",
                           GGUF_TYPE_FLOAT32, 1e-6),
            pack_kv_scalar("qwen35.rope.freq_base", GGUF_TYPE_FLOAT32, 1e7),
            pack_kv_scalar("qwen35.full_attention_interval", GGUF_TYPE_UINT32, 4),
            pack_kv_scalar("qwen35.ssm.state_size", GGUF_TYPE_UINT32, 128),
            pack_kv_scalar("qwen35.ssm.group_count", GGUF_TYPE_UINT32, 16),
            pack_kv_scalar("qwen35.ssm.time_step_rank", GGUF_TYPE_UINT32, 16),
            pack_kv_scalar("qwen35.ssm.inner_size", GGUF_TYPE_UINT32, 2048),
            pack_kv_scalar("qwen35.ssm.conv_kernel", GGUF_TYPE_UINT32, 4),
        ]
        cases = {}
        cases["no_trunk"] = build_synthetic_gguf(base + [
            pack_kv_scalar("qwen35.block_count", GGUF_TYPE_UINT32, 2),
            pack_kv_scalar("qwen35.nextn_predict_layers", GGUF_TYPE_UINT32, 2),
        ], [])
        cases["missing_mtp_tensor"] = build_synthetic_gguf(base + [
            pack_kv_scalar("qwen35.block_count", GGUF_TYPE_UINT32, 4),
            pack_kv_scalar("qwen35.nextn_predict_layers", GGUF_TYPE_UINT32, 1),
        ], [])
        cases["nextn_inside_trunk"] = build_synthetic_gguf(base + [
            pack_kv_scalar("qwen35.block_count", GGUF_TYPE_UINT32, 4),
            pack_kv_scalar("qwen35.nextn_predict_layers", GGUF_TYPE_UINT32, 1),
        ], [("blk.0.nextn.eh_proj.weight", [1], 30, b"\x00\x00")])
        cases["undeclared_nextn"] = build_synthetic_gguf(base + [
            pack_kv_scalar("qwen35.block_count", GGUF_TYPE_UINT32, 5),
        ], [("blk.4.nextn.eh_proj.weight", [1], 30, b"\x00\x00")])
        paths = {}
        for name, blob in cases.items():
            p = BUILD / f"badmeta-{name}.gguf"
            p.write_bytes(blob)
            paths[name] = p
        script = BUILD / "badmeta-009i1.fs"
        lines = [f"require {ROOT / 'src/qwen35-model.fs'}"]
        for name, p in paths.items():
            lines.append(f's" {p}" brain-open')
            lines.append("' q35-init catch .\" BAD_" + name + "=\" . cr")
            lines.append("brain-close")
        lines.append('." BADMETA_DONE=1" cr bye')
        script.write_text("\n".join(lines) + "\n")
        out = run_forth(script, timeout=120)
        f = parse_flags(out)
        for name in cases:
            self.assertNotEqual(int(f[f"BAD_{name}"]), 0, name)
        self.assertEqual(f["BADMETA_DONE"], "1")
        self.results["badmeta"] = {k: int(f[f"BAD_{k}"]) for k in cases}

    def test_09_target_recurrent_head_mapping(self):
        prof = json.loads(PROFILE_JSON.read_text())
        self.assertEqual(prof["recurrent"]["time_step_rank_value_heads"], 48)
        self.assertEqual(prof["recurrent"]["group_count_key_heads"], 16)
        self.assertEqual(prof["recurrent"]["state_size"], 128)
        out = run_forth(ROOT / "tests/qwen27b-recurrent-mapping-009i1.fs", timeout=300)
        self.assertEqual(parse_flags(out)["RECURRENT_DONE"], "1")
        nv, nk, sk = 48, 16, 128
        st_in = np.fromfile(BUILD / "rec-state-in.bin", dtype="<f4").reshape(nv, sk, sk)
        q = np.fromfile(BUILD / "rec-q.bin", dtype="<f4").reshape(nk, sk)
        k = np.fromfile(BUILD / "rec-k.bin", dtype="<f4").reshape(nk, sk)
        v = np.fromfile(BUILD / "rec-v.bin", dtype="<f4").reshape(nv, sk)
        decay = np.fromfile(BUILD / "rec-decay.bin", dtype="<f8")
        beta = np.fromfile(BUILD / "rec-beta.bin", dtype="<f4")
        got_out = np.fromfile(BUILD / "rec-out.bin", dtype="<f4").reshape(nv, sk)
        got_state = np.fromfile(BUILD / "rec-state-out.bin", dtype="<f4").reshape(nv, sk, sk)

        def reference(mod: int):
            M = st_in.astype(np.float64).copy()
            o = np.zeros((nv, sk), dtype=np.float32)
            scale = 1.0 / np.sqrt(sk)
            for h in range(nv):
                hk = h % mod
                Mh = (M[h] * decay[h]).astype(np.float32).astype(np.float64)
                for i in range(sk):
                    acc = 0.0
                    for j in range(sk):
                        acc += Mh[i, j] * float(k[hk, j])
                    d = np.float32((float(v[h, i]) - acc) * float(beta[h]))
                    for j in range(sk):
                        Mh[i, j] = np.float32(Mh[i, j] + float(d) * float(k[hk, j]))
                M[h] = Mh
                for i in range(sk):
                    acc = 0.0
                    for j in range(sk):
                        acc += Mh[i, j] * float(q[hk, j])
                    o[h, i] = np.float32(acc * scale)
            return M.astype(np.float32), o

        ref_state, ref_out = reference(nk)
        alt_state, alt_out = reference(4)
        out_m = metrics(got_out.ravel(), ref_out.ravel())
        state_m = metrics(got_state.ravel(), ref_state.ravel())
        self.assertTrue(np.array_equal(got_out.view(np.uint32), ref_out.view(np.uint32)))
        self.assertTrue(np.array_equal(got_state.view(np.uint32), ref_state.view(np.uint32)))
        self.assertGreater(float(np.abs(alt_out.astype(np.float64) -
                                        got_out.astype(np.float64)).max()), 1e-3)
        self.results["recurrent"] = {
            "nv": nv, "nk": nk, "sk": sk, "out": out_m, "state": state_m,
            "modulo_mapping_bit_equal": True,
            "alternative_mod4_max_abs": float(np.abs(
                alt_out.astype(np.float64) - got_out.astype(np.float64)).max()),
        }

    def test_08_public_guard_and_small_model_preserved(self):
        if not SMALL.exists():
            self.skipTest("0.8B fixture not present")
        script = BUILD / "small-preserved-009i1.fs"
        script.write_text(
            f"require {ROOT / 'src/qwen35-model.fs'}\n"
            f's" {SMALL}" brain-open\n'
            '." SMALL_PROFILE27=" q35m-target-27b-profile? . cr\n'
            "q35m-init\n"
            '." SMALL_TRUNK=" q35-n-layer @ . cr\n'
            '." SMALL_ALL=" q35-n-layer-all @ . cr\n'
            '." SMALL_NEXTN=" q35-n-nextn @ . cr\n'
            '." SMALL_NFULL=" q35-n-full @ . cr\n'
            '." SMALL_NLINEAR=" q35r-n-linear @ . cr\n'
            '." SMALL_ROWS=" q35m-tok-row-bytes @ . cr\n'
            "8 q35m-alloc\n"
            '." SMALL_READY=" q35m-ready @ . ." SMALL_VALID=" q35m-valid? . cr\n'
            "q35m-free brain-close\n"
            '." SMALL_DONE=1" cr bye\n')
        out = run_forth(script, timeout=300)
        f = parse_flags(out)
        self.assertEqual(int(f["SMALL_PROFILE27"]), 0)
        self.assertEqual(int(f["SMALL_TRUNK"]), 24)
        self.assertEqual(int(f["SMALL_ALL"]), 24)
        self.assertEqual(int(f["SMALL_NEXTN"]), 0)
        self.assertEqual(int(f["SMALL_NFULL"]), 6)
        self.assertEqual(int(f["SMALL_NLINEAR"]), 18)
        self.assertEqual(int(f["SMALL_READY"]), 1)
        self.assertNotEqual(int(f["SMALL_VALID"]), 0)
        self.assertEqual(f["SMALL_DONE"], "1")
        self.results["small"] = f


if __name__ == "__main__":
    unittest.main()
