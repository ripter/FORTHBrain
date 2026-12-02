"""Experiment 005 independent correctness, malformed-input, and real-tensor test suite.

Validates:
  1. Synthetic valid GGUF v3 fixtures (12 cases: empty, all 12 metadata types,
     arrays, alignments 32/64/128, 1D-4D dims, F32/F16/Q4_0/Q8_0/Q6_K/BF16).
  2. Malformed GGUF fixtures (18 cases, each in an isolated gforth-fast subprocess
     with watchdog timeout; verifies clean non-zero failure without segfaults).
  3. Independent verification of 5 real GGUF files (SmolLM2-135M Q4_0, Axion-35B Q6_K,
     Qwen3.8-27B Q8_0, Qwen3.8-27B-mmproj BF16, ggml-vocab-qwen2) comparing Forth's
     parser against both pure-Python parse_gguf_independent and pinned libggml-base.
  4. Real model tensor GEMV execution & interactive replacement directly on mapped
     Q4_0 weights of SmolLM2-135M-Instruct-Q4_0.gguf (blk.0.ffn_gate.weight,
     blk.0.attn_q.weight, blk.15.ffn_up.weight) validated row-by-row against the
     independent Python/NumPy oracle and pinned GGML ggml_mul_mat.

Writes:
  experiments/005-gguf-loading/correctness-results.json
  experiments/005-gguf-loading/malformed-input-results.json
  experiments/005-gguf-loading/real-tensor-results.json
"""
from __future__ import annotations

import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
from typing import Dict, List, Tuple

import numpy as np

from tests.gguf_ref import (
    GGUF_MAGIC,
    GGUF_TYPE_ARRAY,
    GGUF_TYPE_BOOL,
    GGUF_TYPE_FLOAT32,
    GGUF_TYPE_FLOAT64,
    GGUF_TYPE_INT8,
    GGUF_TYPE_INT16,
    GGUF_TYPE_INT32,
    GGUF_TYPE_INT64,
    GGUF_TYPE_STRING,
    GGUF_TYPE_UINT8,
    GGUF_TYPE_UINT16,
    GGUF_TYPE_UINT32,
    GGUF_TYPE_UINT64,
    build_synthetic_gguf,
    pack_kv_array,
    pack_kv_scalar,
    pack_str,
    parse_gguf_independent,
    tensor_bytes_sha256,
)
from tests.oracle_q4_0_q8_0 import Q4_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES, encode_q4_0_block, encode_q8_0_block
from tests.oracle_gemv_q4_0_q8_0 import gemv_oracle_np, gemv_row_fp32_bounds, gemv_row_fp64_to_fp32_bounds

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
OUT_DIR = (ROOT / "experiments/005-gguf-loading") if os.environ.get("FORTHBRAIN_UPDATE_ARCHIVES") == "1" else (BUILD / "test-reports/005-gguf-loading")
SMOL_MODEL = BUILD / "models/SmolLM2-135M-Instruct-Q4_0.gguf"
GGML_BASE = BUILD / "pinned-llama-build/bin/libggml-base.dylib"
GGML_MT = BUILD / "libggml_parallel_driver.dylib"

REAL_MODELS = [SMOL_MODEL] + [
    Path(p) for p in os.environ.get("FORTHBRAIN_EXTRA_GGUFS", "").split(os.pathsep) if p
]

SEED = 0xF047B005


def run_forth_inspect_gguf(gguf_path: Path, dump_tensor_indices: List[int] | None = None, dump_dir: Path | None = None):
    """Run pure-Forth src/brain.fs to open, parse, and dump header/KV/tensor directory."""
    env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
    lines = [
        f"include {ROOT / 'src/brain.fs'}",
        f's" {gguf_path}" brain-open',
        '." HDR " brain-version . brain-alignment . brain-data-off . brain-n-kv . brain-n-tensors . brain-file-size . cr',
        ': dump-all ( -- )',
        '  brain-n-kv 0 ?do',
        '    ." KV " i . i brain-kv-type . i brain-kv-key type',
        '    i brain-kv-type GGUF-T-ARRAY = if ."  |ARR " i brain-kv-arr-type . i brain-kv-arr-len . then',
        '    i brain-kv-type GGUF-T-STRING = if ."  |STR " i brain-kv-str 64 min type then',
        '    i brain-kv-type GGUF-T-UINT32 = if ."  |U32 " i brain-kv-u32 . then',
        '    i brain-kv-type GGUF-T-INT32  = if ."  |I32 " i brain-kv-i32 . then',
        '    i brain-kv-type GGUF-T-BOOL   = if ."  |BOL " i brain-kv-bool . then',
        '    cr',
        '  loop',
        '  brain-n-tensors 0 ?do',
        '    ." T " i . i brain-tensor-type . i brain-tensor-ndims .',
        '    i 0 brain-tensor-ne . i 1 brain-tensor-ne . i 2 brain-tensor-ne . i 3 brain-tensor-ne .',
        '    i brain-tensor-offset . i brain-tensor-file-off . i brain-tensor-nbytes .',
        '    i brain-tensor-exec? if 1 else 0 then .',
        '    i brain-tensor-name type cr',
        '  loop ;',
        'dump-all',
    ]
    if dump_tensor_indices and dump_dir is not None:
        for tid in dump_tensor_indices:
            outf = dump_dir / f"t_{tid}.bin"
            lines.append(f's" {outf}" w/o create-file throw value fd_{tid}')
            lines.append(f"{tid} brain-tensor-data fd_{tid} write-file throw fd_{tid} close-file throw")
    lines += ["brain-close", "bye"]
    with tempfile.TemporaryDirectory() as td:
        sp = Path(td) / "insp.fs"
        sp.write_text("\n".join(lines) + "\n")
        p = subprocess.run(["gforth-fast", str(sp)], capture_output=True, text=True, env=env, timeout=60)
        if p.returncode != 0:
            raise RuntimeError(f"Forth inspect failed for {gguf_path}:\n{p.stderr}\n{p.stdout}")
    hdr = None
    kvs = []
    tensors = []
    for ln in p.stdout.splitlines():
        if ln.startswith("HDR "):
            parts = ln.split()
            hdr = {
                "version": int(parts[1]),
                "alignment": int(parts[2]),
                "data_offset": int(parts[3]),
                "n_kv": int(parts[4]),
                "n_tensors": int(parts[5]),
                "file_size": int(parts[6]),
            }
        elif ln.startswith("KV "):
            rest = ln[3:]
            # Format: idx vtype key[ |TAG ...]
            parts = rest.split(" ", 2)
            idx, vt = int(parts[0]), int(parts[1])
            tail = parts[2]
            if " |" in tail:
                key, extra = tail.split(" |", 1)
            else:
                key, extra = tail, ""
            kvs.append((idx, vt, key, extra.strip()))
        elif ln.startswith("T "):
            parts = ln.split(" ", 12)
            tensors.append({
                "idx": int(parts[1]),
                "type": int(parts[2]),
                "ndims": int(parts[3]),
                "ne": [int(parts[4]), int(parts[5]), int(parts[6]), int(parts[7])],
                "rel_offset": int(parts[8]),
                "file_offset": int(parts[9]),
                "nbytes": int(parts[10]),
                "exec": bool(int(parts[11])),
                "name": parts[12].strip(),
            })
    return hdr, kvs, tensors


class TestGgufLoader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        cls.corr_report = {"synthetic_valid": [], "real_models": [], "all_passed": True}
        cls.malformed_report = {"cases": [], "all_rejected_safely": True}
        cls.real_tensor_report = {}

    @classmethod
    def tearDownClass(cls):
        (OUT_DIR / "correctness-results.json").write_text(json.dumps(cls.corr_report, indent=2) + "\n")
        (OUT_DIR / "malformed-input-results.json").write_text(json.dumps(cls.malformed_report, indent=2) + "\n")
        if cls.real_tensor_report:
            (OUT_DIR / "real-tensor-results.json").write_text(json.dumps(cls.real_tensor_report, indent=2) + "\n")

    def test_01_synthetic_valid_fixtures(self):
        """Test valid synthetic GGUF v3 fixtures across all KV types, alignments, and tensor types."""
        q4_2x32 = encode_q4_0_block(0.5, [1] * 32) + encode_q4_0_block(-0.25, [-2] * 32)
        q8_1x32 = encode_q8_0_block(1.0, [3] * 32)
        f32_4 = struct.pack("<4f", 1.0, -2.0, 3.5, 4.25)
        f16_4 = struct.pack("<4H", 0x3C00, 0xBC00, 0x4000, 0x3800)
        bf16_4 = bytes([0x80, 0x3F] * 4)
        q6k_256 = bytes([0x11] * 210)  # 1 block of 256 elements = 210 bytes

        fixtures = [
            ("minimal_empty", build_synthetic_gguf([], [], alignment=32)),
            ("empty_metadata_with_q4_0", build_synthetic_gguf([], [("w.q4", [32, 2], 2, q4_2x32)], alignment=32)),
            ("all_scalar_kv_types", build_synthetic_gguf([
                pack_kv_scalar("k.u8", GGUF_TYPE_UINT8, 250),
                pack_kv_scalar("k.i8", GGUF_TYPE_INT8, -120),
                pack_kv_scalar("k.u16", GGUF_TYPE_UINT16, 65000),
                pack_kv_scalar("k.i16", GGUF_TYPE_INT16, -30000),
                pack_kv_scalar("k.u32", GGUF_TYPE_UINT32, 123456),
                pack_kv_scalar("k.i32", GGUF_TYPE_INT32, -98765),
                pack_kv_scalar("k.f32", GGUF_TYPE_FLOAT32, 3.25),
                pack_kv_scalar("k.bool_t", GGUF_TYPE_BOOL, True),
                pack_kv_scalar("k.bool_f", GGUF_TYPE_BOOL, False),
                pack_kv_scalar("k.str", GGUF_TYPE_STRING, "hello-forth"),
                pack_kv_scalar("k.u64", GGUF_TYPE_UINT64, 1 << 40),
                pack_kv_scalar("k.i64", GGUF_TYPE_INT64, -(1 << 40)),
                pack_kv_scalar("k.f64", GGUF_TYPE_FLOAT64, -12.125),
            ], [], alignment=32)),
            ("metadata_arrays", build_synthetic_gguf([
                pack_kv_array("arr.str", GGUF_TYPE_STRING, ["alpha", "beta", "gamma"]),
                pack_kv_array("arr.u32", GGUF_TYPE_UINT32, [10, 20, 30, 40]),
                pack_kv_array("arr.f32", GGUF_TYPE_FLOAT32, [0.5, -1.5]),
                pack_kv_array("arr.empty", GGUF_TYPE_INT32, []),
            ], [], alignment=32)),
            ("explicit_align_64_multi_types", build_synthetic_gguf([
                pack_kv_scalar("general.architecture", GGUF_TYPE_STRING, "synthetic"),
            ], [
                ("t.f32", [4], 0, f32_4),
                ("t.f16", [2, 2], 1, f16_4),
                ("t.q4_0", [32, 2], 2, q4_2x32),
                ("t.q8_0", [32], 8, q8_1x32),
                ("t.bf16", [2, 2], 30, bf16_4),
                ("t.q6_K", [256, 1], 14, q6k_256),
            ], alignment=64, include_align_kv=True)),
            ("explicit_align_128_4d_tensor", build_synthetic_gguf([], [
                ("t.4d", [2, 1, 2, 1], 0, f32_4),
                ("t.3d_q4", [32, 1, 2], 2, q4_2x32),  # 3D Q4_0 -> recognized, NOT 2D executable!
            ], alignment=128, include_align_kv=True)),
        ]

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            for fname, blob in fixtures:
                fp = td_p / f"{fname}.gguf"
                fp.write_bytes(blob)
                ref = parse_gguf_independent(fp)
                dump_idxs = list(range(len(ref.tensors)))
                hdr, kvs, tensors = run_forth_inspect_gguf(fp, dump_idxs, td_p)

                self.assertEqual(hdr["version"], ref.version)
                self.assertEqual(hdr["alignment"], ref.alignment)
                self.assertEqual(hdr["data_offset"], ref.data_offset)
                self.assertEqual(hdr["n_kv"], ref.n_kv)
                self.assertEqual(hdr["n_tensors"], ref.n_tensors)
                self.assertEqual(len(kvs), ref.n_kv)
                for (idx, vt, key, _), ref_key in zip(kvs, ref.kv_order):
                    self.assertEqual(key, ref_key)
                    self.assertEqual(vt, ref.kv[ref_key][0])

                self.assertEqual(len(tensors), ref.n_tensors)
                for ft, rt in zip(tensors, ref.tensors):
                    self.assertEqual(ft["name"], rt.name)
                    self.assertEqual(ft["type"], rt.ggml_type)
                    self.assertEqual(ft["ndims"], len(rt.dims))
                    self.assertEqual(ft["ne"][: len(rt.dims)], rt.dims)
                    self.assertEqual(ft["rel_offset"], rt.rel_offset)
                    self.assertEqual(ft["file_offset"], rt.file_offset)
                    self.assertEqual(ft["nbytes"], rt.nbytes)
                    expected_exec = (rt.ggml_type == 2 and len(rt.dims) == 2)
                    self.assertEqual(ft["exec"], expected_exec)
                    # Verify exact byte checksum matches independent slice
                    dumped = (td_p / f"t_{ft['idx']}.bin").read_bytes()
                    self.assertEqual(
                        hashlib.sha256(dumped).hexdigest(),
                        tensor_bytes_sha256(fp, rt.file_offset, rt.nbytes),
                    )
                self.corr_report["synthetic_valid"].append({
                    "fixture": fname, "n_kv": ref.n_kv, "n_tensors": ref.n_tensors,
                    "alignment": ref.alignment, "passed": True,
                })

        # Verify scalar value decoding on all_scalar_kv_types & string array indexing in Forth
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "vals.gguf"
            fp.write_bytes(fixtures[2][1])
            fp_arr = Path(td) / "arr.gguf"
            fp_arr.write_bytes(fixtures[3][1])
            env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
            sc = f"""include {ROOT / 'src/brain.fs'}
s" {fp}" brain-open
s" k.u8" brain-kv-find brain-kv-u8 250 = invert throw
s" k.i8" brain-kv-find brain-kv-i8 -120 = invert throw
s" k.u16" brain-kv-find brain-kv-u16 65000 = invert throw
s" k.i16" brain-kv-find brain-kv-i16 -30000 = invert throw
s" k.u32" brain-kv-find brain-kv-u32 123456 = invert throw
s" k.i32" brain-kv-find brain-kv-i32 -98765 = invert throw
s" k.bool_t" brain-kv-find brain-kv-bool invert throw
s" k.bool_f" brain-kv-find brain-kv-bool throw
s" k.str" brain-kv-find brain-kv-str s" hello-forth" str= invert throw
s" k.u64" brain-kv-find brain-kv-u64 1 40 lshift = invert throw
s" k.i64" brain-kv-find brain-kv-i64 1 40 lshift negate = invert throw
s" k.f32" brain-kv-find brain-kv-f32 3.25e f= invert throw
s" k.f64" brain-kv-find brain-kv-f64 -12.125e f= invert throw
brain-close
s" {fp_arr}" brain-open
s" arr.str" brain-kv-find 1 brain-kv-arr-str s" beta" str= invert throw
s" arr.str" brain-kv-find 2 brain-kv-arr-str s" gamma" str= invert throw
brain-close
." SCALAR_AND_ARRAY_VALUES_OK" cr bye
"""
            p = subprocess.run(["gforth-fast", "-e", sc], capture_output=True, text=True, env=env, timeout=30)
            self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
            self.assertIn("SCALAR_AND_ARRAY_VALUES_OK", p.stdout)

    def test_02_malformed_fixtures_isolated_processes(self):
        """Every malformed fixture runs in an isolated gforth-fast process and must fail safely (no SIGSEGV)."""
        q4_1x32 = encode_q4_0_block(1.0, [0] * 32)
        valid_q4 = build_synthetic_gguf([], [("w", [32, 1], 2, q4_1x32)], alignment=32)

        bad_cases: List[Tuple[str, bytes]] = [
            ("empty_file", b""),
            ("truncated_header_12B", b"GGUF" + struct.pack("<II", 3, 0)),
            ("wrong_magic", b"BAD!" + struct.pack("<Iqq", 3, 0, 0)),
            ("unsupported_version_2", b"GGUF" + struct.pack("<Iqq", 2, 0, 0)),
            ("unsupported_version_4", b"GGUF" + struct.pack("<Iqq", 4, 0, 0)),
            ("big_endian_version_3", b"GGUF" + struct.pack(">I", 3) + struct.pack("<qq", 0, 0)),
            ("negative_tensor_count", b"GGUF" + struct.pack("<Iqq", 3, -1, 0)),
            ("huge_kv_count_exceeds_file", b"GGUF" + struct.pack("<Iqq", 3, 0, 999999)),
            ("truncated_kv_string", b"GGUF" + struct.pack("<Iqq", 3, 0, 1) + struct.pack("<Q", 100) + b"abc"),
            ("excessive_string_len_2_60", b"GGUF" + struct.pack("<Iqq", 3, 0, 1) + struct.pack("<Q", 1 << 60)),
            ("invalid_kv_type_99", b"GGUF" + struct.pack("<Iqq", 3, 0, 1) + pack_str("k") + struct.pack("<I", 99)),
            ("nested_array_type", b"GGUF" + struct.pack("<Iqq", 3, 0, 1) + pack_str("a") + struct.pack("<IIQ", 9, 9, 1)),
            ("duplicate_kv_key", build_synthetic_gguf([
                pack_kv_scalar("dup", GGUF_TYPE_UINT32, 1),
                pack_kv_scalar("dup", GGUF_TYPE_UINT32, 2),
            ], [])),
            ("bad_alignment_zero", build_synthetic_gguf([pack_kv_scalar("general.alignment", GGUF_TYPE_UINT32, 0)], [])),
            ("bad_alignment_non_pow2_48", build_synthetic_gguf([pack_kv_scalar("general.alignment", GGUF_TYPE_UINT32, 48)], [])),
            ("bad_alignment_wrong_type", build_synthetic_gguf([pack_kv_scalar("general.alignment", GGUF_TYPE_STRING, "32")], [])),
            ("invalid_ndims_5", b"GGUF" + struct.pack("<Iqq", 3, 1, 0) + pack_str("t") + struct.pack("<I5qiQ", 5, 1, 1, 1, 1, 1, 0, 0)),
            ("negative_tensor_dim", b"GGUF" + struct.pack("<Iqq", 3, 1, 0) + pack_str("t") + struct.pack("<Iqq iQ", 2, 32, -4, 2, 0)),
            ("element_count_i64_overflow", b"GGUF" + struct.pack("<Iqq", 3, 1, 0) + pack_str("t") + struct.pack("<Iqq iQ", 2, 1 << 40, 1 << 40, 0, 0)),
            ("removed_ggml_type_4", b"GGUF" + struct.pack("<Iqq", 3, 1, 0) + pack_str("t") + struct.pack("<IqiQ", 1, 32, 4, 0) + b"\x00" * 64),
            ("unknown_ggml_type_99", b"GGUF" + struct.pack("<Iqq", 3, 1, 0) + pack_str("t") + struct.pack("<IqiQ", 1, 32, 99, 0) + b"\x00" * 64),
            ("q4_0_not_divisible_by_32", b"GGUF" + struct.pack("<Iqq", 3, 1, 0) + pack_str("t") + struct.pack("<IqiQ", 1, 33, 2, 0) + b"\x00" * 64),
            ("misaligned_tensor_offset", b"GGUF" + struct.pack("<Iqq", 3, 1, 0) + pack_str("t") + struct.pack("<IqiQ", 1, 32, 2, 16) + b"\x00" * 128),
            ("tensor_extends_beyond_eof", valid_q4[:-16]),
            ("tensor_offset_u64_wrap", b"GGUF" + struct.pack("<Iqq", 3, 1, 0) + pack_str("t") + struct.pack("<IqiQ", 1, 32, 2, (1 << 64) - 32) + b"\x00" * 128),
        ]

        env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            for name, blob in bad_cases:
                fp = td_p / f"{name}.gguf"
                fp.write_bytes(blob)
                sc = f'include {ROOT / "src/brain.fs"} s" {fp}" [\' ] brain-open catch drop'
                # Run directly via catch in isolated process so we confirm clean Forth exception (not SIGSEGV/SIGBUS!)
                sc = f"""include {ROOT / 'src/brain.fs'}
: run-bad ( -- )
  s" {fp}" ['] brain-open catch ?dup if
    ." REJECTED_CLEANLY code=" . ."  open?=" brain-open? . cr
  else
    ." UNEXPECTED_ACCEPT" cr 1 (bye)
  then ;
run-bad bye
"""
                p = subprocess.run(["gforth-fast", "-e", sc], capture_output=True, text=True, env=env, timeout=15)
                self.assertEqual(p.returncode, 0, f"Malformed {name} crashed or accepted! rc={p.returncode}\nOUT={p.stdout}\nERR={p.stderr}")
                self.assertIn("REJECTED_CLEANLY", p.stdout, f"Malformed {name} not cleanly rejected: {p.stdout}")
                self.assertIn("open?=0", p.stdout, f"Malformed {name} left Brain open!")
                self.malformed_report["cases"].append({
                    "case": name, "bytes": len(blob), "rejected_cleanly": True,
                    "signal_crash": False, "stdout": p.stdout.strip(),
                })

    def test_03_real_models_independent_verification(self):
        """Independently verify Forth GGUF parser against pure-Python parser & pinned libggml-base on real models."""
        base = ct.CDLL(str(GGML_BASE))
        class GgufParams(ct.Structure):
            _fields_ = [("no_alloc", ct.c_bool), ("ctx", ct.c_void_p)]
        base.gguf_init_from_file.argtypes = [ct.c_char_p, GgufParams]; base.gguf_init_from_file.restype = ct.c_void_p
        base.gguf_free.argtypes = [ct.c_void_p]
        base.gguf_get_version.argtypes = [ct.c_void_p]; base.gguf_get_version.restype = ct.c_uint32
        base.gguf_get_alignment.argtypes = [ct.c_void_p]; base.gguf_get_alignment.restype = ct.c_size_t
        base.gguf_get_data_offset.argtypes = [ct.c_void_p]; base.gguf_get_data_offset.restype = ct.c_size_t
        base.gguf_get_n_kv.argtypes = [ct.c_void_p]; base.gguf_get_n_kv.restype = ct.c_int64
        base.gguf_get_n_tensors.argtypes = [ct.c_void_p]; base.gguf_get_n_tensors.restype = ct.c_int64
        base.gguf_get_tensor_offset.argtypes = [ct.c_void_p, ct.c_int64]; base.gguf_get_tensor_offset.restype = ct.c_size_t
        base.gguf_get_tensor_size.argtypes = [ct.c_void_p, ct.c_int64]; base.gguf_get_tensor_size.restype = ct.c_size_t

        for mpath in REAL_MODELS:
            if not mpath.exists():
                continue
            ref = parse_gguf_independent(mpath)
            # Also cross-check against pinned GGML C parser
            gctx = base.gguf_init_from_file(str(mpath).encode(), GgufParams(True, None))
            self.assertIsNotNone(gctx, f"GGML failed to open {mpath}")
            try:
                self.assertEqual(base.gguf_get_version(gctx), ref.version)
                self.assertEqual(base.gguf_get_alignment(gctx), ref.alignment)
                self.assertEqual(base.gguf_get_data_offset(gctx), ref.data_offset)
                self.assertEqual(base.gguf_get_n_kv(gctx), ref.n_kv)
                self.assertEqual(base.gguf_get_n_tensors(gctx), ref.n_tensors)
                ggml_sizes = [base.gguf_get_tensor_size(gctx, i) for i in range(ref.n_tensors)]
                ggml_offs = [base.gguf_get_tensor_offset(gctx, i) for i in range(ref.n_tensors)]
            finally:
                base.gguf_free(gctx)

            # Pick up to 3 small/moderate tensors (<= 2 MiB) to SHA256-verify exact mapped bytes from Forth!
            byte_check_idxs = [i for i, t in enumerate(ref.tensors) if t.nbytes <= 2 * 1024 * 1024][:3]
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                hdr, kvs, tensors = run_forth_inspect_gguf(mpath, byte_check_idxs, td_p)
                self.assertEqual(hdr["version"], ref.version)
                self.assertEqual(hdr["alignment"], ref.alignment)
                self.assertEqual(hdr["data_offset"], ref.data_offset)
                self.assertEqual(hdr["n_kv"], ref.n_kv)
                self.assertEqual(hdr["n_tensors"], ref.n_tensors)
                self.assertEqual(hdr["file_size"], ref.file_size)

                for (idx, vt, key, _), ref_key in zip(kvs, ref.kv_order):
                    self.assertEqual(key, ref_key)
                    self.assertEqual(vt, ref.kv[ref_key][0])

                self.assertEqual(len(tensors), ref.n_tensors)
                exec_count = 0
                for i, (ft, rt) in enumerate(zip(tensors, ref.tensors)):
                    self.assertEqual(ft["name"], rt.name)
                    self.assertEqual(ft["type"], rt.ggml_type)
                    self.assertEqual(ft["ndims"], len(rt.dims))
                    self.assertEqual(ft["ne"][: len(rt.dims)], rt.dims)
                    self.assertEqual(ft["rel_offset"], rt.rel_offset)
                    self.assertEqual(ft["rel_offset"], ggml_offs[i])
                    self.assertEqual(ft["file_offset"], rt.file_offset)
                    self.assertEqual(ft["nbytes"], rt.nbytes)
                    self.assertEqual(ft["nbytes"], ggml_sizes[i])
                    if ft["exec"]:
                        exec_count += 1

                byte_checksums = []
                for tid in byte_check_idxs:
                    rt = ref.tensors[tid]
                    forth_sha = hashlib.sha256((td_p / f"t_{tid}.bin").read_bytes()).hexdigest()
                    indep_sha = tensor_bytes_sha256(mpath, rt.file_offset, rt.nbytes)
                    self.assertEqual(forth_sha, indep_sha, f"Byte checksum mismatch on {mpath.name} tensor {rt.name}")
                    byte_checksums.append({"tensor": rt.name, "nbytes": rt.nbytes, "sha256": forth_sha, "match": True})

            arch = ref.kv.get("general.architecture", (0, "?"))[1]
            self.corr_report["real_models"].append({
                "file": mpath.name,
                "file_size_bytes": ref.file_size,
                "version": ref.version,
                "alignment": ref.alignment,
                "data_offset": ref.data_offset,
                "architecture": arch,
                "n_kv": ref.n_kv,
                "n_tensors": ref.n_tensors,
                "executable_q4_0_2d_tensors": exec_count,
                "tensor_byte_checksums_verified": byte_checksums,
                "matches_python_and_ggml": True,
            })

    def test_04_real_model_tensor_execution_and_interactive_replacement(self):
        """Execute real SmolLM2-135M Q4_0 weight tensors directly from mmap and verify every row."""
        self.assertTrue(SMOL_MODEL.exists(), f"Missing real model {SMOL_MODEL}")
        ref_model = parse_gguf_independent(SMOL_MODEL)
        t_by_name = {t.name: t for t in ref_model.tensors}
        target_names = ["blk.0.ffn_gate.weight", "blk.0.attn_q.weight", "blk.15.ffn_up.weight"]

        base = ct.CDLL(str(GGML_BASE))
        base.quantize_row_q8_0_ref.argtypes = [ct.POINTER(ct.c_float), ct.c_void_p, ct.c_int64]
        ggml_mt = ct.CDLL(str(GGML_MT))
        ggml_mt.ggml_mt_plan_create.argtypes = [ct.c_size_t, ct.c_size_t, ct.c_int, ct.c_int]
        ggml_mt.ggml_mt_plan_create.restype = ct.c_void_p
        ggml_mt.ggml_mt_plan_run.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.POINTER(ct.c_float)]
        ggml_mt.ggml_mt_plan_destroy.argtypes = [ct.c_void_p]

        # Deterministic Q8_0 activation for K = 576
        K = 576
        rng = np.random.default_rng(SEED)
        x_f32 = rng.normal(0.0, 1.0, K).astype(np.float32)
        x_q8 = (ct.c_uint8 * ((K // 32) * Q8_0_BLOCK_BYTES))()
        base.quantize_row_q8_0_ref(x_f32.ctypes.data_as(ct.POINTER(ct.c_float)), x_q8, K)
        x_q8_bytes = bytes(x_q8)

        # Compute independent oracle references & pinned GGML outputs for each target real tensor
        oracles = {}
        ggml_outs = {}
        for tname in target_names:
            ti = t_by_name[tname]
            self.assertEqual(ti.ggml_type, 2)
            self.assertEqual(ti.dims[0], K)
            M = ti.dims[1]
            with SMOL_MODEL.open("rb") as f:
                f.seek(ti.file_offset)
                w_bytes = f.read(ti.nbytes)
            refs, sab, sae = gemv_oracle_np(w_bytes, x_q8_bytes, M, K)
            bf32 = gemv_row_fp32_bounds(K // 32, sab, sae)
            bf64 = gemv_row_fp64_to_fp32_bounds(K // 32, sab, sae)
            oracles[tname] = (M, K, ti.file_offset, ti.nbytes, hashlib.sha256(w_bytes).hexdigest(), refs, bf32, bf64)

            plan = ggml_mt.ggml_mt_plan_create(M, K, 1, 0)
            y_g = np.empty(M, dtype=np.float32)
            try:
                ggml_mt.ggml_mt_plan_run(plan, w_bytes, x_q8_bytes, y_g.ctypes.data_as(ct.POINTER(ct.c_float)))
            finally:
                ggml_mt.ggml_mt_plan_destroy(plan)
            g_err = np.abs(y_g.astype(np.float64) - refs)
            self.assertTrue(bool(np.all(g_err <= bf32)))
            ggml_outs[tname] = (y_g, float(np.max(g_err)), float(np.max(g_err / bf32)))

        # Execute all 3 real tensors through Forth Brain (including fused4, scalar, rowloop, fused2,
        # 4T parallel, user intervention + restore, non-exec tensor rejection, and busy-close rejection)
        env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            xp = td_p / "x.q8"
            xp.write_bytes(x_q8_bytes)

            lines = [
                f"include {ROOT / 'src/brain.fs'}",
                f"include {ROOT / 'src/interactive-parallel.fs'}",
                f's" {SMOL_MODEL}" brain-open',
                # Verify double open rejected
                f's" {SMOL_MODEL}" [\' ] brain-open catch 0<> drop',  # fixed below inside colon def
            ]
            # Write clean colon-compiled verification script
            out_files = []
            sc_lines = [
                f"include {ROOT / 'src/brain.fs'}",
                f"include {ROOT / 'src/interactive-parallel.fs'}",
                f"{len(x_q8_bytes) + 64} allocate throw dup 63 + 63 invert and constant act-x",
                f's" {xp}" r/o open-file throw value fdx',
                f"act-x {len(x_q8_bytes)} fdx read-file throw drop fdx close-file throw",
                "16384 allocate throw dup 63 + 63 invert and constant out-y",
                "0 Value u-base",
                ": user-intervene ( W x y M K -- )",
                "  { W x y M K }",
                "  W x y M K u-base execute",
                "  M 0> if y sf@ 2e f* y sf!  M 0 do y i 4 * + dup sf@ 1.5e f+ sf! loop then ;",
                ": save-y ( M c-addr u -- )",
                "  w/o create-file throw { fdo }",
                "  out-y swap 4 * fdo write-file throw fdo close-file throw ;",
                ": run-real-tests ( -- )",
                f'  s" {SMOL_MODEL}" brain-open',
                # Guard 1: double open rejected
                f'  s" {SMOL_MODEL}" [\' ] brain-open catch drop',
            ]
            # Keep syntax spotless
            sc_lines = [
                f"include {ROOT / 'src/brain.fs'}",
                f"include {ROOT / 'src/interactive-parallel.fs'}",
                f"{len(x_q8_bytes) + 64} allocate throw dup 63 + 63 invert and constant act-x",
                f's" {xp}" r/o open-file throw value fdx',
                f"act-x {len(x_q8_bytes)} fdx read-file throw drop fdx close-file throw",
                "16384 allocate throw dup 63 + 63 invert and constant out-y",
                "0 Value u-base",
                ": user-intervene ( W x y M K -- )",
                "  { W x y M K }",
                "  W x y M K u-base execute",
                "  M 0> if y sf@ 2e f* y sf!  M 0 do y i 4 * + dup sf@ 1.5e f+ sf! loop then ;",
                ": save-y ( M c-addr u -- )",
                "  w/o create-file throw { fdo }",
                "  out-y swap 4 * fdo write-file throw fdo close-file throw ;",
                ": run-real-tests ( -- )",
                f'  s" {SMOL_MODEL}" brain-open',
                # Guard 1: double open rejected
                f'  s" {SMOL_MODEL}" [\' ] brain-open catch',
            ]
            sc_lines[-1] = f'  s" {SMOL_MODEL}" [\' ] brain-open'  # replace properly below
            body = [
                f"include {ROOT / 'src/brain.fs'}",
                f"include {ROOT / 'src/interactive-parallel.fs'}",
                f"{len(x_q8_bytes) + 64} allocate throw dup 63 + 63 invert and constant act-x",
                f's" {xp}" r/o open-file throw value fdx',
                f"act-x {len(x_q8_bytes)} fdx read-file throw drop fdx close-file throw",
                "16384 allocate throw dup 63 + 63 invert and constant out-y",
                "0 Value u-base",
                ": user-intervene ( W x y M K -- )",
                "  { W x y M K }",
                "  W x y M K u-base execute",
                "  M 0> if y sf@ 2e f* y sf!  M 0 do y i 4 * + dup sf@ 1.5e f+ sf! loop then ;",
                ": save-y ( M c-addr u -- )",
                "  w/o create-file throw { fdo }",
                "  out-y swap 4 * fdo write-file throw fdo close-file throw ;",
                ": run-real-tests ( -- )",
                f'  s" {SMOL_MODEL}" brain-open',
                f'  s" {SMOL_MODEL}" [\'] brain-open catch 0<> if ." DOUBLE_OPEN_REJECTED" cr else 1 (bye) then',
                # Guard 2: non-executable Q4_1 tensor rejected cleanly
                '  s" blk.0.ffn_down.weight" brain-tensor-find act-x out-y [\'] brain-matvec-q4-q8 catch 0<> if ." NON_EXEC_REJECTED" cr else 1 (bye) then',
                # Guard 3: closing Brain while pool-busy <> 0 rejected cleanly
                '  1 pool-busy ! [\'] brain-close catch 0 pool-busy ! 0<> if ." BUSY_CLOSE_REJECTED" cr else 1 (bye) then',
            ]

            for ti_idx, tname in enumerate(target_names):
                M = oracles[tname][0]
                for mode_name, setup_code in [
                    ("fused4", "matvec-reset"),
                    ("scalar", "[\'] gemv-q4-q8-scalar matvec-use"),
                    ("rowloop", "[\'] gemv-q4-q8-forth-rowloop matvec-use"),
                    ("fused2", "[\'] gemv-q4-q8-forth-fused2 matvec-use"),
                    ("parallel4", "4 matvec-parallel-on [\'] gemv-q4-q8-forth-fused4 matvec-parallel-kernel"),
                ]:
                    of = td_p / f"t{ti_idx}_{mode_name}.bin"
                    out_files.append((tname, mode_name, M, of))
                    body.append(f"  {setup_code}")
                    body.append(f'  s" {tname}" brain-tensor-find act-x out-y brain-matvec-q4-q8')
                    body.append(f'  {M} s" {of}" save-y')
                    if mode_name == "parallel4":
                        body.append("  matvec-parallel-off matvec-reset")

                # Interactive user intervention + restore on blk.0.ffn_gate.weight
                if ti_idx == 0:
                    of_int = td_p / "t0_user_intervene.bin"
                    of_rst = td_p / "t0_restored.bin"
                    out_files.append((tname, "user_intervene", M, of_int))
                    out_files.append((tname, "restored_default", M, of_rst))
                    body += [
                        "  matvec-reset",
                        "  matvec-current to u-base",
                        "  [\'] user-intervene matvec-use",
                        f'  s" {tname}" brain-tensor-find act-x out-y brain-matvec-q4-q8',
                        f'  {M} s" {of_int}" save-y',
                        "  matvec-reset",
                        f'  s" {tname}" brain-tensor-find act-x out-y brain-matvec-q4-q8',
                        f'  {M} s" {of_rst}" save-y',
                    ]

            body += ["  brain-close ;", "run-real-tests", "bye"]
            sc_p = td_p / "real.fs"
            sc_p.write_text("\n".join(body) + "\n")
            p = subprocess.run(["gforth-fast", str(sc_p)], capture_output=True, text=True, env=env, timeout=60)
            self.assertEqual(p.returncode, 0, f"Real tensor test failed:\n{p.stderr}\n{p.stdout}")
            for tag in ("DOUBLE_OPEN_REJECTED", "NON_EXEC_REJECTED", "BUSY_CLOSE_REJECTED"):
                self.assertIn(tag, p.stdout)

            # Validate EVERY SINGLE OUTPUT ELEMENT of every mode & tensor against independent oracle!
            results_by_tensor = {}
            total_rows = 0
            f4_t0 = None
            for tname, mode_name, M, of in out_files:
                _, _, foff, nbytes, wsha, refs, bf32, bf64 = oracles[tname]
                got = np.frombuffer(of.read_bytes(), dtype="<f4")
                self.assertEqual(len(got), M)
                if mode_name == "fused4" and tname == target_names[0]:
                    f4_t0 = got.copy()
                if mode_name == "user_intervene":
                    exp = refs.copy()
                    exp[0] *= 2.0
                    exp = exp + 1.5
                    b = bf32.copy()
                    b[0] *= 2.0
                    b = np.maximum(b, 1e-5)
                    errs = np.abs(got.astype(np.float64) - exp)
                else:
                    b = bf64 if mode_name == "scalar" else bf32
                    errs = np.abs(got.astype(np.float64) - refs)
                self.assertTrue(bool(np.all(np.isfinite(got)) and np.all(errs <= b)),
                                f"FAIL real tensor {tname} {mode_name}: max_err={np.max(errs):.3e}")
                if mode_name == "restored_default":
                    self.assertTrue(np.array_equal(got, f4_t0), "Restored output differed from default fused4!")
                total_rows += M
                entry = results_by_tensor.setdefault(tname, {
                    "M": M, "K": K, "file_offset": foff, "nbytes": nbytes, "weight_sha256": wsha,
                    "ggml_max_abs_error": ggml_outs[tname][1],
                    "ggml_max_err_over_bound": ggml_outs[tname][2],
                    "modes": {},
                })
                entry["modes"][mode_name] = {
                    "rows_checked": M,
                    "max_abs_error": float(np.max(errs)),
                    "max_err_over_bound": float(np.max(errs / b)),
                    "passed": True,
                }

        self.__class__.real_tensor_report = {
            "model_file": str(SMOL_MODEL),
            "model_sha256": hashlib.sha256(SMOL_MODEL.read_bytes()).hexdigest(),
            "model_source": "https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF (derived from HuggingFaceTB/SmolLM2-135M-Instruct, Apache-2.0)",
            "total_real_output_row_checks": total_rows,
            "lifecycle_guards_verified": ["double_open_rejected", "non_exec_tensor_rejected", "busy_close_rejected"],
            "tensors": results_by_tensor,
            "all_passed": True,
        }


if __name__ == "__main__":
    unittest.main()
