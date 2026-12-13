"""Experiment R001.2 — DeltaNet execution contracts and Stage-D verification."""
from __future__ import annotations

import os
from pathlib import Path
import sys as _fb_sys
if str(Path(__file__).resolve().parents[1]) not in _fb_sys.path:
    _fb_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import fb_config

import random
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SMALL = fb_config.qwen08b_model()
TARGET = fb_config.qwen27b_model()
GGML_HARNESS = REPO / "build/r001_1/ggml_ops_harness"
GFORTH = shutil.which("gforth-fast") or shutil.which("gforth")


class TestR0012DeltaNetContracts(unittest.TestCase):
    def _env(self) -> dict[str, str]:
        env = os.environ.copy()
        for k in list(env):
            if k.startswith("FB_"):
                del env[k]
        env["XDG_CACHE_HOME"] = str((REPO / "build/gforth-cache-r001").resolve())
        env["FORTHBRAIN_LIBDIR"] = str((REPO / "build").resolve())
        return env

    def test_01_state_invalidation_replay_and_hooks(self) -> None:
        if not SMALL.exists():
            self.skipTest("0.8B model unavailable")
        env = self._env()
        env.pop("FORTHBRAIN_LIBDIR", None)
        env["FORTHBRAIN_PORTABLE_CORE"] = "1"
        env["FB_SMALL_MODEL"] = str(SMALL)
        proc = subprocess.run(
            [GFORTH, str(REPO / "tests/r001-2-state-validity.fs")],
            env=env, capture_output=True, text=True, check=True,
        )
        self.assertIn("R001_2_STATE_FAILS=0", proc.stdout)

    def test_02_ssm_delta_f32_ggml_matches_pinned_ggml_synthetic(self) -> None:
        if not GGML_HARNESS.exists():
            self.skipTest("ggml_ops_harness not built")
        rng = random.Random(20261203)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            for nv, nk, sk in [(2, 1, 1), (4, 2, 7), (4, 2, 16), (6, 2, 19), (4, 2, 32)]:
                st = np.array([rng.gauss(0, 0.5) for _ in range(nv * sk * sk)], dtype=np.float32)
                q = np.array([rng.gauss(0, 0.2) for _ in range(nk * sk)], dtype=np.float32)
                k = np.array([rng.gauss(0, 0.2) for _ in range(nk * sk)], dtype=np.float32)
                v = np.array([rng.gauss(0, 0.5) for _ in range(nv * sk)], dtype=np.float32)
                g = np.array([-abs(rng.gauss(0.1, 0.4)) for _ in range(nv)], dtype=np.float32)
                b = np.array([rng.uniform(0.05, 0.95) for _ in range(nv)], dtype=np.float32)
                pst, pq, pk, pv, pg, pb = [tdp / f"s{sk}_{x}.f32" for x in ("st", "q", "k", "v", "g", "b")]
                for arr, p in [(st, pst), (q, pq), (k, pk), (v, pv), (g, pg), (b, pb)]:
                    arr.tofile(p)
                fo_g, fs_g = tdp / f"og_{sk}.f32", tdp / f"sg_{sk}.f32"
                fo_f, fs_f = tdp / f"of_{sk}.f32", tdp / f"sf_{sk}.f32"
                subprocess.run(
                    [str(GGML_HARNESS), "deltanet", str(pst), str(pq), str(pk), str(pv), str(pg), str(pb),
                     str(fo_g), str(fs_g), str(nv), str(nk), str(sk)],
                    check=True,
                )
                code = f"""
require src/qwen35-recurrent.fs
: rf ( ca u -- buf ) r/o bin open-file throw {{ fd }} fd file-size throw drop dup 1 max allocate throw dup rot fd read-file throw drop fd close-file throw ;
: wf ( buf n ca u -- ) w/o bin create-file throw {{ fd }} fd write-file throw fd close-file throw ;
s" {pst}" rf Value st
s" {pq}"  rf Value q
s" {pk}"  rf Value k
s" {pv}"  rf Value v
s" {pg}"  rf Value g
s" {pb}"  rf Value b
{nv} 8 * allocate throw Value dec
{nv} {sk} * 4 * allocate throw Value out
: go
  {nv} 0 do g i 4 * + sf@ fexp dec i 8 * + df! loop
  st q k v dec b out {nv} {nk} {sk} ssm-delta-f32-ggml
  out {nv * sk * 4} s" {fo_f}" wf
  st {nv * sk * sk * 4} s" {fs_f}" wf ;
go bye
"""
                subprocess.run([GFORTH], input=code, text=True, env=self._env(), check=True, capture_output=True)
                og, of = np.fromfile(fo_g, dtype=np.float32), np.fromfile(fo_f, dtype=np.float32)
                sg, sf = np.fromfile(fs_g, dtype=np.float32), np.fromfile(fs_f, dtype=np.float32)
                out_diff = float(np.max(np.abs(og.astype(np.float64) - of.astype(np.float64))))
                st_diff = float(np.max(np.abs(sg.astype(np.float64) - sf.astype(np.float64))))
                self.assertLessEqual(out_diff, 1e-6, f"output diff {out_diff} for s_k={sk}")
                self.assertLessEqual(st_diff, 1e-6, f"state diff {st_diff} for s_k={sk}")
                if sk % 16 == 0:
                    # For 16-aligned dimensions, any difference can only come from libm expf vs RNE exp
                    self.assertLessEqual(out_diff, 1e-7, f"aligned output diff {out_diff} for s_k={sk}")

    def test_03_rmsnorm_exact_and_swiglu_ggml_match_pinned_ggml(self) -> None:
        if not GGML_HARNESS.exists():
            self.skipTest("ggml_ops_harness not built")
        rng = random.Random(1337)
        n = 256
        x = np.array([rng.gauss(0, 2.0) for _ in range(n)], dtype=np.float32)
        w = np.array([1.0 + rng.gauss(0, 0.3) for _ in range(n)], dtype=np.float32)
        u = np.array([rng.gauss(0, 1.5) for _ in range(n)], dtype=np.float32)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            fx, fw, fu = tdp / "x.f32", tdp / "w.f32", tdp / "u.f32"
            x.tofile(fx); w.tofile(fw); u.tofile(fu)
            fg_r, ff_r = tdp / "gr.f32", tdp / "fr.f32"
            fg_s, ff_s = tdp / "gs.f32", tdp / "fs.f32"
            subprocess.run([str(GGML_HARNESS), "rmsnorm", str(fx), str(fw), str(fg_r), str(n), "1e-6", "1"], check=True)
            subprocess.run([str(GGML_HARNESS), "swiglu", str(fx), str(fu), str(fg_s), str(n)], check=True)
            code = f"""
require src/nn-ops.fs
: rf ( ca u -- buf ) r/o bin open-file throw {{ fd }} fd file-size throw drop dup 1 max allocate throw dup rot fd read-file throw drop fd close-file throw ;
: wf ( buf n ca u -- ) w/o bin create-file throw {{ fd }} fd write-file throw fd close-file throw ;
s" {fx}" rf Value bx
s" {fw}" rf Value bw
s" {fu}" rf Value bu
{n * 4} allocate throw Value by
: go
  bx bw by {n} 1e-6 rms-norm-f32-ggml-exact
  by {n * 4} s" {ff_r}" wf
  bx bu by {n} silu-mul-f32-ggml
  by {n * 4} s" {ff_s}" wf ;
go bye
"""
            subprocess.run([GFORTH], input=code, text=True, env=self._env(), check=True, capture_output=True)
            self.assertEqual(fg_r.read_bytes(), ff_r.read_bytes(), "rms-norm-f32-ggml-exact mismatch")
            self.assertEqual(fg_s.read_bytes(), ff_s.read_bytes(), "silu-mul-f32-ggml mismatch")

    def test_04_gemv_f16_f32_ggml_matches_08b_capture_bit_exact(self) -> None:
        cap19 = fb_config.BUILD / "scratch-009h/discrepancy/llama_cap19"
        if not SMALL.exists() or not (cap19 / "linear_attn_out-0.bin").exists():
            self.skipTest("0.8B model or llama_cap19 unavailable")
        g0 = np.fromfile(cap19 / "final_output-0.bin", dtype=np.float32).reshape(19, -1)[9]
        o0 = np.fromfile(cap19 / "linear_attn_out-0.bin", dtype=np.float32).reshape(19, -1)[9]
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            fg, fo = tdp / "g0.f32", tdp / "o0.f32"
            g0.tofile(fg)
            code = f"""
require src/qwen35-model.fs
: rf ( ca u -- buf ) r/o bin open-file throw {{ fd }} fd file-size throw drop dup 1 max allocate throw dup rot fd read-file throw drop fd close-file throw ;
: wf ( buf n ca u -- ) w/o bin create-file throw {{ fd }} fd write-file throw fd close-file throw ;
s" {SMALL}" brain-open
s" blk.0.ssm_out.weight" brain-tensor-find dup brain-tensor-data drop Value W
0 brain-tensor-ne Value K
s" blk.0.ssm_out.weight" brain-tensor-find 1 brain-tensor-ne Value M
s" {fg}" rf Value x
M 4 * allocate throw Value y
W x y M K gemv-f16-f32-ggml
y M 4 * s" {fo}" wf
y free throw x free throw brain-close bye
"""
            env = self._env()
            env.pop("FORTHBRAIN_LIBDIR", None)
            env["FORTHBRAIN_PORTABLE_CORE"] = "1"
            subprocess.run([GFORTH], input=code, text=True, env=env, check=True, capture_output=True)
            cand = np.fromfile(fo, dtype=np.float32)
            self.assertEqual(cand.tobytes(), o0.tobytes(), "gemv-f16-f32-ggml mismatch on blk.0.ssm_out")


if __name__ == "__main__":
    unittest.main()
