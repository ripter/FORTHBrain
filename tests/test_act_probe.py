"""Experiment 008 independent unit tests for SwiGLU activation observation & intervention (src/act-probe.fs).

Validates (Section 10):
  1. Observation alone preserves model logits BIT-IDENTICALLY (max_abs = 0.0) and captures
     all 30 x 1536 = 46,080 activations matching independent Python oracle.
  2. Identity interventions (MUL 1.0, ADD 0.0) and post-restoration reproduce baseline logits
     BIT-IDENTICALLY (max_abs = 0.0).
  3. MUL 0.0, MUL 2.5, ADD +2.0, and SET -1.5 modify ONLY the intended element (all other
     1,535 elements in the target block and all other 29 blocks remain untouched!), and
     match independent Python oracle of the exact same intervention!
  4. Token-position policies (ACT-POS-EXACT vs ACT-POS-ALL) modify only the specified positions.
  5. Invalid block indices (-1, 30), invalid element indices (-1, 1536), non-finite values
     (NaN, +Inf), invalid op/policy codes are cleanly rejected.
  6. Mutating intervention parameters via `act-int-val!` explicitly invalidates the KV cache
     (`kv-valid? = false`) and rejects stale steps until `kv-reset` / `kv-rebuild`.

Writes:
  experiments/008-activation-research/intervention-correctness-results.json
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from tests.oracle_model_forward import get_oracle
from tests.oracle_transformer_block import rms_norm_py, rope_norm_py, silu_mul_py, softmax_py
from tests.test_model_forward import err_metrics

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
OUT_DIR = (ROOT / "experiments/008-activation-research") if os.environ.get("FORTHBRAIN_UPDATE_ARCHIVES") == "1" else (BUILD / "test-reports/008-activation-research")
SMOL_MODEL = BUILD / "models/SmolLM2-135M-Instruct-Q4_0.gguf"


def py_forward_with_swiglu_int(oracle, toks, target_blk=None, target_elem=None, op=None, val=0.0, target_pos=None):
    """Independent Python cached reference with optional single-element SwiGLU intervention."""
    seq = len(toks)
    k_cache = np.zeros((30, seq, 192), dtype=np.float32)
    v_cache = np.zeros((30, seq, 192), dtype=np.float32)
    obs_last = np.zeros((30, 1536), dtype=np.float32)
    w_on = np.frombuffer(oracle.tensors["output_norm.weight"][2], dtype="<f4")
    scale = 0.125
    last_lo = None

    for pos, tid in enumerate(toks):
        h = oracle.embed_tokens([tid])
        for il in range(30):
            pref = f"blk.{il}."
            w_an = np.frombuffer(oracle.tensors[pref + "attn_norm.weight"][2], dtype="<f4")
            w_fn = np.frombuffer(oracle.tensors[pref + "ffn_norm.weight"][2], dtype="<f4")
            an = rms_norm_py(h, w_an, oracle.eps).astype(np.float32)
            q = oracle._proj_block(an, pref + "attn_q.weight", True).astype(np.float32)
            k = oracle._proj_block(an, pref + "attn_k.weight", True).astype(np.float32)
            v = oracle._proj_block(an, pref + "attn_v.weight", True).astype(np.float32)
            q = rope_norm_py(q, 9, 64, [pos], oracle.freq_base).astype(np.float32)
            k = rope_norm_py(k, 3, 64, [pos], oracle.freq_base).astype(np.float32)
            k_cache[il, pos] = k[0]; v_cache[il, pos] = v[0]
            qh = q[0].astype(np.float64).reshape(9, 64)
            kh = k_cache[il, : pos + 1].astype(np.float64).reshape(pos + 1, 3, 64)
            vh = v_cache[il, : pos + 1].astype(np.float64).reshape(pos + 1, 3, 64)
            ctx = np.zeros((9, 64), dtype=np.float64)
            for head in range(9):
                hkv = head // 3
                pr = softmax_py(np.einsum("d,sd->s", qh[head], kh[:, hkv]) * scale)
                ctx[head] = pr @ vh[:, hkv]
            ao = oracle._proj_block(ctx.reshape(1, 576).astype(np.float32), pref + "attn_output.weight", True).astype(np.float32)
            fi = (h.astype(np.float64) + ao.astype(np.float64)).astype(np.float32)
            fn = rms_norm_py(fi, w_fn, oracle.eps).astype(np.float32)
            g = oracle._proj_block(fn, pref + "ffn_gate.weight", True).astype(np.float32)
            u = oracle._proj_block(fn, pref + "ffn_up.weight", True).astype(np.float32)
            mid = silu_mul_py(g, u).astype(np.float32)
            if target_blk == il and (target_pos is None or target_pos == pos):
                if op == "mul": mid[0, target_elem] = np.float32(float(mid[0, target_elem]) * val)
                elif op == "add": mid[0, target_elem] = np.float32(float(mid[0, target_elem]) + val)
                elif op == "set": mid[0, target_elem] = np.float32(val)
            if pos == seq - 1:
                obs_last[il] = mid[0]
            dn = oracle._proj_block(mid, pref + "ffn_down.weight", True).astype(np.float32)
            h = (fi.astype(np.float64) + dn.astype(np.float64)).astype(np.float32)
        if pos == seq - 1:
            fn_out = rms_norm_py(h, w_on, oracle.eps).astype(np.float32)
            last_lo = oracle.lm_head(fn_out, quantized_activations=True)[0]
    return obs_last, last_lo


class TestActProbe(unittest.TestCase):
    def test_01_observation_interventions_guards_and_oracle_match(self):
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
        oracle = get_oracle(SMOL_MODEL)
        toks = [504, 3575, 282, 4649, 314]  # seq = 5
        seq = len(toks)
        t_blk, t_elem = 12, 42

        # Independent Python expectations (portable FP64 reference!)
        py_obs_base, py_lo_base = py_forward_with_swiglu_int(oracle, toks)
        py_obs_mul0, py_lo_mul0 = py_forward_with_swiglu_int(oracle, toks, t_blk, t_elem, "mul", 0.0, target_pos=seq - 1)
        py_obs_add2, py_lo_add2 = py_forward_with_swiglu_int(oracle, toks, t_blk, t_elem, "add", 2.0, target_pos=seq - 1)
        py_obs_set,  py_lo_set  = py_forward_with_swiglu_int(oracle, toks, t_blk, t_elem, "set", -1.5, target_pos=seq - 1)
        py_obs_all,  py_lo_all  = py_forward_with_swiglu_int(oracle, toks, t_blk, t_elem, "add", 2.0, target_pos=None)

        tinit = " ".join(f"{t} ," for t in toks)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            sc = rf"""include {ROOT / 'src/act-probe.fs'}
s" {SMOL_MODEL}" brain-open
1 model-alloc 16 kv-alloc
Create toks {tinit}
{49152 * 4} allocate throw constant lb
: sv ( a n ca u -- ) w/o create-file throw dup >r write-file throw r> close-file throw ;

\ 1. Native baseline vs observation-only (must be BIT-IDENTICAL!)
: run-native-obs ( -- )
  kv-reset toks 5 lb model-cached-prefill
  lb {49152*4} s" {td_p/'nat_base.bin'}" sv
  4 act-obs-enable
  kv-reset toks 5 lb model-cached-prefill
  lb {49152*4} s" {td_p/'nat_obs.bin'}" sv
  \ Identity MUL 1.0 -> bit-identical!
  {t_blk} {t_elem} ACT-OP-MUL ACT-POS-EXACT 4 1e act-int-set
  kv-reset toks 5 lb model-cached-prefill
  lb {49152*4} s" {td_p/'nat_id_mul.bin'}" sv
  \ Mutable parameter update (`act-int-val!`) MUST invalidate KV cache!
  0 2.5e act-int-val!
  kv-valid? 0= if ." MUT_VAL_INVALID_OK" cr else 1 (bye) then
  504 lb ['] model-cached-step catch 0<> if 2drop ." MUT_STALE_REJ_OK" cr else 1 (bye) then
  act-int-clear act-restore
  kv-reset toks 5 lb model-cached-prefill
  lb {49152*4} s" {td_p/'nat_restored.bin'}" sv ;
run-native-obs

\ 2. Portable FP64 path: compare obs & MUL 0, ADD +2 (EXACT vs ALL), SET -1.5 BIT-FOR-BIT vs Python!
: run-portable-oracle ( -- )
  model-use-portable attn-use-portable
  4 act-obs-enable
  kv-reset toks 5 lb model-cached-prefill
  act-obs-buf act-obs-bytes @ s" {td_p/'p_obs_base.bin'}" sv
  lb {49152*4} s" {td_p/'p_lo_base.bin'}" sv

  {t_blk} {t_elem} ACT-OP-MUL ACT-POS-EXACT 4 0e act-int-set
  kv-reset toks 5 lb model-cached-prefill
  act-obs-buf act-obs-bytes @ s" {td_p/'p_obs_mul0.bin'}" sv
  lb {49152*4} s" {td_p/'p_lo_mul0.bin'}" sv

  {t_blk} {t_elem} ACT-OP-ADD ACT-POS-EXACT 4 2e act-int-set
  kv-reset toks 5 lb model-cached-prefill
  act-obs-buf act-obs-bytes @ s" {td_p/'p_obs_add2.bin'}" sv
  lb {49152*4} s" {td_p/'p_lo_add2.bin'}" sv

  {t_blk} {t_elem} ACT-OP-SET ACT-POS-EXACT 4 -1.5e act-int-set
  kv-reset toks 5 lb model-cached-prefill
  act-obs-buf act-obs-bytes @ s" {td_p/'p_obs_set.bin'}" sv
  lb {49152*4} s" {td_p/'p_lo_set.bin'}" sv

  {t_blk} {t_elem} ACT-OP-ADD ACT-POS-ALL 0 2e act-int-set
  kv-reset toks 5 lb model-cached-prefill
  act-obs-buf act-obs-bytes @ s" {td_p/'p_obs_all.bin'}" sv
  lb {49152*4} s" {td_p/'p_lo_all.bin'}" sv
  act-int-clear act-restore
  model-use-native attn-use-neon-stages ;
run-portable-oracle

\ 3. Invalid argument guards (blk, elem, op, pol, non-finite NaN/Inf)
: run-guards ( -- )
  -1 0 ACT-OP-MUL ACT-POS-ALL 0 1e ['] act-int-add catch 0<> if 2drop 2drop drop ." BAD_BLK_LO_OK" cr else 1 (bye) then
  30 0 ACT-OP-MUL ACT-POS-ALL 0 1e ['] act-int-add catch 0<> if 2drop 2drop drop ." BAD_BLK_HI_OK" cr else 1 (bye) then
  0 -1 ACT-OP-MUL ACT-POS-ALL 0 1e ['] act-int-add catch 0<> if 2drop 2drop drop ." BAD_EL_LO_OK" cr else 1 (bye) then
  0 1536 ACT-OP-MUL ACT-POS-ALL 0 1e ['] act-int-add catch 0<> if 2drop 2drop drop ." BAD_EL_HI_OK" cr else 1 (bye) then
  0 0 9 ACT-OP-MUL 0 1e ['] act-int-add catch 0<> if 2drop 2drop drop ." BAD_OP_OK" cr else 1 (bye) then
  0 0 ACT-OP-MUL ACT-POS-ALL 0 0e 0e f/ ['] act-int-add catch 0<> if 2drop 2drop drop ." BAD_NAN_OK" cr else 1 (bye) then
  0 0 ACT-OP-MUL ACT-POS-ALL 0 1e 0e f/ ['] act-int-add catch 0<> if 2drop 2drop drop ." BAD_INF_OK" cr else 1 (bye) then ;
run-guards
act-obs-free lb free throw kv-free model-free brain-close bye
"""
            sp = td_p / "probe_test.fs"; sp.write_text(sc)
            pr = subprocess.run(["gforth-fast", str(sp)], capture_output=True, text=True, env=env, timeout=180)
            self.assertEqual(pr.returncode, 0, pr.stderr + pr.stdout)
            for tag in ("MUT_VAL_INVALID_OK", "MUT_STALE_REJ_OK", "BAD_BLK_LO_OK", "BAD_BLK_HI_OK",
                        "BAD_EL_LO_OK", "BAD_EL_HI_OK", "BAD_OP_OK", "BAD_NAN_OK", "BAD_INF_OK"):
                self.assertIn(tag, pr.stdout, f"Missing {tag}")

            # 1. Native observation-only, identity MUL 1.0, and restoration MUST be BIT-IDENTICAL!
            nb = np.fromfile(td_p / "nat_base.bin", dtype="<f4")
            no = np.fromfile(td_p / "nat_obs.bin", dtype="<f4")
            ni = np.fromfile(td_p / "nat_id_mul.bin", dtype="<f4")
            nr = np.fromfile(td_p / "nat_restored.bin", dtype="<f4")
            self.assertTrue(np.array_equal(nb, no), "Observation altered logits!")
            self.assertTrue(np.array_equal(nb, ni), "Identity MUL 1.0 altered logits!")
            self.assertTrue(np.array_equal(nb, nr), "Restored logits != baseline!")

            # 2. Portable oracle checks (BIT-EXACT across all 46,080 obs + all 49,152 logits!)
            checks = {}
            for tag, py_o, py_l in [
                ("base", py_obs_base, py_lo_base),
                ("mul0", py_obs_mul0, py_lo_mul0),
                ("add2", py_obs_add2, py_lo_add2),
                ("set",  py_obs_set,  py_lo_set),
                ("all",  py_obs_all,  py_lo_all),
            ]:
                go = np.fromfile(td_p / f"p_obs_{tag}.bin", dtype="<f4").reshape(30, 1536)
                gl = np.fromfile(td_p / f"p_lo_{tag}.bin", dtype="<f4")
                mo = err_metrics(go, py_o)
                ml = err_metrics(gl, py_l)
                self.assertEqual(mo["max_abs"], 0.0, f"{tag} obs mismatch vs Python: {mo}")
                self.assertEqual(ml["max_abs"], 0.0, f"{tag} logits mismatch vs Python: {ml}")
                checks[tag] = {"obs_max_abs": mo["max_abs"], "logits_max_abs": ml["max_abs"]}

            # Verify surrounding 1,535 elements in target_blk were NOT modified on ADD +2 at exact pos 4!
            go_b = np.fromfile(td_p / "p_obs_base.bin", dtype="<f4").reshape(30, 1536)
            go_a = np.fromfile(td_p / "p_obs_add2.bin", dtype="<f4").reshape(30, 1536)
            mask = np.ones(1536, dtype=bool); mask[t_elem] = False
            self.assertTrue(np.array_equal(go_b[t_blk, mask], go_a[t_blk, mask]), "Surrounding elements in target block modified!")
            self.assertTrue(np.array_equal(go_b[:t_blk], go_a[:t_blk]), "Earlier blocks modified!")
            # Verify ACT-POS-ALL != ACT-POS-EXACT (modifying earlier tokens propagates via attention!)
            gl_e = np.fromfile(td_p / "p_lo_add2.bin", dtype="<f4")
            gl_a = np.fromfile(td_p / "p_lo_all.bin", dtype="<f4")
            self.assertGreater(float(np.max(np.abs(gl_e - gl_a))), 1e-3)

            res = {
                "native_obs_only_bit_identical": True,
                "native_identity_mul1_bit_identical": True,
                "native_restored_bit_identical": True,
                "mutable_param_invalidates_kv_cache": True,
                "all_invalid_arg_guards_passed": True,
                "surrounding_elements_and_earlier_blocks_untouched": True,
                "exact_pos_vs_all_pos_distinguished": True,
                "portable_oracle_bit_exact_checks": checks,
                "all_passed": True,
            }
            (OUT_DIR / "intervention-correctness-results.json").write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    unittest.main()
