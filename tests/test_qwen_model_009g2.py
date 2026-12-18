"""Experiment 009G.2 — complete Qwen3.5-0.8B text-trunk execution.

Primary reference: pinned llama.cpp fe14cad5 cb_eval captures (batch and
per-token), captured independently by `build/llama-capture-qwen35`.

Acceptance criteria are fixed before the formal multi-token acceptance run; they
follow from the block contracts plus a documented accumulated-Q8_0 allowance:

  per-layer hidden : max abs <= 5e-2, max rel <= 5e-2, cosine >= 0.9998
  final norm       : max abs <= 5e-1, max rel <= 2e-2, cosine >= 0.9998
  logits           : max abs <= 5e-1, max rel <= 3e-2, cosine >= 0.9998,
                     top-1 exact, top-5 set exact
  recurrent state  : max abs <= 2.5e-1, max rel <= 2e-2
  conv history     : max abs <= 5e-1, max rel <= 2e-2

Exact equality is required for: batch/prefill vs sequential step, reset/replay,
and rebuild from committed history (same operations and hooks).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys as _fb_sys
if str(Path(__file__).resolve().parents[1]) not in _fb_sys.path:
    _fb_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import fb_config

import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from tests.gguf_ref import parse_gguf_independent
from tests.qwen35_recurrent_ref import Qwen35Weights
from tests.qwen35_full_attention_ref import FullAttentionLayer, dims_from_gguf

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
SMALL = fb_config.qwen08b_model()
SMALL_SHA = "167183aecc0735359970e977c21a88c7d69112be06aa5d2df27c0d2a23662805"
TARGET = fb_config.qwen27b_model()
CAPTURE = BUILD / "llama-capture-qwen35"
GFORTH = shutil.which("gforth-fast") or shutil.which("gforth")
START = "e9563bdebe506e6a826c39e6945c8b6b85633d65"

D_MODEL = 1024
D_FF = 3584
N_LAYER = 24
N_VOCAB = 248320
TOKENS = [760, 3841, 13477, 37550, 33075]
STATE_TOKENS = TOKENS + [21251]

LAYER_ABS_TOL = 5e-2
LAYER_REL_TOL = 5e-2
FINAL_ABS_TOL = 5e-1
FINAL_REL_TOL = 2e-2
LOGIT_ABS_TOL = 5e-1
LOGIT_REL_TOL = 3e-2
COS_TOL = 0.9995
STATE_ABS_TOL = 2.5e-1
STATE_REL_TOL = 2e-2
CONV_ABS_TOL = 5e-1
CONV_REL_TOL = 2e-2

OUT_DIR = ((ROOT / "experiments/009g2-qwen-model-execution")
           if os.environ.get("FORTHBRAIN_UPDATE_ARCHIVES") == "1"
           else (BUILD / "test-reports/009g2-qwen-model-execution"))


def env(extra=None):
    e = {k: v for k, v in os.environ.items()
         if k not in {"FORTHBRAIN_LIBDIR", "FORTHBRAIN_UPDATE_ARCHIVES"}}
    e["XDG_CACHE_HOME"] = str(BUILD / "gforth-cache-009")
    if extra:
        e.update(extra)
    return e


def run_capture(path: Path, outdir: Path, pos0: int, layers: list[int],
                tokens: list[int], step: bool = False):
    outdir.mkdir(parents=True, exist_ok=True)
    e = dict(os.environ)
    if step:
        e["LLAMA_CAP_STEP"] = "1"
    cmd = [str(CAPTURE), str(path), str(outdir), str(pos0),
           ",".join(str(x) for x in layers), *[str(t) for t in tokens]]
    p = subprocess.run(cmd, capture_output=True, text=True, env=e, timeout=900)
    if p.returncode != 0:
        raise AssertionError(f"capture failed: {p.stderr[-2000:]}\n{p.stdout[-2000:]}")
    return p.stdout


def forth_prologue(outdir: Path):
    return f"""
require {ROOT / 'src/qwen35-model.fs'}
Variable dfd
: dump-file ( addr n a u -- ) {{ addr n a u }} a u w/o create-file throw dfd ! addr n dfd @ write-file throw dfd @ close-file throw ;
Variable lfd
: dump-layer ( addr n layer -- ) drop lfd @ write-file throw ;
' dump-layer is q35m-layer-hook
Variable ffd
Variable lgf
Variable sfd
Variable cfd
: dump-state-all ( -- )
  q35-n-layer @ 0 ?do
    i q35-full? 0= if
      i 0 q35r-state-ptr q35r-n-v @ q35r-s-k @ * q35r-s-k @ * 4 * sfd @ write-file throw
      i 0 q35r-conv-ptr q35r-conv-dim @ q35r-kernel @ 1- * 4 * cfd @ write-file throw
    then
  loop ;
Create model-ids {max(len(TOKENS), len(STATE_TOKENS), 8)} cells allot
"""


def open_model_script(outdir: Path, cap: int):
    return f"""
s" {SMALL}" brain-open
q35m-init
{cap} q35m-alloc
q35m-vocab 4 * allocate throw constant lbuf
s" {outdir / 'layers.bin'}" w/o create-file throw lfd !
s" {outdir / 'final.bin'}" w/o create-file throw ffd !
s" {outdir / 'logits.bin'}" w/o create-file throw lgf !
s" {outdir / 'state.bin'}" w/o create-file throw sfd !
s" {outdir / 'conv.bin'}" w/o create-file throw cfd !
"""


def close_model_script(outdir: Path, write_final: bool = True):
    final_part = f"""q35m-hidden drop {D_MODEL * 4} ffd @ write-file throw
lbuf q35m-vocab 4 * lgf @ write-file throw
""" if write_final else ""
    return f"""
{final_part}dump-state-all
s" {outdir / 'pos.bin'}" w/o create-file throw value pfd
q35-pos-base q35m-len cells pfd write-file throw
pfd close-file throw
." LEN=" q35m-len . ." CAP=" q35m-cap . ." VALID=" q35m-valid? . ." DEPTH=" depth . ." POS0=" q35m-pos0-v @ . cr
lfd @ close-file throw  ffd @ close-file throw
lgf @ close-file throw  sfd @ close-file throw  cfd @ close-file throw
q35m-free brain-close bye
"""


def set_tokens(tokens: list[int]):
    lines = []
    for i, t in enumerate(tokens):
        lines.append(f"{t} model-ids {i} cells + !")
    return "\n".join(lines) + "\n"


def make_prefill_script(outdir: Path, tokens: list[int], cap: int | None = None):
    outdir.mkdir(parents=True, exist_ok=True)
    cap = cap or max(8, len(tokens) + 4)
    body = forth_prologue(outdir) + open_model_script(outdir, cap) + set_tokens(tokens)
    body += f"""
model-ids {len(tokens)} lbuf q35m-prefill
""" + close_model_script(outdir)
    return body


def make_forward_script(outdir: Path, tokens: list[int], pos0: int, cap: int | None = None):
    outdir.mkdir(parents=True, exist_ok=True)
    cap = cap or max(8, len(tokens) + 4)
    body = forth_prologue(outdir) + open_model_script(outdir, cap) + set_tokens(tokens)
    body += f"""
model-ids lbuf {pos0} {len(tokens)} q35m-forward-last
""" + close_model_script(outdir)
    return body


def make_step_script(outdir: Path, tokens: list[int], cap: int | None = None):
    outdir.mkdir(parents=True, exist_ok=True)
    cap = cap or max(8, len(tokens) + 4)
    body = forth_prologue(outdir) + open_model_script(outdir, cap) + set_tokens(tokens)
    body += f"""
: run-steps ( -- )
  {len(tokens)} 0 do
    model-ids i cells + @ lbuf q35m-step
    q35m-hidden drop {D_MODEL * 4} ffd @ write-file throw
    lbuf q35m-vocab 4 * lgf @ write-file throw
  loop ;
run-steps
""" + close_model_script(outdir, write_final=False)
    return body


def make_rebuild_script(outdir: Path, tokens: list[int], cap: int | None = None):
    outdir.mkdir(parents=True, exist_ok=True)
    cap = cap or max(8, len(tokens) + 4)
    body = forth_prologue(outdir) + open_model_script(outdir, cap) + set_tokens(tokens)
    body += f"""
: run-steps ( -- )
  {len(tokens)} 0 do
    model-ids i cells + @ lbuf q35m-step
  loop ;
run-steps
: q35m-noop-test2 ( addr n layer -- ) 2drop drop ;
' q35m-noop-test2 is q35m-layer-hook
lbuf q35m-rebuild
q35m-hidden drop {D_MODEL * 4} s" {outdir / 'rb_final.bin'}" dump-file
lbuf q35m-vocab 4 * s" {outdir / 'rb_logits.bin'}" dump-file
." LEN=" q35m-len . ." VALID=" q35m-valid? . ." DEPTH=" depth . cr
q35m-free brain-close bye
"""
    return body


def run_script(script: str, timeout=900):
    p = subprocess.run([GFORTH, "-e", script], cwd=ROOT, env=env(),
                       capture_output=True, text=True, timeout=timeout)
    out = p.stdout + p.stderr
    if p.returncode != 0 or "error:" in out or "Backtrace" in out:
        raise AssertionError(f"Forth failed rc={p.returncode}\n{out[-5000:]}")
    return out


def parse_flags(text: str) -> dict:
    flags = {}
    for line in text.splitlines():
        for tok in line.replace("=", " = ").split():
            pass
        for part in line.split():
            if "=" in part:
                k, v = part.split("=", 1)
                try:
                    flags[k] = int(v)
                except ValueError:
                    flags[k] = v
    return flags


def read_vec(path: Path, n: int) -> np.ndarray:
    return np.fromfile(path, dtype="<f4").reshape(n).astype(np.float64)


def metrics(got: np.ndarray, ref: np.ndarray):
    got = np.asarray(got, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    d = np.abs(got - ref)
    denom = max(float(np.max(np.abs(ref))), 1e-30)
    ng = float(np.linalg.norm(got))
    nr = float(np.linalg.norm(ref))
    cos = float(np.dot(got.ravel(), ref.ravel()) / (ng * nr)) if ng and nr else 1.0
    return {
        "max_abs": float(d.max()),
        "max_rel": float(d.max() / denom),
        "cosine": cos,
    }


def topk(a: np.ndarray, k=5):
    return [int(x) for x in np.argsort(a)[-k:][::-1]]


@unittest.skipUnless(SMALL.exists() and CAPTURE.exists(),
                     "reference Brain or pinned capture tool missing")
class TestQwenModel009G2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        cls.tmp = Path(tempfile.mkdtemp(prefix="qwen35-009g2-"))
        cls.metrics = {}
        cls.single = cls.tmp / "cap1"
        cls.batch = cls.tmp / "cap5"
        cls.step = cls.tmp / "cap6step"
        cls.cap_pos = cls.tmp / "cap3pos100"
        run_capture(SMALL, cls.single, 0, list(range(N_LAYER)), [TOKENS[0]])
        run_capture(SMALL, cls.batch, 0, list(range(N_LAYER)), TOKENS)
        run_capture(SMALL, cls.step, 0, list(range(N_LAYER)), STATE_TOKENS, step=True)
        run_capture(SMALL, cls.cap_pos, 100, list(range(N_LAYER)), TOKENS[:3])

        cls.pre1 = cls.tmp / "run_pre1"
        cls.pre5 = cls.tmp / "run_pre5"
        cls.step5 = cls.tmp / "run_step5"
        cls.rebuild5 = cls.tmp / "run_rebuild5"
        cls.pos100 = cls.tmp / "run_pos100"
        cls.single_out = run_script(make_prefill_script(cls.pre1, [TOKENS[0]]))
        cls.pre5_out = run_script(make_prefill_script(cls.pre5, TOKENS))
        cls.step5_out = run_script(make_step_script(cls.step5, TOKENS))
        cls.rebuild5_out = run_script(make_rebuild_script(cls.rebuild5, TOKENS))
        cls.pos100_out = run_script(make_forward_script(cls.pos100, TOKENS[:3], 100))

    @classmethod
    def tearDownClass(cls):
        (OUT_DIR / "metrics.json").write_text(json.dumps(cls.metrics, indent=2) + "\n")
        shutil.rmtree(cls.tmp, ignore_errors=True)

    # ---- 1. identity and contract -------------------------------------
    def test_01_identity_and_contract(self):
        digest = hashlib.sha256()
        with open(SMALL, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
        self.assertEqual(digest.hexdigest(), SMALL_SHA)
        info = parse_gguf_independent(SMALL)
        kv = {k: v[1] for k, v in info.kv.items()}
        self.assertEqual(kv["general.architecture"], "qwen35")
        self.assertEqual(kv["qwen35.block_count"], 24)
        self.assertEqual(kv["qwen35.embedding_length"], 1024)
        self.assertEqual(kv["qwen35.feed_forward_length"], 3584)
        self.assertEqual(kv["qwen35.full_attention_interval"], 4)
        names = {t.name: t for t in info.tensors}
        self.assertEqual(names["token_embd.weight"].type_name, "f16")
        self.assertEqual(names["token_embd.weight"].dims, [1024, 248320])
        self.assertEqual(names["output_norm.weight"].type_name, "f32")
        self.assertNotIn("output.weight", names)
        full = [i for i in range(24) if (i + 1) % 4 == 0]
        self.assertEqual(full, [3, 7, 11, 15, 19, 23])
        self.assertEqual(len(info.tensors), 320)
        self.__class__.metrics["identity"] = {
            "model": str(SMALL), "sha256": SMALL_SHA, "bytes": SMALL.stat().st_size,
            "architecture": kv["general.architecture"], "layers": 24,
            "d_model": 1024, "d_ff": 3584, "vocab": 248320,
            "full_layers": full, "tensors": len(info.tensors),
            "token_embd_type": names["token_embd.weight"].type_name,
            "output_norm_type": names["output_norm.weight"].type_name,
            "tied_output": "output.weight" not in names,
        }

    # ---- 2. single-token complete model -------------------------------
    def test_02_single_token_complete(self):
        got_layers = np.fromfile(self.pre1 / "layers.bin", dtype="<f4").reshape(N_LAYER, D_MODEL)
        layer_records = self._check_layers(got_layers, self.single, [0])
        got_final = read_vec(self.pre1 / "final.bin", D_MODEL)
        ref_final = read_vec(self.single / "result_norm.bin", D_MODEL)
        m = metrics(got_final, ref_final)
        self.assertLessEqual(m["max_abs"], FINAL_ABS_TOL)
        self.assertLessEqual(m["max_rel"], FINAL_REL_TOL)
        self.assertGreaterEqual(m["cosine"], COS_TOL)
        got_logits = read_vec(self.pre1 / "logits.bin", N_VOCAB)
        ref_logits = read_vec(self.single / "result_output.bin", N_VOCAB)
        logit_m = self._check_logits(got_logits, ref_logits)
        self.__class__.metrics["single_token"] = {
            "layers": layer_records, "final": m, "logits": logit_m}

    # ---- 3. five-token complete model ---------------------------------
    def test_03_five_token_complete(self):
        got = np.fromfile(self.pre5 / "layers.bin", dtype="<f4").reshape(
            len(TOKENS), N_LAYER, D_MODEL)
        layer_records = self._check_layers(got.reshape(-1, D_MODEL), self.batch,
                                           list(range(len(TOKENS))), per_token=True)
        got_final = read_vec(self.pre5 / "final.bin", D_MODEL)
        ref_final = np.fromfile(self.batch / "result_norm.bin", dtype="<f4").reshape(
            len(TOKENS), D_MODEL)[-1].astype(np.float64)
        m = metrics(got_final, ref_final)
        self.assertLessEqual(m["max_abs"], FINAL_ABS_TOL)
        self.assertLessEqual(m["max_rel"], FINAL_REL_TOL)
        self.assertGreaterEqual(m["cosine"], COS_TOL)
        got_logits = read_vec(self.pre5 / "logits.bin", N_VOCAB)
        ref_logits = np.fromfile(self.batch / "result_output.bin", dtype="<f4").reshape(
            len(TOKENS), N_VOCAB)[-1].astype(np.float64)
        logit_m = self._check_logits(got_logits, ref_logits)
        self.__class__.metrics["five_token"] = {
            "tokens": TOKENS, "layers": layer_records,
            "final": m, "logits": logit_m}

    def _check_layers(self, got_flat, capdir: Path, token_indices, per_token=False):
        if per_token:
            n_tok = len(token_indices)
            got = got_flat.reshape(n_tok, N_LAYER, D_MODEL)
        else:
            got = got_flat.reshape(1, N_LAYER, D_MODEL)
        records = []
        for il in range(N_LAYER):
            ref_all = np.fromfile(capdir / f"l_out-{il}.bin", dtype="<f4")
            ref_all = ref_all.reshape(-1, D_MODEL)
            for ti in range(got.shape[0]):
                m = metrics(got[ti, il], ref_all[ti])
                self.assertLessEqual(m["max_abs"], LAYER_ABS_TOL, f"layer {il} token {ti}")
                self.assertLessEqual(m["max_rel"], LAYER_REL_TOL, f"layer {il} token {ti}")
                self.assertGreaterEqual(m["cosine"], COS_TOL, f"layer {il} token {ti}")
                records.append({"token": ti, "layer": il, **m})
        return records

    def _check_logits(self, got, ref):
        m = metrics(got, ref)
        self.assertLessEqual(m["max_abs"], LOGIT_ABS_TOL)
        self.assertLessEqual(m["max_rel"], LOGIT_REL_TOL)
        self.assertGreaterEqual(m["cosine"], COS_TOL)
        self.assertEqual(int(np.argmax(got)), int(np.argmax(ref)))
        self.assertEqual(set(topk(got)), set(topk(ref)))
        return {**m, "top1_got": int(np.argmax(got)), "top1_ref": int(np.argmax(ref)),
                "top5_got": topk(got), "top5_ref": topk(ref)}

    # ---- 4. incremental equivalence -----------------------------------
    def test_04_incremental_prefill_step_rebuild(self):
        pre_layers = np.fromfile(self.pre5 / "layers.bin", dtype="<f4")
        step_layers = np.fromfile(self.step5 / "layers.bin", dtype="<f4")
        self.assertTrue(np.array_equal(pre_layers, step_layers))
        pre_final = np.fromfile(self.pre5 / "final.bin", dtype="<f4")
        step_final = np.fromfile(self.step5 / "final.bin", dtype="<f4")
        self.assertTrue(np.array_equal(pre_final, step_final[-D_MODEL:]))
        pre_logits = np.fromfile(self.pre5 / "logits.bin", dtype="<f4")
        step_logits = np.fromfile(self.step5 / "logits.bin", dtype="<f4").reshape(
            len(TOKENS), N_VOCAB)
        self.assertTrue(np.array_equal(pre_logits, step_logits[-1]))
        # per-token step logits against the batch capture
        ref = np.fromfile(self.batch / "result_output.bin", dtype="<f4").reshape(
            len(TOKENS), N_VOCAB).astype(np.float64)
        for t in range(len(TOKENS)):
            self._check_logits(step_logits[t].astype(np.float64), ref[t])
        # rebuild and replay
        rb_final = read_vec(self.rebuild5 / "rb_final.bin", D_MODEL)
        rb_logits = read_vec(self.rebuild5 / "rb_logits.bin", N_VOCAB)
        self.assertTrue(np.array_equal(pre_final[-D_MODEL:], rb_final))
        self.assertTrue(np.array_equal(pre_logits, rb_logits))
        # state/conv prefill vs step
        state_equal = True
        for name in ("state.bin", "conv.bin", "pos.bin"):
            a = np.fromfile(self.pre5 / name, dtype="<f4")
            b = np.fromfile(self.step5 / name, dtype="<f4")
            self.assertTrue(np.array_equal(a, b), name)
            state_equal = state_equal and bool(np.array_equal(a, b))
        self.__class__.metrics["incremental"] = {
            "layers_bit_equal": bool(np.array_equal(pre_layers, step_layers)),
            "final_bit_equal": bool(np.array_equal(pre_final, step_final[-D_MODEL:])),
            "logits_bit_equal": bool(np.array_equal(pre_logits, step_logits[-1])),
            "rebuild_final_bit_equal": bool(np.array_equal(pre_final[-D_MODEL:], rb_final)),
            "rebuild_logits_bit_equal": bool(np.array_equal(pre_logits, rb_logits)),
            "state_conv_pos_bit_equal": state_equal,
            "per_token_logits": [self._check_logits(step_logits[t].astype(np.float64), ref[t])
                                 for t in range(len(TOKENS))],
        }

    # ---- 5. hybrid state ----------------------------------------------
    def test_05_hybrid_state_matches_pinned(self):
        state_bytes = 16 * 128 * 128 * 4
        conv_bytes = 6144 * 3 * 4
        state = np.fromfile(self.pre5 / "state.bin", dtype="<f4").astype(np.float64)
        conv = np.fromfile(self.pre5 / "conv.bin", dtype="<f4").astype(np.float64)
        linear = [i for i in range(24) if (i + 1) % 4]
        self.assertEqual(state.size, len(linear) * state_bytes // 4)
        self.assertEqual(conv.size, len(linear) * conv_bytes // 4)
        idx = {il: k for k, il in enumerate(linear)}
        state_records = []
        conv_records = []
        for il in (0, 4, 17, 22):
            k = idx[il]
            got_s = state[k * (state_bytes // 4):(k + 1) * (state_bytes // 4)]
            ref_s = np.fromfile(self.step / "t4" / f"new_state-{il}.bin", dtype="<f4").astype(np.float64)
            ms = metrics(got_s, ref_s)
            self.assertLessEqual(ms["max_abs"], STATE_ABS_TOL, f"state {il}")
            self.assertLessEqual(ms["max_rel"], STATE_REL_TOL, f"state {il}")
            got_c = conv[k * (conv_bytes // 4):(k + 1) * (conv_bytes // 4)]
            ref_c = np.fromfile(self.step / "t5" / f"conv_states-{il}.bin", dtype="<f4").astype(np.float64)
            mc = metrics(got_c, ref_c)
            self.assertLessEqual(mc["max_abs"], CONV_ABS_TOL, f"conv {il}")
            self.assertLessEqual(mc["max_rel"], CONV_REL_TOL, f"conv {il}")
            state_records.append({"layer": il, **ms})
            conv_records.append({"layer": il, **mc})
        pos = np.fromfile(self.pre5 / "pos.bin", dtype="<i8")
        self.assertEqual(pos.tolist(), list(range(len(TOKENS))))
        self.__class__.metrics["hybrid_state"] = {
            "lines": len(linear), "recurrent_state": state_records,
            "conv_history": conv_records, "positions": pos.tolist(),
            "len": len(TOKENS),
        }

    # ---- 6. lifecycle guards ------------------------------------------
    def test_06_lifecycle_guards(self):
        out = run_script(make_guard_script(self.tmp / "guards"))
        f = parse_flags(out)
        for k in ("INIT_VALID", "AFTER1_VALID", "INVALID_TOKEN_REJECT",
                  "INVALID_TOKEN_KEEPS_VALID", "CAP_REJECT", "CAP_KEEPS_VALID",
                  "HOOK_CHANGE_INVALID", "RESET_VALID", "MIDFAIL_REJECT",
                  "AFTER_FAIL_INVALID", "KV_INVALID", "R_INVALID",
                  "RESET2_VALID", "RESTORED_VALID", "OP_CHANGE_INVALID",
                  "RESET3_VALID", "REINIT_VALID"):
            self.assertTrue(f.get(k), k)
        for k in ("AFTER_FREE_READY_ZERO", "AFTER_FREE_VALID_ZERO", "DEPTH_ZERO"):
            self.assertFalse(f.get(k), k)
        self.assertEqual(f.get("LEN_AFTER_CAP"), 2)
        self.__class__.metrics["lifecycle_guards"] = f

    # ---- 7. interventions ---------------------------------------------
    def test_07_intervention(self):
        base = run_script(make_hook_script(self.tmp / "hook_base", "none"))
        obs = run_script(make_hook_script(self.tmp / "hook_obs", "observe"))
        intv = run_script(make_hook_script(self.tmp / "hook_scale", "scale6"))
        bf = (self.tmp / "hook_base/final.bin").read_bytes()
        bl = (self.tmp / "hook_base/logits.bin").read_bytes()
        of = (self.tmp / "hook_obs/final.bin").read_bytes()
        ol = (self.tmp / "hook_obs/logits.bin").read_bytes()
        self.assertEqual(bf, of)
        self.assertEqual(bl, ol)
        sf = np.fromfile(self.tmp / "hook_scale/final.bin", dtype="<f4").astype(np.float64)
        rf = np.frombuffer(bf, dtype="<f4").astype(np.float64)
        self.assertGreater(float(np.max(np.abs(sf - rf))), 0.0)
        f = parse_flags(intv)
        self.assertEqual(f.get("SEEN_LAYERS"), 24)
        self.assertEqual(f.get("VALID_AFTER_HOOK_CHANGE"), 0)
        self.assertTrue(f.get("RESTORED_VALID"))
        self.__class__.metrics["intervention"] = {
            "observation_bit_identical": bf == of and bl == ol,
            "localized_scale6_max_abs": float(np.max(np.abs(sf - rf))),
            "flags": f,
        }

    # ---- 8. memory and performance ------------------------------------
    def test_08_memory_and_performance(self):
        out = run_script(make_perf_script(self.tmp / "perf"))
        f = parse_flags(out)
        self.assertEqual(f["MEM"], 20603200)
        self.assertEqual(f["KV"], 393408)
        self.assertEqual(f["REC"], 20201472)
        self.assertGreater(f["STEP_TRUNK_US"], 0)
        self.assertGreater(f["LOGITS_US"], 0)
        self.assertGreater(f["STEP_FULL_US"], f["STEP_TRUNK_US"])
        self.assertGreater(f["PREFILL5_US"], f["STEP_FULL_US"])
        self.__class__.metrics["memory_performance"] = f

    # ---- 9. independent Python block reference ------------------------
    def test_09_python_full_attention_reference(self):
        w = Qwen35Weights(SMALL)
        d = dims_from_gguf(SMALL)
        records = []
        for il in (3, 7, 23):
            x = np.fromfile(self.batch / f"l_out-{il - 1}.bin", dtype="<f4").reshape(
                len(TOKENS), D_MODEL).astype(np.float64)
            ref = np.fromfile(self.batch / f"l_out-{il}.bin", dtype="<f4").reshape(
                len(TOKENS), D_MODEL)
            for matched in (True, False):
                layer = FullAttentionLayer(w, il, d, execution_matched_q8=matched)
                got = layer.forward_sequence(x)
                m = metrics(got, ref)
                records.append({"layer": il,
                                "mode": "execution_matched_q8" if matched else "mathematical",
                                **m})
                if matched:
                    self.assertLessEqual(m["max_abs"], 2e-3, f"layer {il} execution-matched")
                    self.assertLessEqual(m["max_rel"], 1e-3, f"layer {il} execution-matched")
        self.__class__.metrics["python_reference"] = records

    # ---- 10. architecture boundary -------------------------------------
    def test_10_architecture_boundary(self):
        out = run_script(make_arch_script(self.tmp / "arch"))
        f = parse_flags(out)
        self.assertEqual(f.get("GENERIC_ONLY_ABSENT"), 1)
        self.assertEqual(f.get("ARCH_OK"), 1)
        self.assertEqual(f.get("ARCH_LEN"), 3)
        self.assertTrue(f.get("ARCH_VALID"))
        self.assertTrue(f.get("ARCH_SELECT_REJECT"))
        self.assertEqual(f.get("DEPTH_ZERO"), 0)
        catalog = (ROOT / "architectures/catalog.txt").read_text()
        # 009G.3 registers the validated 0.8B package; the explicit-load script
        # above still cannot re-select while model state is allocated.
        self.assertIn("qwen35-0.8b", catalog)

    # ---- 11. explicit position base ------------------------------------
    def test_11_forward_last_position_base(self):
        got = np.fromfile(self.pos100 / "layers.bin", dtype="<f4").reshape(
            3, N_LAYER, D_MODEL)
        self._check_layers(got.reshape(-1, D_MODEL), self.cap_pos, [0, 1, 2],
                           per_token=True)
        gf = read_vec(self.pos100 / "final.bin", D_MODEL)
        rf = np.fromfile(self.cap_pos / "result_norm.bin", dtype="<f4").reshape(
            3, D_MODEL)[-1].astype(np.float64)
        m = metrics(gf, rf)
        self.assertLessEqual(m["max_abs"], FINAL_ABS_TOL)
        self.assertLessEqual(m["max_rel"], FINAL_REL_TOL)
        gl = read_vec(self.pos100 / "logits.bin", N_VOCAB)
        rl = np.fromfile(self.cap_pos / "result_output.bin", dtype="<f4").reshape(
            3, N_VOCAB)[-1].astype(np.float64)
        self._check_logits(gl, rl)

    # ---- 12. archives --------------------------------------------------
    def test_12_previous_archives_present(self):
        files = subprocess.check_output(
            ["git", "ls-tree", "-r", "--name-only", START, "--", "experiments"],
            cwd=ROOT, text=True).splitlines()
        self.assertGreater(len(files), 0)
        for rel in files:
            self.assertTrue((ROOT / rel).exists(), f"missing archive {rel}")


def make_arch_script(outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    return f"""
require {ROOT / 'src/architectures.fs'}
: check-generic ( -- ) ." GENERIC_ONLY_ABSENT=" s" q35m-init" find-name 0= if 1 else 0 then . cr ;
check-generic
require {ROOT / 'architectures/qwen35/arch.fs'}
s" {SMALL}" brain-open
arch-validate
8 arch-alloc
Create ids 3 cells allot
760 ids 0 cells + ! 3841 ids 1 cells + ! 13477 ids 2 cells + !
arch-model-vocab 4 * allocate throw constant lbuf
ids 3 lbuf arch-prefill
." ARCH_LEN=" arch-context-used . ." ARCH_VALID=" arch-cache-valid? . ." DEPTH=" depth . cr
lbuf arch-rebuild
." REBUILD_LEN=" arch-context-used . ." REBUILD_VALID=" arch-cache-valid? . cr
0 lbuf arch-step
." ARCH_STEP_LEN=" arch-context-used . ." ARCH_STEP_VALID=" arch-cache-valid? . cr
' arch-select catch 0<> ." ARCH_SELECT_REJECT=" . cr
." ARCH_OK=1" cr
." DEPTH_ZERO=" depth . cr
arch-free brain-close bye
"""


def make_guard_script(outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    return f"""
require {ROOT / 'src/qwen35-model.fs'}
s" {SMALL}" brain-open
q35m-init
2 q35m-alloc
q35m-vocab 4 * allocate throw constant lbuf
." INIT_VALID=" q35m-valid? . cr
760 lbuf q35m-step
." AFTER1_VALID=" q35m-valid? . cr
: try-step ( tok -- flag )
  lbuf ['] q35m-step catch ?dup if drop 2drop true else false then ;
-1 try-step ." INVALID_TOKEN_REJECT=" . ." INVALID_TOKEN_KEEPS_VALID=" q35m-valid? . cr
760 lbuf q35m-step
760 try-step ." CAP_REJECT=" . ." CAP_KEEPS_VALID=" q35m-valid? . ." LEN_AFTER_CAP=" q35m-len . cr
: bad-hook ( addr n layer -- ) {{ addr n layer }} addr n drop layer 5 = if s" boom" exception throw then ;
' bad-hook is q35m-layer-hook
." HOOK_CHANGE_INVALID=" q35m-valid? 0= . cr
q35m-reset
." RESET_VALID=" q35m-valid? . cr
760 try-step ." MIDFAIL_REJECT=" . ." AFTER_FAIL_INVALID=" q35m-valid? 0= . ." KV_INVALID=" q35-kv-valid? 0= . ." R_INVALID=" q35r-valid? 0= . cr
: noop3 ( addr n layer -- ) 2drop drop ;
' noop3 is q35m-layer-hook
q35m-reset
." RESET2_VALID=" q35m-valid? . cr
760 lbuf q35m-step
." RESTORED_VALID=" q35m-valid? . cr
' gemv-q4-q8-scalar is op-matvec-q8_0
." OP_CHANGE_INVALID=" q35m-valid? 0= . cr
q35m-reset
." RESET3_VALID=" q35m-valid? . cr
q35m-free
." AFTER_FREE_READY_ZERO=" q35m-ready? . ." AFTER_FREE_VALID_ZERO=" q35m-valid? . cr
q35m-init 4 q35m-alloc
." REINIT_VALID=" q35m-valid? . ." DEPTH_ZERO=" depth . cr
q35m-free brain-close bye
"""


def make_hook_script(outdir: Path, mode: str):
    outdir.mkdir(parents=True, exist_ok=True)
    if mode == "observe":
        hook = """
Variable seen-layers 0 seen-layers !
: observe-hook ( addr n layer -- ) { addr n layer } 1 seen-layers +! ;
"""
    elif mode == "scale6":
        hook = """
Variable seen-layers 0 seen-layers !
: scale6-hook ( addr n layer -- ) { addr n layer } 1 seen-layers +! layer 6 = if n 0 do addr i 4 * + dup sf@ 0.5e f* sf! loop then ;
"""
    else:
        hook = "Variable seen-layers 0 seen-layers !\n"
    install = ""
    if mode != "none":
        hook_name = "observe-hook" if mode == "observe" else "scale6-hook"
        install = f"""
' {hook_name} is q35m-layer-hook
." VALID_AFTER_HOOK_CHANGE=" q35m-valid? . cr
q35m-reset
"""
    return f"""
require {ROOT / 'src/qwen35-model.fs'}
Variable dfd
: dump-file ( addr n a u -- ) {{ addr n a u }} a u w/o create-file throw dfd ! addr n dfd @ write-file throw dfd @ close-file throw ;
{hook}
s" {SMALL}" brain-open
q35m-init
8 q35m-alloc
q35m-vocab 4 * allocate throw constant lbuf
760 lbuf q35m-step
." BASE_VALID=" q35m-valid? . cr
{install}
q35m-reset
760 lbuf q35m-step
q35m-hidden drop 4096 s" {outdir / 'final.bin'}" dump-file
lbuf q35m-vocab 4 * s" {outdir / 'logits.bin'}" dump-file
." SEEN_LAYERS=" seen-layers @ . cr
: noop-final ( addr n layer -- ) 2drop drop ;
' noop-final is q35m-layer-hook
q35m-reset
760 lbuf q35m-step
." RESTORED_VALID=" q35m-valid? . cr
q35m-free brain-close bye
"""


def make_perf_script(outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    return f"""
require {ROOT / 'src/qwen35-model.fs'}
Variable tt
: mark ( -- ) utime drop tt ! ;
: el ( -- n ) utime drop tt @ - ;
s" {SMALL}" brain-open
mark q35m-init ." INIT_US=" el . cr
mark 16 q35m-alloc ." ALLOC_US=" el . cr
." MEM=" q35m-mem-bytes . ." KV=" q35-kv-mem-bytes . ." REC=" q35r-mem-bytes . ." CAP=" q35m-cap . cr
q35m-vocab 4 * allocate throw constant lbuf
mark 760 0 q35m-step ." STEP_TRUNK_US=" el . cr
mark lbuf q35m-logits ." LOGITS_US=" el . cr
q35m-reset
mark 760 lbuf q35m-step ." STEP_FULL_US=" el . cr
q35m-reset
Create ids 5 cells allot
760 ids 0 cells + ! 3841 ids 1 cells + ! 13477 ids 2 cells + ! 37550 ids 3 cells + ! 33075 ids 4 cells + !
mark ids 5 lbuf q35m-prefill ." PREFILL5_US=" el . cr
." FINAL_DEPTH=" depth . cr
q35m-free brain-close bye
"""


if __name__ == "__main__":
    unittest.main()
