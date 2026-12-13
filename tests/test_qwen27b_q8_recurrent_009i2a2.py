"""Experiment 009I.2A.2 — Q8 recurrent numerical compatibility.

Verifies Q8_0 activation packing equivalence against pinned GGML, compares
binary64 vs GGML-matched FP32 Q8_0 GEMV accumulation on actual Qwen3.8-27B
recurrent weights and activations, reproduces the baseline Layer 30 / 62
failures, evaluates the selectable GGML-matched Q8_0 + RMSNorm contract on
Layers 0, 30, 62 (plus full-attention 3, 31, 63), and verifies persistent
state invalidation and hook preservation.
"""
from __future__ import annotations

import json
import os
import shutil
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
from tests.gguf_ref import parse_gguf_independent  # noqa: E402

TARGET = fb_config.qwen27b_model()
SMALL = fb_config.qwen08b_model()
CAPTURE = ROOT / "build/llama-capture-qwen35"
BLOCK_DRIVER = ROOT / "tests/qwen27b-block-009i2a.fs"
STATE_DRIVER = ROOT / "tests/qwen27b-q8-state-009i2a2.fs"
HARNESS_SRC = (ROOT / "experiments/009i2a2-q8-recurrent-compatibility/tools/q8_probe.c")
GFORTH = shutil.which("gforth-fast") or shutil.which("gforth")
BUILD = ROOT / "build/009i2a2"
CAP = ROOT / "build/009i2a1/cap9"
HARNESS = BUILD / "q8_probe"
WEIGHTS = BUILD / "weights"

TOKENS = [760, 3841, 13477, 37550, 33075, 888, 279, 15217, 5388]
SCORED = 8
LAYERS = [0, 3, 30, 31, 62, 63]


def have_target() -> bool:
    return TARGET.exists() and CAPTURE.exists() and GFORTH is not None


def clean_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("FB_")}
    for key in ("FORTHBRAIN_LIBDIR", "FORTHBRAIN_PORTABLE_CORE",
                "FORTHBRAIN_UPDATE_ARCHIVES"):
        env.pop(key, None)
    env["XDG_CACHE_HOME"] = str(ROOT / "build/gforth-cache-009")
    return env


def ensure_captures_and_inputs() -> None:
    if not (CAP / "t8/l_out-63.bin").exists():
        CAP.mkdir(parents=True, exist_ok=True)
        env = clean_env()
        env["LLAMA_CAP_STEP"] = "1"
        subprocess.run(
            [str(CAPTURE), str(TARGET), str(CAP), "0",
             ",".join(str(l) for l in LAYERS), *[str(t) for t in TOKENS]],
            check=True, capture_output=True, env=env,
        )
    pred_map = {
        0: "model.input_embed",
        3: "l_out-2",
        30: "l_out-29",
        31: "l_out-30",
        62: "l_out-61",
        63: "l_out-62",
    }
    in_dir = ROOT / "build/009i2a1"
    in_dir.mkdir(parents=True, exist_ok=True)
    for layer, pname in pred_map.items():
        p = in_dir / f"in{layer}.f32"
        if not p.exists():
            rows = [np.fromfile(CAP / f"t{t}" / f"{pname}.bin", dtype=np.float32)
                    for t in range(SCORED)]
            np.stack(rows).tofile(p)


def ensure_harness() -> None:
    BUILD.mkdir(parents=True, exist_ok=True)
    if HARNESS.exists():
        return
    inc = ROOT / "build/pinned-ggml-source/ggml/include"
    lib = ROOT / "build/pinned-llama-build/bin"
    proc = subprocess.run(
        ["clang", "-O2", f"-I{inc}", str(HARNESS_SRC),
         f"-L{lib}", "-lggml-cpu", "-lggml-base",
         f"-Wl,-rpath,{lib}", "-o", str(HARNESS)],
        cwd=ROOT, capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise unittest.SkipTest(f"cannot build q8_probe: {proc.stderr[-1000:]}")


def ensure_weights() -> dict[str, tuple[int, int, Path]]:
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    specs = {
        "blk.30.ssm_out.weight": (5120, 6144),
        "blk.30.ffn_down.weight": (5120, 17408),
        "blk.62.ssm_out.weight": (5120, 6144),
        "blk.62.ffn_down.weight": (5120, 17408),
    }
    out = {}
    missing = [k for k in specs if not (WEIGHTS / f"{k}.q8").exists()]
    if missing:
        info = parse_gguf_independent(TARGET)
        by_name = {t.name: t for t in info.tensors}
        with open(TARGET, "rb") as f:
            for name in missing:
                t = by_name[name]
                f.seek(t.file_offset)
                (WEIGHTS / f"{name}.q8").write_bytes(f.read(t.nbytes))
    for name, (m, k) in specs.items():
        out[name] = (m, k, WEIGHTS / f"{name}.q8")
    return out


def metrics(cand: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    c = cand.astype(np.float64).reshape(-1)
    r = ref.astype(np.float64).reshape(-1)
    diff = np.abs(c - r)
    max_abs = float(diff.max())
    max_rel = float(max_abs / max(float(np.abs(r).max()), 1e-30))
    nc = float(np.linalg.norm(c))
    nr = float(np.linalg.norm(r))
    cos = float(np.dot(c, r) / (nc * nr)) if nc > 0 and nr > 0 else 0.0
    return {"max_abs": max_abs, "max_rel": max_rel, "cosine": cos}


def run_block(layer: int, out_path: Path, dump_dir: Path | None = None,
              **extra: str) -> dict[str, str]:
    env = clean_env()
    env.update({
        "FB_QWEN_MODEL": str(TARGET),
        "FB_LAYER": str(layer),
        "FB_INP": str(ROOT / f"build/009i2a1/in{layer}.f32"),
        "FB_OUT": str(out_path),
    })
    if dump_dir is not None:
        dump_dir.mkdir(parents=True, exist_ok=True)
        env["FB_DUMPDIR"] = str(dump_dir)
    env.update(extra)
    proc = subprocess.run([GFORTH, str(BLOCK_DRIVER)], cwd=ROOT, env=env,
                          capture_output=True, text=True, check=True)
    kv = {}
    for line in proc.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            kv[k.strip()] = v.strip()
    return kv


class TestQwen27bQ8Recurrent009i2a2(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not have_target():
            raise unittest.SkipTest("27B target, capture binary, or gforth missing")
        ensure_captures_and_inputs()
        ensure_harness()
        cls.weights = ensure_weights()

    def test_01_q8_packing_equivalence(self) -> None:
        forth_probe = BUILD / "test_pack_probe.fs"
        forth_probe.write_text(
            'require ../../src/quantize.fs\n'
            ': slurp ( a u -- buf sz ) r/o open-file throw { fd } fd file-size throw drop { sz } '
            'sz allocate throw { buf } buf sz fd read-file throw drop fd close-file throw buf sz ;\n'
            ': spew ( buf sz a u -- ) w/o create-file throw { fd } fd write-file throw fd close-file throw ;\n'
            ': env-n ( a u -- n ) getenv 0 0 2swap >number 2drop drop ;\n'
            ': run s" FB_X" getenv slurp drop { X } s" FB_K" env-n { K } '
            'K 5 rshift 34 * { q8sz } q8sz allocate throw { Xq8 } '
            'X Xq8 K op-quant-q8_0 Xq8 q8sz s" FB_OUT_Q8" getenv spew ;\n'
            'run bye\n'
        )
        cases = [
            ("l30_t5_norm", "blk.30.ssm_out.weight", 5120, CAP / "t5/attn_norm-30.bin"),
            ("l30_t4_gated", "blk.30.ssm_out.weight", 6144, CAP / "t4/final_output-30.bin"),
            ("l62_t7_gated", "blk.62.ssm_out.weight", 6144, CAP / "t7/final_output-62.bin"),
            ("l62_t7_swiglu", "blk.62.ffn_down.weight", 17408, CAP / "t7/ffn_swiglu-62.bin"),
        ]
        for name, wname, k, xpath in cases:
            m, wk, wpath = self.weights[wname]
            gg_q8 = BUILD / f"{name}_gg.q8"
            gg_y = BUILD / f"{name}_gg.f32"
            fb_q8 = BUILD / f"{name}_fb.q8"
            if k == wk:
                subprocess.run([str(HARNESS), str(wpath), str(m), str(k),
                                str(xpath), str(gg_q8), str(gg_y)], check=True)
            else:
                # Use any Q8 weight of matching K or dummy M=1 for packing check
                dummy_w = BUILD / f"dummy_{k}.q8"
                if not dummy_w.exists():
                    dummy_w.write_bytes(b"\x00" * ((k // 32) * 34))
                subprocess.run([str(HARNESS), str(dummy_w), "1", str(k),
                                str(xpath), str(gg_q8), str(gg_y)], check=True)
            env = clean_env()
            env.update({"FB_X": str(xpath), "FB_K": str(k), "FB_OUT_Q8": str(fb_q8)})
            subprocess.run([GFORTH, str(forth_probe)], cwd=ROOT, env=env, check=True)
            self.assertEqual(gg_q8.read_bytes(), fb_q8.read_bytes(),
                             f"Q8_0 packing mismatch for {name}")

    def test_02_q8_gemv_contract_comparison(self) -> None:
        forth_gemv = BUILD / "test_gemv_probe.fs"
        forth_gemv.write_text(
            'require ../../src/quantize.fs\n'
            ': slurp ( a u -- buf sz ) r/o open-file throw { fd } fd file-size throw drop { sz } '
            'sz allocate throw { buf } buf sz fd read-file throw drop fd close-file throw buf sz ;\n'
            ': spew ( buf sz a u -- ) w/o create-file throw { fd } fd write-file throw fd close-file throw ;\n'
            ': env-n ( a u -- n ) getenv 0 0 2swap >number 2drop drop ;\n'
            ': run s" FB_MODE" getenv s" ggml" compare 0= if [\'] gemv-q8_0-q8_0-ggml is op-matvec-q8_0 then '
            's" FB_W" getenv slurp drop { W } s" FB_X" getenv slurp drop { X } '
            's" FB_M" env-n { M } s" FB_K" env-n { K } '
            'K 5 rshift 34 * allocate throw { Xq8 } M 4 * allocate throw { Y } '
            'X Xq8 K op-quant-q8_0 W Xq8 Y M K op-matvec-q8_0 Y M 4 * s" FB_OUT_Y" getenv spew ;\n'
            'run bye\n'
        )
        for name, wname, xpath, cap_out in [
            ("l30_t4_ssmout", "blk.30.ssm_out.weight", CAP / "t4/final_output-30.bin", CAP / "t4/linear_attn_out-30.bin"),
            ("l62_t7_ssmout", "blk.62.ssm_out.weight", CAP / "t7/final_output-62.bin", CAP / "t7/linear_attn_out-62.bin"),
            ("l62_t7_ffndown", "blk.62.ffn_down.weight", CAP / "t7/ffn_swiglu-62.bin", CAP / "t7/ffn_out-62.bin"),
        ]:
            m, k, wpath = self.weights[wname]
            gg_q8 = BUILD / f"{name}_cmp_gg.q8"
            gg_y = BUILD / f"{name}_cmp_gg.f32"
            subprocess.run([str(HARNESS), str(wpath), str(m), str(k),
                            str(xpath), str(gg_q8), str(gg_y)], check=True)
            probe_y = np.fromfile(gg_y, dtype=np.float32)
            cap_y = np.fromfile(cap_out, dtype=np.float32).reshape(-1)
            errs_probe = {}
            errs_cap = {}
            for mode in ("scalar", "ggml"):
                out_y = BUILD / f"{name}_cmp_{mode}.f32"
                env = clean_env()
                env.update({"FB_MODE": mode, "FB_W": str(wpath), "FB_X": str(xpath),
                            "FB_M": str(m), "FB_K": str(k), "FB_OUT_Y": str(out_y)})
                subprocess.run([GFORTH, str(forth_gemv)], cwd=ROOT, env=env, check=True)
                cand_y = np.fromfile(out_y, dtype=np.float32)
                errs_probe[mode] = float(np.max(np.abs(cand_y - probe_y)))
                errs_cap[mode] = float(np.max(np.abs(cand_y - cap_y)))
            self.assertLess(errs_probe["ggml"], 1e-5)
            self.assertLess(errs_cap["ggml"], 1e-6)
            self.assertLessEqual(errs_cap["ggml"], errs_cap["scalar"])

    def test_03_reproduce_baseline_recurrent_failures(self) -> None:
        results = {}
        for layer in (0, 30, 62):
            out = BUILD / f"base_l{layer}.f32"
            kv = run_block(layer, out)
            self.assertEqual(kv.get("VALID"), "1")
            self.assertEqual(kv.get("FINAL_DEPTH"), "0")
            self.assertEqual(kv.get("OP_Q8"), "gemv-q8_0-q8_0-scalar")
            cand = np.fromfile(out, dtype=np.float32).reshape(SCORED, 5120)
            ref = np.stack([np.fromfile(CAP / f"t{t}" / f"l_out-{layer}.bin", dtype=np.float32)
                            for t in range(SCORED)])
            results[layer] = metrics(cand, ref)
        self.assertLess(results[0]["max_abs"], 1e-3)
        self.assertGreater(results[30]["max_abs"], 7e-3)
        self.assertGreater(results[62]["max_abs"], 1e-2)

    def test_04_ggml_matched_recurrent_and_state_history(self) -> None:
        for layer in (0, 30, 62):
            out_p = BUILD / f"ggml_l{layer}_port.f32"
            dump_p = BUILD / f"dump_l{layer}_port"
            kv_p = run_block(layer, out_p, dump_p, FB_RMSNORM="ggml", FB_Q8_GEMV="ggml")
            self.assertEqual(kv_p.get("OP_Q8"), "gemv-q8_0-q8_0-ggml")
            self.assertEqual(kv_p.get("OP_RMSNORM"), "rms-norm-f32-ggml")
            out_n = BUILD / f"ggml_l{layer}_nat.f32"
            kv_n = run_block(layer, out_n, None, FB_RMSNORM="ggml", FB_Q8_GEMV="ggml", FB_NATIVE="1")
            self.assertEqual(kv_n.get("VALID"), "1")
            self.assertEqual(out_p.read_bytes(), out_n.read_bytes(),
                             f"Layer {layer} portable vs native SSM mismatch")

            cand = np.fromfile(out_p, dtype=np.float32).reshape(SCORED, 5120)
            bit_exact_tokens = 0
            for t in range(SCORED):
                ref = np.fromfile(CAP / f"t{t}" / f"l_out-{layer}.bin", dtype=np.float32).reshape(-1)
                if np.array_equal(cand[t], ref):
                    bit_exact_tokens += 1
            self.assertGreaterEqual(bit_exact_tokens, 6, f"Layer {layer} expected >=6 bit-exact tokens")

            # Verify recurrent state and final 9th-token convolution history
            fb_state = np.fromfile(dump_p / "state-7.bin", dtype=np.float32)
            gg_state = np.fromfile(CAP / "t7" / f"new_state-{layer}.bin", dtype=np.float32).reshape(-1)
            sm = metrics(fb_state, gg_state)
            self.assertLess(sm["max_abs"], 5e-3)
            self.assertGreater(sm["cosine"], 0.9999)

            fb_conv = np.fromfile(dump_p / "conv_state-7.bin", dtype=np.float32)
            gg_conv = np.fromfile(CAP / "t8" / f"conv_states-{layer}.bin", dtype=np.float32).reshape(-1)
            cm = metrics(fb_conv, gg_conv)
            self.assertLess(cm["max_abs"], 1e-3)
            self.assertGreater(cm["cosine"], 0.9999)

    def test_05_full_attention_recheck_under_shared_ops(self) -> None:
        # Default Q8/RMSNorm + BF16 reference must still pass all 3 full-attention layers.
        for layer in (3, 31, 63):
            out = BUILD / f"full_l{layer}_ref_defq8.f32"
            kv = run_block(layer, out, FB_BF16_ACT="reference")
            self.assertEqual(kv.get("VALID"), "1")
            cand = np.fromfile(out, dtype=np.float32).reshape(SCORED, 5120)
            ref = np.stack([np.fromfile(CAP / f"t{t}" / f"l_out-{layer}.bin", dtype=np.float32)
                            for t in range(SCORED)])
            m = metrics(cand, ref)
            self.assertLess(m["max_abs"], 2e-3, f"Full layer {layer} regression: {m}")
            self.assertLess(m["max_rel"], 1e-3)
            self.assertGreater(m["cosine"], 0.9999)

    def test_06_q8_state_invalidation_and_hooks(self) -> None:
        if not SMALL.exists():
            self.skipTest("0.8B model missing")
        proc = subprocess.run([GFORTH, str(STATE_DRIVER)], cwd=ROOT, env=clean_env(),
                              capture_output=True, text=True, check=True)
        self.assertIn("Q8_STATE_OK", proc.stdout)
        self.assertIn("FINAL_DEPTH=0", proc.stdout)
        for key in ("SCALAR_VALID_BEFORE", "GGML_INVALIDATED_REC", "INVALID_STEP_THREW",
                    "GGML_VALID_AFTER_RESET", "SCALAR_INVALIDATED_REC",
                    "SCALAR_REPLAY_BIT_EQUAL", "MODEL_VALID_BEFORE",
                    "MODEL_INVALIDATED", "HOOK_FIRED"):
            self.assertIn(f"{key}=1", proc.stdout)


if __name__ == "__main__":
    unittest.main()
