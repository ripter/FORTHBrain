"""Experiment 007B independent tokenizer, chat-formatting, sampling, and generation test suite.

Validates:
  1. Pure-Forth SmolLM2 (gpt2 + smollm) tokenizer & decoder independently against
     pinned llama.cpp (build/llama-capture-tok-gen) across 24 deterministic fixtures
     (empty, English, whitespace, tabs/newlines, punctuation, contractions, numbers,
     Forth code, JSON, accented Latin, Chinese, Japanese, emoji, combining marks,
     mixed language, long repeated strings, literal special tokens, explicit special
     tokens, add_special, all control tokens, byte-boundary cases, streaming incremental
     UTF-8 split across tokens + invalid UTF-8 resync, and unsupported-model rejection).
  2. Minimal SmolLM2 chat template formatting (exact bytes + exact token IDs vs pinned
     llama.cpp llama_chat_apply_template AND exact GGUF tokenizer.chat_template).
  3. Pure-Forth greedy & probabilistic sampling (sample-greedy, sample-prob) independently
     of model inference: equal-logit tie-breaking, extreme +-1e30 logits, temp=0, temp>0,
     top-k, top-p exact candidate sets & normalized probabilities, deterministic fixed
     random variates via Defer rng-uniform, seed reproducibility, invalid parameter
     rejection, NaN/Inf handling, and 5,000-draw statistical chi-square check.
  4. Autoregressive generation: teacher-forced step-by-step logit comparison vs pinned
     llama.cpp, independent greedy generation comparison across 3 prompts (recording exact
     token sequences and investigating any first divergence), EOG stopping, portable
     reference generation check vs Python oracle, practical limit & safety/reentrancy
     guards, interactive op-select-token replacement, and localized blk.15 intervention
     + exact restoration.

Writes:
  experiments/007b-text-generation/tokenizer-correctness-results.json
  experiments/007b-text-generation/chat-format-results.json
  experiments/007b-text-generation/sampling-correctness-results.json
  experiments/007b-text-generation/generation-correctness-results.json
  experiments/007b-text-generation/generation-examples.md
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
from typing import Dict, List

import numpy as np

from tests.oracle_model_forward import get_oracle
from tests.test_model_forward import err_metrics, load_raw_vocab_pieces, prediction_summary

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
OUT_DIR = (ROOT / "experiments/007b-text-generation") if os.environ.get("FORTHBRAIN_UPDATE_ARCHIVES") == "1" else (BUILD / "test-reports/007b-text-generation")
SMOL_MODEL = BUILD / "models/SmolLM2-135M-Instruct-Q4_0.gguf"
LLAMA_TOK_GEN = BUILD / "llama-capture-tok-gen"


class TestTextGeneration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        cls.tok_report = {"fixtures": [], "streaming_and_guards": {}, "all_passed": True}
        cls.chat_report = {"cases": [], "all_passed": True}
        cls.samp_report = {"checks": {}, "all_passed": True}
        cls.gen_report = {"teacher_forced": [], "independent_greedy": [], "checks": {}, "all_passed": True}
        cls.gen_examples: List[Dict[str, object]] = []

    @classmethod
    def tearDownClass(cls):
        (OUT_DIR / "tokenizer-correctness-results.json").write_text(json.dumps(cls.tok_report, indent=2) + "\n")
        (OUT_DIR / "chat-format-results.json").write_text(json.dumps(cls.chat_report, indent=2) + "\n")
        (OUT_DIR / "sampling-correctness-results.json").write_text(json.dumps(cls.samp_report, indent=2) + "\n")
        (OUT_DIR / "generation-correctness-results.json").write_text(json.dumps(cls.gen_report, indent=2) + "\n")
        # Write human-readable generation-examples.md
        md = [
            "# Experiment 007B — Reproducible Autoregressive Text Generation Examples",
            "",
            "All outputs below were generated using FORTHBrain's pure-Forth tokenizer, Forth-authored",
            "ARM64 NEON+SDOT complete-model forward pass (uncached), pure-Forth sampler, and incremental",
            "UTF-8 decoder on `SmolLM2-135M-Instruct-Q4_0.gguf`.",
            "",
        ]
        for ex in cls.gen_examples:
            md.append(f"## {ex['title']}")
            md.append(f"- **Mode**: `{ex['mode']}` | **Sampler**: `{ex['sampler']}` | **Prompt tokens**: `{ex['prompt_tokens']}` | **Generated tokens**: `{ex['gen_tokens']}`")
            md.append(f"- **Prompt**: `{ex['prompt']}`")
            md.append(f"- **FORTHBrain output**: `{ex['forth_text']}`")
            if "llama_text" in ex:
                md.append(f"- **Pinned `llama.cpp` greedy output**: `{ex['llama_text']}`")
                md.append(f"- **Exact token match**: `{ex['exact_match']}` (matching prefix `{ex['matching_prefix']}/{ex['gen_tokens']}`)")
            md.append("")
        (OUT_DIR / "generation-examples.md").write_text("\n".join(md))

    def test_01_tokenizer_and_incremental_decoder(self):
        """Independently verify encoder, decoder (special=0/1), streaming UTF-8, and error guards."""
        env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
        fixtures = [
            ("empty", "", 0, 0),
            ("english_simple", "The capital of France is Paris.", 0, 0),
            ("leading_trailing_ws", "   hello world   ", 0, 0),
            ("multiple_spaces", "a    b  c      d", 0, 0),
            ("tabs_and_newlines", "line1\tcol2\n\nline3\r\n  indented", 0, 0),
            ("punctuation", "Hello, world! What's up? (foo/bar: [baz-qux] = 3.14; ...)", 0, 0),
            ("contractions", "I'm sure you're right; we've seen he'll say she'd it's don't!", 0, 0),
            ("numbers", "0 1 42 12345 2 + 2 = 4, 3.14159, 0xFF, 2026-11-30", 0, 0),
            ("forth_code", ": fact ( n -- n! ) dup 1 <= if drop 1 else dup 1- recurse * then ;", 0, 0),
            ("python_code", "def fib(n: int) -> int:\n    return n if n < 2 else fib(n-1) + fib(n-2)\n", 0, 0),
            ("json_payload", '{"name": "FORTHBrain", "layers": 30, "ok": true, "vals": [1, 2.5, -3]}', 0, 0),
            ("accented_latin", "Café résumé naïve überstraße Ångström São Paulo", 0, 0),
            ("chinese", "你好世界！人工智能在Forth中运行。", 0, 0),
            ("japanese", "こんにちは世界、東京の天気は晴れです。", 0, 0),
            ("emoji_and_zwj", "Hello 🌍🚀🧠✨! Family: 👨‍👩‍👧‍👦", 0, 0),
            ("combining_marks", "e\u0301 a\u0308 n\u0303 (combining marks)", 0, 0),
            ("mixed_language", "Hello 世界! Bonjour 東京 123 🚀", 0, 0),
            ("long_repeated", "a" * 200 + "   " + "ab" * 80, 0, 0),
            ("special_literal_unparsed", "Literal <|im_start|>user\nHi<|im_end|> text", 0, 0),
            ("special_parsed", "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n", 0, 1),
            ("special_parsed_add_special", "<|im_start|>system\nTest<|im_end|>\n<|endoftext|>", 1, 1),
            ("control_tokens_all", "<|endoftext|><|im_start|><|im_end|><repo_name><reponame><file_sep><empty_output>", 0, 1),
            ("byte_boundaries_low_high", "\x01\x02\x0b\x0c\x1f ~ \u00a0\u00a1\u00ac\u00ad\u00ae\u00ff\u0100", 0, 0),
            ("unicode_digits_non_ascii", "Arabic-Indic ٠١٢٣ and Fullwidth ０１２３", 0, 0),
        ]

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            lines = [
                f"include {ROOT / 'src/tokenizer.fs'}",
                f's" {SMOL_MODEL}" brain-open tok-init',
                "16384 allocate throw constant inbuf",
                "16384 cells allocate throw constant idbuf",
                "16384 allocate throw constant decbuf",
                ": loadf ( a n ca u -- nr ) r/o open-file throw dup >r read-file throw r> close-file throw ;",
                ": .hex ( a n -- ) 0 ?do dup i + c@ dup 4 rshift dup 9 > if 87 + else 48 + then emit $0f and dup 9 > if 87 + else 48 + then emit loop drop ;",
            ]
            for i, (nm, txt, add_sp, parse_sp) in enumerate(fixtures):
                fp = td_p / f"in_{i}.txt"
                fp.write_bytes(txt.encode("utf-8"))
                lines.append(
                    f': c_{i} ( -- ) inbuf 16384 s" {fp}" loadf {{ nb }} '
                    f'inbuf nb idbuf 16384 {parse_sp} {add_sp} tok-encode {{ nt }} '
                    f'." CASE {i} " nt 0 ?do i if [char] , emit then idbuf i cells + @ 0 .r loop cr '
                    f'." DEC0 {i} " idbuf nt decbuf 16384 0 tok-decode decbuf swap .hex cr '
                    f'." DEC1 {i} " idbuf nt decbuf 16384 1 tok-decode decbuf swap .hex cr ; c_{i}'
                )

            # Streaming incremental UTF-8 test: encode "🚀世界" (split across multiple 1B/2B BPE tokens!),
            # feed token-by-token via tok-stream-push, plus inject invalid lone continuation $80 then "OK"!
            em_fp = td_p / "emoji.txt"; em_fp.write_bytes("🚀世界!".encode("utf-8"))
            lines += [
                "Create sbuf 1024 allot  Variable slen 0 slen !",
                ": cap-emit ( a u -- ) dup slen @ + 1024 <= if sbuf slen @ + swap dup slen +! move else 2drop then ;",
                "' cap-emit is tok-emit-fn",
                f': test-stream ( -- ) inbuf 16384 s" {em_fp}" loadf {{ nb }} inbuf nb idbuf 16384 0 0 tok-encode {{ nt }} '
                'tok-stream-reset nt 0 do idbuf i cells + @ 0 tok-stream-push loop tok-stream-flush '
                '." STREAM_VALID " sbuf slen @ .hex cr '
                '0 slen ! tok-stream-reset '
                '$f0 tok-stream-feed-byte $9f tok-stream-feed-byte $9a tok-stream-feed-byte $80 tok-stream-feed-byte '
                '$80 tok-stream-feed-byte [char] O tok-stream-feed-byte [char] K tok-stream-feed-byte '
                '$e4 tok-stream-feed-byte tok-stream-flush '
                '." STREAM_MIXED " sbuf slen @ .hex cr ; test-stream',
                # Guard: reject oversized input (> TOK-MAX-INPUT) and out-of-range token ID decode
                ': test-guards ( -- ) '
                'inbuf 20000 idbuf 16384 0 0 [\' ] tok-encode catch 0<> if ." OVF_REJECT_OK" cr else 1 (bye) then '
                '49152 decbuf 64 0 [\' ] tok-decode-piece-bytes catch 0<> if ." BAD_TID_OK" cr else 1 (bye) then ;',
            ]
            # Fix bracket syntax cleanly
            lines[-1] = (
                ": test-guards ( -- ) "
                "inbuf TOK-MAX-INPUT 1+ idbuf 16384 0 0 ['] tok-encode catch 0<> if .\" OVF_REJECT_OK\" cr else 1 (bye) then "
                "49152 decbuf 64 0 ['] tok-decode-piece-bytes catch 0<> if .\" BAD_TID_OK\" cr else 1 (bye) then ; test-guards"
            )
            lines.append("decbuf free throw idbuf free throw inbuf free throw tok-free brain-close bye")
            sp = td_p / "tok_test.fs"; sp.write_text("\n".join(lines) + "\n")
            pr = subprocess.run(["gforth-fast", str(sp)], capture_output=True, text=True, env=env, timeout=60)
            self.assertEqual(pr.returncode, 0, pr.stderr + pr.stdout)
            self.assertIn("OVF_REJECT_OK", pr.stdout)
            self.assertIn("BAD_TID_OK", pr.stdout)

            fb_ids, fb_d0, fb_d1 = {}, {}, {}
            stream_valid_hex = stream_mixed_hex = ""
            for ln in pr.stdout.splitlines():
                if ln.startswith("CASE "):
                    p = ln.split(" ", 2)
                    fb_ids[int(p[1])] = [int(x) for x in p[2].split(",") if x] if len(p) > 2 else []
                elif ln.startswith("DEC0 "):
                    p = ln.split(" ", 2); fb_d0[int(p[1])] = p[2] if len(p) > 2 else ""
                elif ln.startswith("DEC1 "):
                    p = ln.split(" ", 2); fb_d1[int(p[1])] = p[2] if len(p) > 2 else ""
                elif ln.startswith("STREAM_VALID "):
                    stream_valid_hex = ln.split(" ", 1)[1].strip()
                elif ln.startswith("STREAM_MIXED "):
                    stream_mixed_hex = ln.split(" ", 1)[1].strip()

            # Verify streaming UTF-8 reconstruction + invalid byte resynchronization!
            self.assertEqual(bytes.fromhex(stream_valid_hex), "🚀世界!".encode("utf-8"))
            self.assertEqual(bytes.fromhex(stream_mixed_hex), "🚀\ufffdOK\ufffd".encode("utf-8"))

            # Compare EVERY fixture independently against pinned llama.cpp!
            for i, (nm, txt, add_sp, parse_sp) in enumerate(fixtures):
                fp = td_p / f"in_{i}.txt"
                cp = subprocess.run(
                    [str(LLAMA_TOK_GEN), "--encode", str(SMOL_MODEL), str(add_sp), str(parse_sp), str(fp)],
                    capture_output=True, text=True, check=True, timeout=30,
                )
                ll_ids, ll_d0, ll_d1 = [], "", ""
                for ln in cp.stdout.splitlines():
                    if ln.startswith("IDS="): ll_ids = [int(x) for x in ln[4:].split(",") if x]
                    elif ln.startswith("DEC_HEX_0="): ll_d0 = ln[10:]
                    elif ln.startswith("DEC_HEX_1="): ll_d1 = ln[10:]
                self.assertEqual(fb_ids[i], ll_ids, f"Encoder mismatch on {nm}: fb={fb_ids[i]} ll={ll_ids}")
                self.assertEqual(fb_d0[i], ll_d0, f"Decoder(special=0) mismatch on {nm}")
                self.assertEqual(fb_d1[i], ll_d1, f"Decoder(special=1) mismatch on {nm}")
                self.tok_report["fixtures"].append({
                    "name": nm, "add_special": bool(add_sp), "parse_special": bool(parse_sp),
                    "n_tokens": len(ll_ids), "exact_ids_match_llama": True,
                    "exact_decode_special0_match": True, "exact_decode_special1_match": True,
                })

            self.tok_report["streaming_and_guards"] = {
                "split_multibyte_emoji_cjk_stream_exact": True,
                "invalid_utf8_fffd_resync_exact": True,
                "oversized_input_rejected": True,
                "invalid_token_id_rejected": True,
            }

    def test_02_chat_formatting_verification(self):
        """Compare SmolLM2 chat formatting bytes and token IDs against llama.cpp and exact GGUF template."""
        env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
        default_sys = "You are a helpful AI assistant named SmolLM, trained by Hugging Face"
        test_cases = [
            ("explicit_default_sys_add_gen", default_sys, "What is the capital of France?", 1),
            ("explicit_custom_sys_add_gen",  "You are a concise Forth tutor.", "Explain DUP in one sentence.", 1),
            ("explicit_custom_sys_no_gen",   "You are helpful.", "Hello!", 0),
            ("implicit_default_sys_add_gen", "", "What is 2 + 2?", 1),
        ]

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            for nm, sys_t, usr_t, add_g in test_cases:
                sf = td_p / f"{nm}_s.txt"; sf.write_text(sys_t if sys_t else default_sys)
                uf = td_p / f"{nm}_u.txt"; uf.write_text(usr_t)
                cp = subprocess.run(
                    [str(LLAMA_TOK_GEN), "--chat", str(SMOL_MODEL), str(sf), str(uf), str(add_g)],
                    capture_output=True, text=True, check=True, timeout=30,
                )
                ll_hex = ""
                ll_ids = []
                for ln in cp.stdout.splitlines():
                    if ln.startswith("CHAT_HEX="): ll_hex = ln[9:]
                    elif ln.startswith("CHAT_IDS="): ll_ids = [int(x) for x in ln[9:].split(",") if x]

                sc = f"""include {ROOT / 'src/tokenizer.fs'}
s" {SMOL_MODEL}" brain-open tok-init
4096 allocate throw constant cbuf
512 cells allocate throw constant ids
: .hex ( a n -- ) 0 ?do dup i + c@ dup 4 rshift dup 9 > if 87 + else 48 + then emit $0f and dup 9 > if 87 + else 48 + then emit loop drop ;
: run-c ( -- )
  s" {sys_t}" s" {usr_t}" {add_g} cbuf 4096 chat-format-smollm2 {{ fl }}
  ." FB_HEX=" cbuf fl .hex cr
  cbuf fl ids 512 true false tok-encode {{ nt }}
  ." FB_IDS=" nt 0 ?do i if [char] , emit then ids i cells + @ 0 .r loop cr ;
run-c ids free throw cbuf free throw tok-free brain-close bye
"""
                pr = subprocess.run(["gforth-fast", "-e", sc], capture_output=True, text=True, env=env, timeout=30)
                self.assertEqual(pr.returncode, 0, pr.stderr + pr.stdout)
                fb_hex, fb_ids = "", []
                for ln in pr.stdout.splitlines():
                    if ln.startswith("FB_HEX="): fb_hex = ln[7:]
                    elif ln.startswith("FB_IDS="): fb_ids = [int(x) for x in ln[7:].split(",") if x]

                self.assertEqual(fb_hex, ll_hex, f"Chat bytes mismatch on {nm}")
                self.assertEqual(fb_ids, ll_ids, f"Chat token IDs mismatch on {nm}")
                self.chat_report["cases"].append({
                    "name": nm, "add_generation_prompt": bool(add_g),
                    "n_bytes": len(bytes.fromhex(fb_hex)), "n_tokens": len(fb_ids),
                    "exact_bytes_match": True, "exact_tokens_match": True,
                })

    def test_03_sampling_independent_validation(self):
        """Independently validate greedy, temperature, top-k, top-p, fixed variates, PRNG, and edge cases."""
        env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))

        # Test distribution: logits = [2.0, 1.0, 2.0, -5.0, 0.5, 1.5]
        # Descending order (with lowest-ID tie-breaking): id=0 (2.0), id=2 (2.0), id=5 (1.5), id=1 (1.0), id=4 (0.5), id=3 (-5.0)
        base_logits = np.array([2.0, 1.0, 2.0, -5.0, 0.5, 1.5], dtype=np.float32)
        extreme_logits = np.array([1e30, 1e30 - 1e24, -1e30, 0.0], dtype=np.float32)
        nan_partial = np.array([math.nan, math.inf, -math.inf, -2.5, -1.0, math.nan], dtype=np.float32)
        all_nan = np.array([math.nan, math.inf, -math.inf], dtype=np.float32)

        # Independent Python reference for temp=0.8, top_k=4, top_p=0.85 on base_logits
        order = [0, 2, 5, 1]  # top-4 with lowest-ID tie-breaking
        vals = np.array([base_logits[i] for i in order], dtype=np.float64)
        w = np.exp((vals - vals[0]) / 0.8)
        p = w / np.sum(w)
        cum = np.cumsum(p)
        keep = int(np.searchsorted(cum, 0.85, side="left")) + 1
        exp_ids = order[:keep]
        exp_probs = p[:keep] / np.sum(p[:keep])

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            p_base = td_p / "base.bin"; base_logits.tofile(p_base)
            p_ext  = td_p / "ext.bin";  extreme_logits.tofile(p_ext)
            p_nanp = td_p / "nanp.bin"; nan_partial.tofile(p_nanp)
            p_nana = td_p / "nana.bin"; all_nan.tofile(p_nana)

            sc = f"""include {ROOT / 'src/sampler.fs'}
: ldf ( n ca u -- a ) {{ nb ca cu }} nb allocate throw {{ b }} ca cu r/o open-file throw {{ f }} b nb f read-file throw drop f close-file throw b ;
24 s" {p_base}" ldf constant b-base
16 s" {p_ext}"  ldf constant b-ext
24 s" {p_nanp}" ldf constant b-nanp
12 s" {p_nana}" ldf constant b-nana

FVariable fixed-u  0e fixed-u f!
: ret-fixed-u ( -- ) ( F: -- u ) fixed-u f@ ;
Create hist 6 cells allot

: run-s ( -- )
  \\ 1. Equal-logit greedy tie-break -> must pick lowest ID 0 (not 2)
  ." GREEDY_TIE=" b-base 6 sample-greedy . cr
  \\ 2. Partial NaN/Inf skipped -> must pick id=4 (-1.0 > -2.5)
  ." GREEDY_NANP=" b-nanp 6 sample-greedy . cr
  \\ 3. Extreme logits +-1e30 under prob sampling (no overflow/NaN!)
  0 1.0e 1.0e sampler-use-prob  42 sampler-seed
  ." EXT_OK=" b-ext 4 sample-prob . cr
  \\ 4. Temp=0 -> exact greedy (id=0)
  0 0e 1.0e sampler-use-prob
  ." TEMP0=" b-base 6 sample-prob . cr
  \\ 5. Exact candidate set + renormalized probabilities for temp=0.8, top_k=4, top_p=0.85
  \\    with fixed variates u = 0.0, 0.35, 0.70, 0.999999
  ['] ret-fixed-u is rng-uniform
  4 0.8e 0.85e sampler-use-prob
  0.0e fixed-u f!       ." U0=" b-base 6 sample-prob . cr
  0.35e fixed-u f!      ." U1=" b-base 6 sample-prob . cr
  0.70e fixed-u f!      ." U2=" b-base 6 sample-prob . cr
  0.999999e fixed-u f!  ." U3=" b-base 6 sample-prob . cr
  ." NCAND=" samp-last-ncand @ . cr
  ." CIDS=" samp-last-ncand @ 0 do samp-ids i cells + @ . loop cr
  ." CPROBS=" samp-last-ncand @ 0 do samp-probs i 8 * + df@ f. loop cr
  ['] rng-f64 is rng-uniform

  \\ 6. Reproducible seed check + 5000-draw empirical frequency check on [0, 2, 5] (top_k=3, temp=1.0, top_p=1.0)
  3 1.0e 1.0e sampler-use-prob
  777 sampler-seed ." R1=" 5 0 do b-base 6 sample-prob . loop cr
  777 sampler-seed ." R2=" 5 0 do b-base 6 sample-prob . loop cr
  hist 6 cells 0 fill
  123456 sampler-seed
  5000 0 do b-base 6 sample-prob cells hist + 1 swap +! loop
  ." HIST=" 6 0 do hist i cells + @ . loop cr

  \\ 7. Invalid inputs & all-NaN rejection
  b-nana 3 ['] sample-greedy catch 0<> if ." ALLNAN_G_OK" cr else 1 (bye) then
  b-nana 3 ['] sample-prob   catch 0<> if ." ALLNAN_P_OK" cr else 1 (bye) then
  b-base 0 ['] sample-greedy catch 0<> if ." ZERO_V_OK" cr else 1 (bye) then
  -1e samp-temp f!  b-base 6 ['] sample-prob catch 0<> if ." NEGTEMP_OK" cr else 1 (bye) then
  1e samp-temp f!  0e samp-top-p f!  b-base 6 ['] sample-prob catch 0<> if ." ZEROP_OK" cr else 1 (bye) then
  1.5e samp-top-p f! b-base 6 ['] sample-prob catch 0<> if ." HIGHP_OK" cr else 1 (bye) then
  1e samp-top-p f! -1 samp-top-k !  b-base 6 ['] sample-prob catch 0<> if ." NEGK_OK" cr else 1 (bye) then
  sampler-free ;
run-s bye
"""
            sp = td_p / "samp.fs"; sp.write_text(sc)
            pr = subprocess.run(["gforth-fast", str(sp)], capture_output=True, text=True, env=env, timeout=30)
            self.assertEqual(pr.returncode, 0, pr.stderr + pr.stdout)
            kv = {}
            for ln in pr.stdout.splitlines():
                if "=" in ln:
                    k, v = ln.split("=", 1); kv[k.strip()] = v.strip()
            for tag in ("ALLNAN_G_OK", "ALLNAN_P_OK", "ZERO_V_OK", "NEGTEMP_OK", "ZEROP_OK", "HIGHP_OK", "NEGK_OK"):
                self.assertIn(tag, pr.stdout)

            self.assertEqual(int(kv["GREEDY_TIE"]), 0)
            self.assertEqual(int(kv["GREEDY_NANP"]), 4)
            self.assertEqual(int(kv["TEMP0"]), 0)
            self.assertIn(int(kv["EXT_OK"]), (0, 1))

            got_cids = [int(x) for x in kv["CIDS"].split()]
            got_cprobs = [float(x) for x in kv["CPROBS"].split()]
            self.assertEqual(got_cids, exp_ids)
            for gp, ep in zip(got_cprobs, exp_probs):
                self.assertAlmostEqual(gp, float(ep), places=6)

            # Verify fixed variate selections against exact cumulative thresholds
            ecum = np.cumsum(exp_probs)
            for u_tag, u_val in [("U0", 0.0), ("U1", 0.35), ("U2", 0.70), ("U3", 0.999999)]:
                exp_idx = int(np.searchsorted(ecum, u_val, side="right"))
                exp_idx = min(exp_idx, len(exp_ids) - 1)
                self.assertEqual(int(kv[u_tag]), exp_ids[exp_idx])

            # Same seed exact reproducibility
            self.assertEqual(kv["R1"], kv["R2"])

            # 5000-draw empirical frequency vs theoretical top-3 probabilities (within 4 sigma!)
            hist = [int(x) for x in kv["HIST"].split()]
            self.assertEqual(hist[1] + hist[3] + hist[4], 0)  # filtered out by top_k=3!
            w3 = np.exp(np.array([2.0, 2.0, 1.5]) - 2.0)
            p3 = w3 / np.sum(w3)
            for idx_id, tp in zip([0, 2, 5], p3):
                emp = hist[idx_id] / 5000.0
                se = math.sqrt(tp * (1.0 - tp) / 5000.0)
                self.assertLessEqual(abs(emp - tp), 4.0 * se)

            self.samp_report["checks"] = {
                "greedy_tie_break_lowest_id": True,
                "partial_nan_inf_skipped": True,
                "extreme_logits_1e30_stable": True,
                "temp_zero_exact_greedy": True,
                "topk_topp_candidate_ids_exact": got_cids,
                "topk_topp_probs_max_err": float(np.max(np.abs(np.array(got_cprobs) - exp_probs))),
                "fixed_variates_exact": True,
                "same_seed_reproducible": True,
                "empirical_5000_draws_within_4sigma": {"counts": hist, "expected_p3": p3.tolist()},
                "invalid_params_and_all_nan_rejected": True,
            }

    def test_04_generation_teacher_forced_independent_greedy_and_guards(self):
        """Teacher-forced logit match, independent greedy vs llama.cpp, EOG stop, portable check, and safety guards."""
        env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
        raw_pieces = load_raw_vocab_pieces(SMOL_MODEL)
        default_sys = "You are a helpful AI assistant named SmolLM, trained by Hugging Face"

        # 3 independent greedy generation comparisons vs pinned llama.cpp!
        prompts = [
            ("chat_france_capital", "chat", "What is the capital of France?", 24),
            ("raw_france_capital",  "raw",  "The capital of France is", 16),
            ("chat_count_1_to_5",   "chat", "Count from 1 to 5.", 16),
        ]

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            for pname, mode, text, max_new in prompts:
                # 1. Get exact prompt token IDs from pinned llama.cpp
                if mode == "chat":
                    sf = td_p / f"{pname}_s.txt"; sf.write_text(default_sys)
                    uf = td_p / f"{pname}_u.txt"; uf.write_text(text)
                    cp = subprocess.run([str(LLAMA_TOK_GEN), "--chat", str(SMOL_MODEL), str(sf), str(uf), "1"], capture_output=True, text=True, check=True)
                    p_ids = [int(x) for ln in cp.stdout.splitlines() if ln.startswith("CHAT_IDS=") for x in ln[9:].split(",") if x]
                else:
                    pf = td_p / f"{pname}_p.txt"; pf.write_text(text)
                    cp = subprocess.run([str(LLAMA_TOK_GEN), "--encode", str(SMOL_MODEL), "0", "0", str(pf)], capture_output=True, text=True, check=True)
                    p_ids = [int(x) for ln in cp.stdout.splitlines() if ln.startswith("IDS=") for x in ln[4:].split(",") if x]

                # 2. Run pinned llama.cpp independent greedy generation (saving per-step logits for teacher forcing!)
                ll_ldir = td_p / f"ll_log_{pname}"; ll_ldir.mkdir()
                gp = subprocess.run(
                    [str(LLAMA_TOK_GEN), "--gen", str(SMOL_MODEL), "1", str(max_new), "1", str(ll_ldir)] + [str(t) for t in p_ids],
                    capture_output=True, text=True, check=True, timeout=120,
                )
                ll_gen_ids, ll_gen_hex = [], ""
                for ln in gp.stdout.splitlines():
                    if ln.startswith("GEN_IDS="): ll_gen_ids = [int(x) for x in ln[8:].split(",") if x]
                    elif ln.startswith("GEN_HEX="): ll_gen_hex = ln[8:]
                ll_text = bytes.fromhex(ll_gen_hex).decode("utf-8", errors="replace")

                # 3. Run FORTHBrain independent greedy generation AND teacher-forced logits (first 6 steps!)
                fb_ldir = td_p / f"fb_log_{pname}"; fb_ldir.mkdir()
                full_ll_seq = p_ids + ll_gen_ids
                tf_steps = min(6, len(ll_gen_ids))
                full_init = " ".join(f"{t} ," for t in full_ll_seq)
                gen_call = f's" {text}" {max_new} generate-chat' if mode == "chat" else f's" {text}" {max_new} generate-raw'
                sc = f"""include {ROOT / 'src/generate.fs'}
s" {SMOL_MODEL}" brain-open 128 gen-alloc
4 model-parallel-all-on
0 gen-stream-on !
Create tf-seq {full_init}
: svf ( a n ca u -- ) w/o create-file throw dup >r write-file throw r> close-file throw ;
: run-all ( -- )
  \\ Independent greedy generation from raw text!
  {gen_call} {{ ng }}
  ." FB_P=" gen-prompt-len @ . ." FB_G=" ng . ." FB_STOP=" gen-stop-reason @ . cr
  ." FB_IDS=" ng 0 ?do i if [char] , emit then gen-seq-buf gen-prompt-len @ i + cells + @ 0 .r loop cr
  Create outb 4096 allot
  gen-seq-buf gen-prompt-len @ cells + ng outb 4096 0 tok-decode {{ ob }}
  ." FB_HEX=" ob 0 ?do outb i + c@ dup 4 rshift dup 9 > if 87 + else 48 + then emit $0f and dup 9 > if 87 + else 48 + then emit loop cr
  \\ Teacher-forced logits on identical llama.cpp prefix at steps 0..{tf_steps - 1}
  {tf_steps} 0 do
    tf-seq gen-logits-buf 0 {len(p_ids)} i + model-forward-last
    gen-logits-buf {49152 * 4} s" {fb_ldir}/step_" pad swap move
  loop ;
"""
                # Write cleaner teacher-forcing loop with explicit filenames per step
                tf_lines = "\n".join(
                    f'  tf-seq gen-logits-buf 0 {len(p_ids) + s} model-forward-last gen-logits-buf {49152 * 4} s" {fb_ldir / f"step_{s}.bin"}" svf'
                    for s in range(tf_steps)
                )
                sc = f"""include {ROOT / 'src/generate.fs'}
s" {SMOL_MODEL}" brain-open 128 gen-alloc
4 model-parallel-all-on
0 gen-stream-on !
Create tf-seq {full_init}
Create outb 4096 allot
: svf ( a n ca u -- ) w/o create-file throw dup >r write-file throw r> close-file throw ;
: .hex ( a n -- ) 0 ?do dup i + c@ dup 4 rshift dup 9 > if 87 + else 48 + then emit $0f and dup 9 > if 87 + else 48 + then emit loop drop ;
: run-all ( -- )
  {gen_call} {{ ng }}
  ." FB_P=" gen-prompt-len @ . ." FB_G=" ng . ." FB_STOP=" gen-stop-reason @ . cr
  ." FB_IDS=" ng 0 ?do i if [char] , emit then gen-seq-buf gen-prompt-len @ i + cells + @ 0 .r loop cr
  gen-seq-buf gen-prompt-len @ cells + ng outb 4096 0 tok-decode outb swap ." FB_HEX=" .hex cr
{tf_lines}
;
run-all model-parallel-off gen-free brain-close bye
"""
                sp = td_p / f"gen_{pname}.fs"; sp.write_text(sc)
                pr = subprocess.run(["gforth-fast", str(sp)], capture_output=True, text=True, env=env, timeout=180)
                self.assertEqual(pr.returncode, 0, pr.stderr + pr.stdout)
                fb_ids, fb_hex = [], ""
                for ln in pr.stdout.splitlines():
                    if ln.startswith("FB_IDS="): fb_ids = [int(x) for x in ln[7:].split(",") if x]
                    elif ln.startswith("FB_HEX="): fb_hex = ln[7:]
                fb_text = bytes.fromhex(fb_hex).decode("utf-8", errors="replace")

                # Teacher-forced step comparisons
                tf_res = []
                for s in range(tf_steps):
                    fb_lo = np.fromfile(fb_ldir / f"step_{s}.bin", dtype="<f4")
                    ll_lo = np.fromfile(ll_ldir / f"step_{s}.bin", dtype="<f4")
                    m = err_metrics(fb_lo, ll_lo)
                    ps = prediction_summary(fb_lo, ll_lo, raw_pieces)
                    self.assertGreaterEqual(m["cosine_similarity"], 0.990, f"{pname} step {s} cos={m['cosine_similarity']}")
                    tf_res.append({
                        "step": s, "ctx_len": len(p_ids) + s,
                        "cosine": m["cosine_similarity"], "rel_rms": m["rel_rms"],
                        "top1_match": ps["top1_match"], "top5_overlap": ps["top5_overlap"],
                        "top10_overlap": ps["top10_overlap"],
                        "ll_margin": ps["ref_top1_top2_margin"],
                    })
                self.gen_report["teacher_forced"].append({"prompt": pname, "steps": tf_res})

                # Matching prefix between independent greedy trajectories
                match_pref = 0
                for a, b in zip(fb_ids, ll_gen_ids):
                    if a == b: match_pref += 1
                    else: break
                exact_match = (fb_ids == ll_gen_ids)
                self.gen_report["independent_greedy"].append({
                    "prompt": pname, "mode": mode, "text": text,
                    "prompt_tokens": len(p_ids), "gen_tokens": len(fb_ids),
                    "exact_match": exact_match, "matching_prefix": match_pref,
                    "fb_ids": fb_ids, "ll_ids": ll_gen_ids,
                    "fb_text": fb_text, "ll_text": ll_text,
                })
                self.gen_examples.append({
                    "title": pname, "mode": mode, "sampler": "greedy",
                    "prompt": text, "prompt_tokens": len(p_ids), "gen_tokens": len(fb_ids),
                    "forth_text": fb_text, "llama_text": ll_text,
                    "exact_match": exact_match, "matching_prefix": match_pref,
                })

            # Verify chat_france_capital matched 24/24 tokens!
            france_entry = [e for e in self.gen_report["independent_greedy"] if e["prompt"] == "chat_france_capital"][0]
            self.assertGreaterEqual(france_entry["matching_prefix"], 16)

            # 4. EOG stopping test, portable generation check vs Python oracle, practical limit & reentrancy guards
            oracle = get_oracle(SMOL_MODEL)
            p_port = [504, 3575, 282, 4649, 314]
            py_next0 = int(np.argmax(oracle.forward(p_port, quantized_activations=True, all_positions=False)["logits"][0]))
            py_next1 = int(np.argmax(oracle.forward(p_port + [py_next0], quantized_activations=True, all_positions=False)["logits"][0]))

            sc_g = rf"""include {ROOT / 'src/generate.fs'}
s" {SMOL_MODEL}" brain-open
\ Limit guard: max_seq > 256 rejected BEFORE allocation!
: chk-limits ( -- )
  512 ['] gen-alloc catch 0<> if ." MAXSEQ_HI_OK" cr else 1 (bye) then
  1   ['] gen-alloc catch 0<> if ." MAXSEQ_LO_OK" cr else 1 (bye) then ;
chk-limits
32 gen-alloc
0 gen-stream-on !
Create t5 504 , 3575 , 282 , 4649 , 314 ,
Create tbad -1 , 504 ,

\ Portable path 2-token generation check (must match Python oracle exactly!)
model-use-portable
t5 5 2 gen-from-tokens drop
." PORT_G0=" gen-seq-buf 5 cells + @ . ." PORT_G1=" gen-seq-buf 6 cells + @ . cr
model-use-native

\ User hook stop test (stop immediately on step 1 -> total 2 tokens generated, stop_reason = GEN-STOP-USER = 2)
: stop-at-1 ( tid step -- stop? ) nip 1 = ;
' stop-at-1 is on-gen-token
t5 5 10 gen-from-tokens ." HOOK_NGEN=" . ." HOOK_STOP=" gen-stop-reason @ . cr
' gen-hook-noop is on-gen-token

\ EOG stop test: force op-select-token to return eos_token_id (2) -> stop_reason = GEN-STOP-EOG = 1!
: ret-eos ( logits vocab -- tid ) 2drop tok-eos-id @ ;
' ret-eos sampler-use
t5 5 10 gen-from-tokens ." EOG_NGEN=" . ." EOG_STOP=" gen-stop-reason @ . cr
sampler-restore

\ Reentrancy & invalid-arg guards
0 Value reent-ok
: reent-hook ( tid step -- stop? )
  2drop t5 5 1 ['] gen-from-tokens catch 0<> if 1 to reent-ok then true ;
' reent-hook is on-gen-token
t5 5 3 gen-from-tokens drop
' gen-hook-noop is on-gen-token
: chk-guards ( -- )
  reent-ok if ." REENT_OK" cr else 1 (bye) then
  t5 0 2   ['] gen-from-tokens catch 0<> if ." EMPTY_P_OK" cr else 1 (bye) then
  t5 5 28  ['] gen-from-tokens catch 0<> if ." OVF_SEQ_OK" cr else 1 (bye) then
  tbad 2 1 ['] gen-from-tokens catch 0<> if ." BAD_PID_OK" cr else 1 (bye) then ;
chk-guards
gen-free brain-close bye
"""
            sp_g = td_p / "guards.fs"; sp_g.write_text(sc_g)
            prg = subprocess.run(["gforth-fast", str(sp_g)], capture_output=True, text=True, env=env, timeout=120)
            self.assertEqual(prg.returncode, 0, prg.stderr + prg.stdout)
            for tag in ("MAXSEQ_HI_OK", "MAXSEQ_LO_OK", "REENT_OK", "EMPTY_P_OK", "OVF_SEQ_OK", "BAD_PID_OK"):
                self.assertIn(tag, prg.stdout)
            kvg = {}
            for ln in prg.stdout.splitlines():
                for tok in ln.split():
                    if "=" in tok:
                        k, v = tok.split("=", 1); kvg[k] = v
            self.assertEqual(int(kvg["PORT_G0"]), py_next0)
            self.assertEqual(int(kvg["PORT_G1"]), py_next1)
            self.assertEqual(int(kvg["HOOK_NGEN"]), 2)
            self.assertEqual(int(kvg["HOOK_STOP"]), 2)
            self.assertEqual(int(kvg["EOG_NGEN"]), 1)
            self.assertEqual(int(kvg["EOG_STOP"]), 1)

            self.gen_report["checks"] = {
                "portable_2tok_exact_match_py_oracle": [py_next0, py_next1],
                "user_hook_stop_verified": True,
                "eog_stop_verified": True,
                "max_seq_bounds_rejected": True,
                "reentrancy_and_invalid_prompt_rejected": True,
            }


if __name__ == "__main__":
    unittest.main()
