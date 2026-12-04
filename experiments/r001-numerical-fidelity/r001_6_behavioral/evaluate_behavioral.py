#!/usr/bin/env python3
"""Milestone R001.6 — Behavioral Significance Evaluation.

Compares FORTHBrain precision-preserving vs FORTHBrain reference-compatible vs
pinned CPU llama.cpp on the predeclared 5-prompt suite (conversation, factual,
arithmetic, programming, longer contextual continuation):
  - Full 5-prompt evaluation on Qwen3.5-0.8B (teacher-forced log-probs, next-token
    distributions TV/KL, greedy token IDs, decoded text, objective checks).
  - Bounded 3-prompt objective evaluation on Qwen3.8-27B comparing fast native
    precision-preserving (bf16-act-preserve + binary64 rmsnorm) vs 009I.2B.4
    native hybrid (bf16-act-reference + ggml rmsnorm) vs pinned llama.cpp.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[3]
SMALL = Path("/Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf")
TARGET = Path("/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf")
LLAMA_GEN = REPO / "build/llama-generate-qwen35"
GFORTH = shutil.which("gforth-fast") or shutil.which("gforth")
OUT = REPO / "build/r001_6"
OUT.mkdir(parents=True, exist_ok=True)
SUITE_PATH = Path(__file__).resolve().parent / "prompt_suite.json"


def stable_log_softmax(logits: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    x = logits.astype(np.float64)
    m = float(np.max(x))
    s = x - m
    lse = math.log(float(np.sum(np.exp(s))))
    lp = s - lse
    return np.exp(lp), lp


def dist_metrics(cand: np.ndarray, ref: np.ndarray) -> Dict[str, Any]:
    pr, lpr = stable_log_softmax(ref)
    pc, lpc = stable_log_softmax(cand)
    tv = float(0.5 * np.sum(np.abs(pc - pr)))
    kl_rc = float(np.sum(pr * (lpr - lpc) + (pc - pr)))
    kl_cr = float(np.sum(pc * (lpc - lpr) + (pr - pc)))
    ic = np.argsort(-cand.astype(np.float64))
    ir = np.argsort(-ref.astype(np.float64))
    return {
        "max_abs": float(np.max(np.abs(cand.astype(np.float64) - ref.astype(np.float64)))),
        "tv": tv,
        "kl_ref_cand": kl_rc,
        "kl_cand_ref": kl_cr,
        "top1_cand": int(ic[0]),
        "top1_ref": int(ir[0]),
        "top1_margin_cand": float(cand[ic[0]] - cand[ic[1]]),
        "top1_margin_ref": float(ref[ir[0]] - ref[ir[1]]),
        "top5_set_equal": set(int(i) for i in ic[:5]) == set(int(i) for i in ir[:5]),
    }


def serialize_prompt(p: Dict[str, Any]) -> str:
    if p["format"] == "chat":
        return (
            f"<|im_start|>user\n{p['user_text']}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
    return p["raw_text"]


def objective_score(check: str | None, text: str) -> bool | None:
    if check is None:
        return None
    low = text.lower()
    if check == "contains_paris":
        return "paris" in low
    if check == "contains_1591":
        return "1591" in low
    if check == "contains_slice_reverse":
        return "[::-1]" in text
    return None


def tokenize_with_forth(model: Path, prompt_text: str) -> List[int]:
    pf = OUT / "tmp_prompt.txt"
    sf = OUT / "tmp_tok.fs"
    pf.write_text(prompt_text, encoding="utf-8")
    req_m = str((REPO / "src/qwen35-model.fs").resolve())
    req_t = str((REPO / "src/tokenizer.fs").resolve())
    code = f"""require {req_m}
require {req_t}
: run-tok
  s" {model}" brain-open
  tok-init
  s" {pf}" r/o bin open-file throw {{ fd }}
  fd file-size throw drop {{ sz }}
  sz allocate throw {{ pbuf }}
  pbuf sz fd read-file throw drop
  fd close-file throw
  256 cells allocate throw {{ ids }}
  pbuf sz ids 256 true false tok-encode {{ nt }}
  ." TOK_IDS=" nt 0 ?do ids i cells + @ . loop cr
  ids free throw pbuf free throw tok-free brain-close ;
run-tok bye
"""
    sf.write_text(code)
    env = os.environ.copy()
    env["FORTHBRAIN_PORTABLE_CORE"] = "1"
    env["XDG_CACHE_HOME"] = str((REPO / "build/gforth-cache-r001").resolve())
    proc = subprocess.run([GFORTH, str(sf)], env=env, check=True, capture_output=True, text=True)
    for line in proc.stdout.splitlines():
        if line.startswith("TOK_IDS="):
            return [int(x) for x in line.split("=", 1)[1].strip().split()]
    raise RuntimeError(f"Failed to tokenize: {proc.stdout}\n{proc.stderr}")


def run_forth_gen_and_tf(
    model: Path,
    tag: str,
    prompt_ids: List[int],
    setup_forth: str,
    use_native_load: bool,
    max_new: int,
    eog: int,
    is_27b: bool,
) -> Dict[str, Any]:
    out_dir = OUT / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    tf_logits_f = out_dir / "tf_logits.f32"
    first_logits_f = out_dir / "first_logits.f32"
    text_f = out_dir / "gen_text.txt"

    n_p = len(prompt_ids)
    tok_init = " ".join(f"{t} pids {i} cells + !" for i, t in enumerate(prompt_ids))
    req_m = str((REPO / "src/qwen35-model.fs").resolve())
    req_t = str((REPO / "src/tokenizer.fs").resolve())
    req_s = str((REPO / "src/sampler.fs").resolve())
    val27 = "q35m-validate-target-27b" if is_27b else ""

    code = f"""require {req_m}
require {req_t}
require {req_s}
Create pids {n_p} cells allot
: init-pids {tok_init} ;
init-pids
s" {model}" brain-open
{val27}
q35m-init
tok-init
{setup_forth}
{n_p + max_new + 16} q35m-alloc
q35m-reset
q35m-vocab 4 * allocate throw Value lbuf
s" {tf_logits_f}" w/o bin create-file throw Value tfd
s" {first_logits_f}" w/o bin create-file throw Value ffd
s" {text_f}" w/o bin create-file throw Value txtfd
Create genids {max_new} cells allot
Create tbuf 4096 allot
Variable ngen 0 ngen !
: go
  {n_p} 0 do
    pids i cells + @ lbuf q35m-step
    lbuf q35m-vocab 4 * tfd write-file throw
  loop
  lbuf q35m-vocab 4 * ffd write-file throw
  {max_new} 0 do
    lbuf q35m-vocab sample-greedy dup
    genids ngen @ cells + !
    1 ngen +!
    dup {eog} = if drop leave then
    lbuf q35m-step
  loop
  genids ngen @ tbuf 4096 false tok-decode
  tbuf swap txtfd write-file throw
  ." GEN_IDS=" ngen @ 0 ?do genids i cells + @ . loop cr
  txtfd close-file throw
  ffd close-file throw
  tfd close-file throw
  lbuf free throw tok-free q35m-free brain-close ;
go bye
"""
    script_f = out_dir / "run.fs"
    script_f.write_text(code)
    env = os.environ.copy()
    env["XDG_CACHE_HOME"] = str((REPO / "build/gforth-cache-r001").resolve())
    env["FORTHBRAIN_LIBDIR"] = str((REPO / "build").resolve())
    if use_native_load:
        env.pop("FORTHBRAIN_PORTABLE_CORE", None)
    else:
        env["FORTHBRAIN_PORTABLE_CORE"] = "1"
    t0 = time.perf_counter()
    proc = subprocess.run([GFORTH, str(script_f)], env=env, check=True, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    gen_ids: List[int] = []
    for line in proc.stdout.splitlines():
        if line.startswith("GEN_IDS="):
            s = line.split("=", 1)[1].strip()
            gen_ids = [int(x) for x in s.split()] if s else []
    gen_text = text_f.read_text(encoding="utf-8", errors="replace")
    tf_logits = np.fromfile(tf_logits_f, dtype=np.float32).reshape(n_p, -1)
    # Compute teacher-forced log-probs of prompt[1..n_p-1] given prompt[0..n_p-2]
    tf_lps = []
    for i in range(n_p - 1):
        _, lp = stable_log_softmax(tf_logits[i])
        tf_lps.append(float(lp[prompt_ids[i + 1]]))
    return {
        "wall_s": round(dt, 3),
        "gen_ids": gen_ids,
        "gen_text": gen_text,
        "tf_mean_logprob": float(np.mean(tf_lps)) if tf_lps else 0.0,
        "tf_logprobs": tf_lps,
        "first_logits_path": str(first_logits_f),
        "tf_logits_path": str(tf_logits_f),
    }


def run_llama_gen(model: Path, tag: str, prompt_ids: List[int], max_new: int) -> Dict[str, Any]:
    out_dir = OUT / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    gen_logits_f = out_dir / "llama_gen_logits.f32"
    tf_logits_f = out_dir / "llama_tf_logits.f32"
    env = os.environ.copy()
    env["LLAMA_GEN_STEP"] = "1"
    env["LLAMA_GEN_LOGITS"] = str(gen_logits_f)
    # 1. Greedy generation
    t0 = time.perf_counter()
    p_gen = subprocess.run(
        [str(LLAMA_GEN), str(model), "greedy", str(max_new), *[str(x) for x in prompt_ids]],
        env=env, check=True, capture_output=True, text=True,
    )
    dt = time.perf_counter() - t0
    gen_ids: List[int] = []
    pieces = bytearray()
    for line in p_gen.stdout.splitlines():
        if line.startswith("GEN_TOKENS="):
            s = line.split("=", 1)[1].strip()
            gen_ids = [int(x) for x in s.split(",") if x] if s else []
        elif line.startswith("PIECE_HEX="):
            h = line.split("=", 1)[1].strip()
            if h:
                pieces.extend(bytes.fromhex(h))
    # Strip trailing EOG token text if llama printed piece for EOG
    gen_text = pieces.decode("utf-8", errors="replace").replace("<|im_end|>", "")
    # 2. Forced logits for teacher-forced log-probs
    env2 = os.environ.copy()
    env2["LLAMA_GEN_STEP"] = "1"
    env2.pop("LLAMA_GEN_LOGITS", None)
    subprocess.run(
        [str(LLAMA_GEN), str(model), "forced", str(tf_logits_f), *[str(x) for x in prompt_ids]],
        env=env2, check=True, capture_output=True, text=True,
    )
    n_p = len(prompt_ids)
    tf_logits = np.fromfile(tf_logits_f, dtype=np.float32).reshape(n_p, -1)
    tf_lps = []
    for i in range(n_p - 1):
        _, lp = stable_log_softmax(tf_logits[i])
        tf_lps.append(float(lp[prompt_ids[i + 1]]))
    first_logits = tf_logits[-1]
    first_logits_f = out_dir / "llama_first_logits.f32"
    first_logits.tofile(first_logits_f)
    return {
        "wall_s": round(dt, 3),
        "gen_ids": gen_ids,
        "gen_text": gen_text,
        "tf_mean_logprob": float(np.mean(tf_lps)) if tf_lps else 0.0,
        "tf_logprobs": tf_lps,
        "first_logits_path": str(first_logits_f),
        "tf_logits_path": str(tf_logits_f),
    }


def main() -> None:
    suite = json.loads(SUITE_PATH.read_text())
    max_new = suite["sampling"]["max_new_tokens"]
    eog = suite["sampling"]["stop_token_id"]
    results: Dict[str, Any] = {
        "experiment": "R001.6",
        "sampling": suite["sampling"],
        "qwen_0_8b": {},
        "qwen_27b_bounded": {},
    }

    # =========================================================================
    # 1. Qwen3.5-0.8B: all 5 predeclared prompts across Precision, RefCompat, llama.cpp
    # =========================================================================
    print("=== QWEN3.5-0.8B (5 PREDECLARED PROMPTS) ===")
    for p in suite["prompts"]:
        pid = p["id"]
        text = serialize_prompt(p)
        toks = tokenize_with_forth(SMALL, text)
        print(f"\nPrompt {pid} ({len(toks)} tokens): {toks}")

        r_llama = run_llama_gen(SMALL, f"08b_{pid}_llama", toks, max_new)
        r_prec = run_forth_gen_and_tf(
            SMALL, f"08b_{pid}_precision", toks,
            "q35m-use-portable bf16-act-preserve", False, max_new, eog, False,
        )
        r_refc = run_forth_gen_and_tf(
            SMALL, f"08b_{pid}_refcompat", toks,
            "q35m-use-reference-compatible", False, max_new, eog, False,
        )

        ref_fl = np.fromfile(r_llama["first_logits_path"], dtype=np.float32)
        prec_fl = np.fromfile(r_prec["first_logits_path"], dtype=np.float32)
        refc_fl = np.fromfile(r_refc["first_logits_path"], dtype=np.float32)

        def first_div(a: List[int], b: List[int]) -> int | None:
            for i in range(min(len(a), len(b))):
                if a[i] != b[i]:
                    return i
            return None if len(a) == len(b) else min(len(a), len(b))

        entry = {
            "category": p["category"],
            "serialized_prompt": text,
            "prompt_token_ids": toks,
            "objective_check": p["objective_check"],
            "llama_cpp": {
                "gen_ids": r_llama["gen_ids"],
                "gen_text": r_llama["gen_text"],
                "tf_mean_logprob": r_llama["tf_mean_logprob"],
                "objective_pass": objective_score(p["objective_check"], r_llama["gen_text"]),
                "wall_s": r_llama["wall_s"],
            },
            "forth_precision_preserving": {
                "gen_ids": r_prec["gen_ids"],
                "gen_text": r_prec["gen_text"],
                "tf_mean_logprob": r_prec["tf_mean_logprob"],
                "tf_max_logprob_abs_diff_vs_llama": float(np.max(np.abs(np.array(r_prec["tf_logprobs"]) - np.array(r_llama["tf_logprobs"])))),
                "first_token_dist_vs_llama": dist_metrics(prec_fl, ref_fl),
                "exact_greedy_match_vs_llama": r_prec["gen_ids"] == r_llama["gen_ids"],
                "first_divergence_step_vs_llama": first_div(r_prec["gen_ids"], r_llama["gen_ids"]),
                "objective_pass": objective_score(p["objective_check"], r_prec["gen_text"]),
                "wall_s": r_prec["wall_s"],
            },
            "forth_reference_compatible": {
                "gen_ids": r_refc["gen_ids"],
                "gen_text": r_refc["gen_text"],
                "tf_mean_logprob": r_refc["tf_mean_logprob"],
                "tf_max_logprob_abs_diff_vs_llama": float(np.max(np.abs(np.array(r_refc["tf_logprobs"]) - np.array(r_llama["tf_logprobs"])))),
                "first_token_dist_vs_llama": dist_metrics(refc_fl, ref_fl),
                "exact_greedy_match_vs_llama": r_refc["gen_ids"] == r_llama["gen_ids"],
                "first_divergence_step_vs_llama": first_div(r_refc["gen_ids"], r_llama["gen_ids"]),
                "objective_pass": objective_score(p["objective_check"], r_refc["gen_text"]),
                "wall_s": r_refc["wall_s"],
            },
            "precision_vs_refcompat_exact_greedy_match": r_prec["gen_ids"] == r_refc["gen_ids"],
        }
        results["qwen_0_8b"][pid] = entry
        print(f"  llama.cpp : obj={entry['llama_cpp']['objective_pass']} text={entry['llama_cpp']['gen_text']!r}")
        print(f"  precision : obj={entry['forth_precision_preserving']['objective_pass']} match_llama={entry['forth_precision_preserving']['exact_greedy_match_vs_llama']} TV={entry['forth_precision_preserving']['first_token_dist_vs_llama']['tv']:.3e} tf_dLP={entry['forth_precision_preserving']['tf_max_logprob_abs_diff_vs_llama']:.3e} text={entry['forth_precision_preserving']['gen_text']!r}")
        print(f"  refcompat : obj={entry['forth_reference_compatible']['objective_pass']} match_llama={entry['forth_reference_compatible']['exact_greedy_match_vs_llama']} TV={entry['forth_reference_compatible']['first_token_dist_vs_llama']['tv']:.3e} tf_dLP={entry['forth_reference_compatible']['tf_max_logprob_abs_diff_vs_llama']:.3e} text={entry['forth_reference_compatible']['gen_text']!r}")

    # =========================================================================
    # 2. Bounded Qwen3.8-27B check (3 objective prompts: factual, arithmetic, programming)
    #    Comparing fast native precision-preserving (bf16-act-preserve + binary64 rmsnorm)
    #    vs 009I.2B.4 native hybrid (bf16-act-reference + ggml rmsnorm) vs pinned llama.cpp
    # =========================================================================
    print("\n=== QWEN3.8-27B BOUNDED CHECK (3 OBJECTIVE PROMPTS, max_new=16) ===")
    for p in suite["prompts"]:
        if p["id"] not in ("p2_factual", "p3_arithmetic", "p4_programming"):
            continue
        pid = p["id"]
        text = serialize_prompt(p)
        toks = tokenize_with_forth(TARGET, text)
        print(f"\n27B Prompt {pid} ({len(toks)} tokens): {toks}")

        r_llama = run_llama_gen(TARGET, f"27b_{pid}_llama", toks, 12)
        r_prec = run_forth_gen_and_tf(
            TARGET, f"27b_{pid}_precision_fast", toks,
            "bf16-act-preserve q35m-use-rmsnorm-portable q35m-use-silu-portable q35m-use-l2-portable q35m-use-ssm-gates-portable q35m-use-sigmoid-mul-portable",
            True, 12, eog, True,
        )
        r_hyb = run_forth_gen_and_tf(
            TARGET, f"27b_{pid}_hybrid_009i2b4", toks,
            "bf16-act-reference q35m-use-rmsnorm-ggml",
            True, 12, eog, True,
        )

        ref_fl = np.fromfile(r_llama["first_logits_path"], dtype=np.float32)
        prec_fl = np.fromfile(r_prec["first_logits_path"], dtype=np.float32)
        hyb_fl = np.fromfile(r_hyb["first_logits_path"], dtype=np.float32)

        entry = {
            "category": p["category"],
            "serialized_prompt": text,
            "prompt_token_ids": toks,
            "objective_check": p["objective_check"],
            "llama_cpp": {
                "gen_ids": r_llama["gen_ids"],
                "gen_text": r_llama["gen_text"],
                "tf_mean_logprob": r_llama["tf_mean_logprob"],
                "objective_pass": objective_score(p["objective_check"], r_llama["gen_text"]),
                "wall_s": r_llama["wall_s"],
            },
            "forth_precision_preserving_fast": {
                "gen_ids": r_prec["gen_ids"],
                "gen_text": r_prec["gen_text"],
                "tf_mean_logprob": r_prec["tf_mean_logprob"],
                "tf_max_logprob_abs_diff_vs_llama": float(np.max(np.abs(np.array(r_prec["tf_logprobs"]) - np.array(r_llama["tf_logprobs"])))),
                "first_token_dist_vs_llama": dist_metrics(prec_fl, ref_fl),
                "exact_greedy_match_vs_llama": r_prec["gen_ids"] == r_llama["gen_ids"],
                "objective_pass": objective_score(p["objective_check"], r_prec["gen_text"]),
                "wall_s": r_prec["wall_s"],
            },
            "forth_009i2b4_native_hybrid": {
                "gen_ids": r_hyb["gen_ids"],
                "gen_text": r_hyb["gen_text"],
                "tf_mean_logprob": r_hyb["tf_mean_logprob"],
                "tf_max_logprob_abs_diff_vs_llama": float(np.max(np.abs(np.array(r_hyb["tf_logprobs"]) - np.array(r_llama["tf_logprobs"])))),
                "first_token_dist_vs_llama": dist_metrics(hyb_fl, ref_fl),
                "exact_greedy_match_vs_llama": r_hyb["gen_ids"] == r_llama["gen_ids"],
                "objective_pass": objective_score(p["objective_check"], r_hyb["gen_text"]),
                "wall_s": r_hyb["wall_s"],
            },
        }
        results["qwen_27b_bounded"][pid] = entry
        print(f"  27B llama : obj={entry['llama_cpp']['objective_pass']} text={entry['llama_cpp']['gen_text']!r}")
        print(f"  27B prec  : obj={entry['forth_precision_preserving_fast']['objective_pass']} match_llama={entry['forth_precision_preserving_fast']['exact_greedy_match_vs_llama']} TV={entry['forth_precision_preserving_fast']['first_token_dist_vs_llama']['tv']:.3e} text={entry['forth_precision_preserving_fast']['gen_text']!r}")
        print(f"  27B hyb   : obj={entry['forth_009i2b4_native_hybrid']['objective_pass']} match_llama={entry['forth_009i2b4_native_hybrid']['exact_greedy_match_vs_llama']} TV={entry['forth_009i2b4_native_hybrid']['first_token_dist_vs_llama']['tv']:.3e} text={entry['forth_009i2b4_native_hybrid']['gen_text']!r}")

    out_json = Path(__file__).resolve().parent / "r001_6_results.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nWrote {out_json}")


if __name__ == "__main__":
    main()
