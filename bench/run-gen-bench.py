"""Experiment 007B tokenizer, sampling, and uncached autoregressive generation benchmarks.

Measures (15 samples for micro-ops; 15 samples for short generation; 5 samples for
longer 37+16 uncached chat generation — explicitly justified by ~4.5s/run uncached cost):
  1. Tokenizer initialization (`tok-init` + `tok-free`) & index memory (`tok-mem-usage`).
  2. Encoding & decoding latency across short (5 tok), chat (37 tok), and long (131 tok) texts.
  3. Sampling latency (`sample-greedy`, `sample-prob` top_k=40, `sample-prob` top_k=0) on 49,152 vocab.
  4. Uncached autoregressive generation (TTFT, total latency, uncached tok/s, per-step latency):
       - Short raw prompt ("The capital of France is", 5 prompt + 16 gen tokens) at 1T, 4T_lmhead, 4T_all.
       - Chat prompt ("What is the capital of France?", 37 prompt + 16 gen tokens) at 1T, 4T_all.
     Plus comparable pinned llama.cpp (both UNCACHED and CACHED clearly labeled!) at 1T & 4T.
  5. Total scratch memory (`gen-total-scratch-bytes`) & Gforth peak RSS + SHA256 archive check.

Writes:
  experiments/007b-text-generation/raw-results.csv
  experiments/007b-text-generation/summary-results.csv
  experiments/007b-text-generation/environment.json
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics as st
import subprocess
import sys
import tempfile
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.output_paths import resolve_output_dir
BUILD = ROOT / "build"
OUT = resolve_output_dir("007b-text-generation")
SMOL_MODEL = BUILD / "models/SmolLM2-135M-Instruct-Q4_0.gguf"
LLAMA_TOK_GEN = BUILD / "llama-capture-tok-gen"


def sha256_file(path: Path) -> str | None:
    if not path.exists() or path.is_dir():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def archive_checksums() -> Dict[str, str]:
    out = {}
    for d in (
        "experiments/001-dot-product",
        "experiments/001a-validation",
        "experiments/002-quantized-dot-product",
        "experiments/003-matrix-vector",
        "experiments/003a-parallel-gemv",
        "experiments/004-interactive-programmability",
        "experiments/005-gguf-loading",
        "experiments/006-transformer-block",
        "experiments/007-model-forward",
        "experiments/007a-model-optimization",
    ):
        p = ROOT / d
        if p.exists():
            for f in sorted(p.iterdir()):
                if f.is_file():
                    out[f"{d}/{f.name}"] = sha256_file(f) or ""
    return out


def run_cmd(cmd: List[str]) -> str:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        return (p.stdout + p.stderr).strip()
    except Exception as exc:
        return f"error: {exc}"


def bench_forth(samples: int, long_samples: int) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
    raw: List[Dict[str, object]] = []
    meta: Dict[str, object] = {}

    long_txt = "a" * 200 + "   " + "ab" * 80
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        lp = td_p / "long.txt"; lp.write_text(long_txt)
        sc = f"""include {ROOT / 'src/generate.fs'}
s" {SMOL_MODEL}" brain-open
: bench-tok-init ( -- )
  tok-init ." TOK_MEM " tok-mem-usage . cr tok-free
  {samples} 0 do
    utime drop tok-init utime drop swap - ." M tok_init 1 1 0 " . cr tok-free
  loop ;
bench-tok-init

128 gen-alloc
." GEN_SCRATCH_128 " gen-total-scratch-bytes . cr
0 gen-stream-on !

16384 allocate throw constant tbuf
16384 cells allocate throw constant ibuf
16384 allocate throw constant dbuf
s" {lp}" r/o open-file throw dup >r tbuf 16384 r@ read-file throw r> close-file throw constant long-len

: bench-tok-samp ( -- )
  \\ Encode & decode benchmarks (short=5 tok, chat=37 tok, long=131 tok)
  {samples} 0 do
    utime drop 200 0 do s" The capital of France is" ibuf 256 0 0 tok-encode drop loop utime drop swap -
    ." M tok_encode_short5 200 1 5 " . cr
  loop
  s" The capital of France is" ibuf 256 0 0 tok-encode { "{ n5 }" }
  {samples} 0 do
    utime drop 500 0 do ibuf n5 dbuf 1024 0 tok-decode drop loop utime drop swap -
    ." M tok_decode_short5 500 1 5 " . cr
  loop

  0 0 s" What is the capital of France?" true gen-fmt-buf GEN-FMT-CAP chat-format-smollm2 { "{ clen }" }
  {samples} 0 do
    utime drop 50 0 do gen-fmt-buf clen ibuf 256 1 0 tok-encode drop loop utime drop swap -
    ." M tok_encode_chat37 50 1 37 " . cr
  loop
  gen-fmt-buf clen ibuf 256 1 0 tok-encode { "{ n37 }" }
  {samples} 0 do
    utime drop 200 0 do ibuf n37 dbuf 2048 0 tok-decode drop loop utime drop swap -
    ." M tok_decode_chat37 200 1 37 " . cr
  loop

  {samples} 0 do
    utime drop 5 0 do tbuf long-len ibuf 1024 0 0 tok-encode drop loop utime drop swap -
    ." M tok_encode_long131 5 1 131 " . cr
  loop

  \\ Seed real logits into gen-logits-buf via 1 forward pass, then benchmark sampling!
  s" The capital of France is" 1 generate-raw drop
  {samples} 0 do
    utime drop 50 0 do gen-logits-buf model-vocab-size sample-greedy drop loop utime drop swap -
    ." M sample_greedy_49k 50 1 1 " . cr
  loop
  40 0.8e 0.95e sampler-use-prob
  {samples} 0 do
    utime drop 10 0 do gen-logits-buf model-vocab-size sample-prob drop loop utime drop swap -
    ." M sample_prob_k40_p95 10 1 1 " . cr
  loop
  0 0.8e 0.95e sampler-use-prob
  {samples} 0 do
    utime drop 3 0 do gen-logits-buf model-vocab-size sample-prob drop loop utime drop swap -
    ." M sample_prob_k0_full 3 1 1 " . cr
  loop
  sampler-use-greedy ;
bench-tok-samp

: bench-gen ( -- )
  \\ 1. Short raw prompt (5 prompt + 16 gen tokens, uncached) at 1T, 4T_lmhead, 4T_all
  model-use-native
  s" The capital of France is" 16 generate-raw drop
  {samples} 0 do
    s" The capital of France is" 16 generate-raw drop
    ." G raw_5p_16g forth_uncached_1T 1 5 16 " gen-encode-us @ . gen-ttft-us @ . gen-total-us @ . gen-fwd-us @ . gen-sample-us @ . gen-decode-us @ . cr
  loop

  4 model-parallel-lmhead-on
  s" The capital of France is" 16 generate-raw drop
  {samples} 0 do
    s" The capital of France is" 16 generate-raw drop
    ." G raw_5p_16g forth_uncached_4T_lmh 4 5 16 " gen-encode-us @ . gen-ttft-us @ . gen-total-us @ . gen-fwd-us @ . gen-sample-us @ . gen-decode-us @ . cr
  loop
  model-parallel-off

  4 model-parallel-all-on
  s" The capital of France is" 16 generate-raw drop
  {samples} 0 do
    s" The capital of France is" 16 generate-raw drop
    ." G raw_5p_16g forth_uncached_4T_all 4 5 16 " gen-encode-us @ . gen-ttft-us @ . gen-total-us @ . gen-fwd-us @ . gen-sample-us @ . gen-decode-us @ . cr
  loop
  \\ Also print per-step latency growth for step 0..15 (seq=5..20)
  ." STEPS_RAW_4T " 16 0 do gen-step-us i cells + @ . loop cr
  model-parallel-off

  \\ 2. Chat prompt (37 prompt + 16 gen tokens, uncached) at 1T and 4T_all ({long_samples} samples)
  model-use-native
  s" What is the capital of France?" 16 generate-chat drop
  {long_samples} 0 do
    s" What is the capital of France?" 16 generate-chat drop
    ." G chat_37p_16g forth_uncached_1T 1 37 16 " gen-encode-us @ . gen-ttft-us @ . gen-total-us @ . gen-fwd-us @ . gen-sample-us @ . gen-decode-us @ . cr
  loop

  4 model-parallel-all-on
  s" What is the capital of France?" 16 generate-chat drop
  {long_samples} 0 do
    s" What is the capital of France?" 16 generate-chat drop
    ." G chat_37p_16g forth_uncached_4T_all 4 37 16 " gen-encode-us @ . gen-ttft-us @ . gen-total-us @ . gen-fwd-us @ . gen-sample-us @ . gen-decode-us @ . cr
  loop
  ." STEPS_CHAT_4T " 16 0 do gen-step-us i cells + @ . loop cr
  model-parallel-off ;
bench-gen
dbuf free throw ibuf free throw tbuf free throw gen-free brain-close bye
"""
        sp = td_p / "gen_bench.fs"; sp.write_text(sc)
        pr = subprocess.run(["/usr/bin/time", "-l", "gforth-fast", str(sp)], capture_output=True, text=True, env=env, timeout=600, check=True)
        for ln in pr.stderr.splitlines():
            if "maximum resident set size" in ln:
                meta["gforth_max_rss_bytes"] = int(ln.strip().split()[0])

    sidx: Dict[tuple, int] = {}
    for ln in pr.stdout.strip().splitlines():
        parts = ln.split()
        if not parts:
            continue
        if parts[0] == "TOK_MEM":
            meta["tok_index_bytes"] = int(parts[1])
        elif parts[0] == "GEN_SCRATCH_128":
            meta["gen_total_scratch_128_bytes"] = int(parts[1])
        elif parts[0] == "STEPS_RAW_4T":
            meta["step_us_raw_5p_16g_4T"] = [int(x) for x in parts[1:]]
        elif parts[0] == "STEPS_CHAT_4T":
            meta["step_us_chat_37p_16g_4T"] = [int(x) for x in parts[1:]]
        elif parts[0] == "M":
            bn, it, nw, ntok, us = parts[1], int(parts[2]), int(parts[3]), int(parts[4]), int(parts[5])
            k = (bn, nw)
            s = sidx.get(k, 0); sidx[k] = s + 1
            raw.append(dict(
                category="micro_tok_samp", benchmark=bn, engine="forthbrain", workers=nw,
                prompt_toks=ntok, gen_toks=0, sample=s,
                ttft_ms=0.0, total_ms=(us / it) / 1000.0, tok_per_s=0.0,
            ))
        elif parts[0] == "G":
            bn, eng, nw, np_, ng = parts[1], parts[2], int(parts[3]), int(parts[4]), int(parts[5])
            enc_u, ttft_u, tot_u, fwd_u, samp_u, dec_u = [int(x) for x in parts[6:12]]
            k = (bn, eng, nw)
            s = sidx.get(k, 0); sidx[k] = s + 1
            raw.append(dict(
                category="generation", benchmark=bn, engine=eng, workers=nw,
                prompt_toks=np_, gen_toks=ng, sample=s,
                ttft_ms=ttft_u / 1000.0, total_ms=tot_u / 1000.0,
                tok_per_s=(ng * 1e6 / tot_u) if tot_u > 0 else 0.0,
            ))
    print(f"[forth] collected {len(raw)} samples; meta keys={list(meta.keys())}", flush=True)
    return raw, meta


def bench_llama_gen(samples: int) -> List[Dict[str, object]]:
    raw: List[Dict[str, object]] = []
    default_sys = "You are a helpful AI assistant named SmolLM, trained by Hugging Face"
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        sf = td_p / "s.txt"; sf.write_text(default_sys)
        uf = td_p / "u.txt"; uf.write_text("What is the capital of France?")
        cp = subprocess.run([str(LLAMA_TOK_GEN), "--chat", str(SMOL_MODEL), str(sf), str(uf), "1"], capture_output=True, text=True, check=True)
        chat_ids = [x for ln in cp.stdout.splitlines() if ln.startswith("CHAT_IDS=") for x in ln[9:].split(",") if x]
        raw_ids = ["504", "3575", "282", "4649", "314"]

        for bn, ids in [("raw_5p_16g", raw_ids), ("chat_37p_16g", chat_ids)]:
            for uncached, label in [(1, "llama_uncached"), (0, "llama_cached")]:
                for nw in (1, 4):
                    cmd = [str(LLAMA_TOK_GEN), "--gen", str(SMOL_MODEL), str(nw), "16", str(uncached), "-"] + ids
                    subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=60)
                    ns = samples if (uncached == 0 or bn == "raw_5p_16g") else 5
                    for s in range(ns):
                        p = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=60)
                        ttft_u = tot_u = 0.0
                        ng = 0
                        for ln in p.stdout.splitlines():
                            if ln.startswith("GEN_N="):
                                for t in ln.split():
                                    if t.startswith("GEN_N="): ng = int(t.split("=")[1])
                                    elif t.startswith("TTFT_US="): ttft_u = float(t.split("=")[1])
                                    elif t.startswith("TOTAL_US="): tot_u = float(t.split("=")[1])
                        raw.append(dict(
                            category="generation", benchmark=bn, engine=f"{label}_{nw}T", workers=nw,
                            prompt_toks=len(ids), gen_toks=ng, sample=s,
                            ttft_ms=ttft_u / 1000.0, total_ms=tot_u / 1000.0,
                            tok_per_s=(ng * 1e6 / tot_u) if tot_u > 0 else 0.0,
                        ))
    print(f"[llama.cpp] collected {len(raw)} generation samples", flush=True)
    return raw


def summarize(raw: List[Dict[str, object]]) -> List[Dict[str, object]]:
    groups: Dict[tuple, List[Dict[str, object]]] = {}
    for r in raw:
        k = (str(r["category"]), str(r["benchmark"]), str(r["engine"]), int(r["workers"]), int(r["prompt_toks"]), int(r["gen_toks"]))
        groups.setdefault(k, []).append(r)
    out = []
    for k, rows in sorted(groups.items()):
        tots = sorted(float(r["total_ms"]) for r in rows)
        ttfts = sorted(float(r["ttft_ms"]) for r in rows)
        tps = sorted(float(r["tok_per_s"]) for r in rows)
        med = st.median(tots)
        q = st.quantiles(tots, n=4, method="inclusive") if len(tots) > 1 else [med, med, med]
        out.append({
            "category": k[0], "benchmark": k[1], "engine": k[2], "workers": k[3],
            "prompt_toks": k[4], "gen_toks": k[5], "samples": len(rows),
            "median_ttft_ms": round(st.median(ttfts), 4),
            "median_total_ms": round(med, 4),
            "min_total_ms": round(tots[0], 4),
            "max_total_ms": round(tots[-1], 4),
            "iqr_total_ms": round(q[2] - q[0], 4),
            "median_tok_per_s": round(st.median(tps), 2),
        })
    return out


def save_csv(path: Path, rows: List[Dict[str, object]]):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=15)
    ap.add_argument("--long-samples", type=int, default=5)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    pre_ck = archive_checksums()

    raw_fb, meta = bench_forth(args.samples, args.long_samples)
    raw_ll = bench_llama_gen(args.samples)
    all_raw = raw_fb + raw_ll

    post_ck = archive_checksums()
    unchanged = (pre_ck == post_ck)
    if not unchanged:
        raise RuntimeError("Earlier experiment archives changed!")

    env_data = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": run_cmd(["git", "rev-parse", "HEAD"]),
        "primary_coding_model": "openrouter/google/gemini-4-neon",
        "macos_version": run_cmd(["sw_vers"]),
        "cpu_brand": run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "hw_memsize_bytes": int(run_cmd(["sysctl", "-n", "hw.memsize"]) or 0),
        "hw_ncpu": int(run_cmd(["sysctl", "-n", "hw.ncpu"]) or 0),
        "gforth_version": run_cmd(["gforth", "--version"]),
        "clang_version": run_cmd(["clang", "--version"]),
        "power_batt": run_cmd(["pmset", "-g", "batt"]),
        "power_therm": run_cmd(["pmset", "-g", "therm"]),
        "ggml_pinned_revision": "fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3",
        "reference_model": str(SMOL_MODEL),
        "reference_model_sha256": sha256_file(SMOL_MODEL),
        "tokenizer_config": {"model": "gpt2", "pre": "smollm", "vocab_size": 49152, "merges": 48900, "special_tokens": 17},
        "generation_limits": {"default_max_seq": 128, "hard_max_seq": 256, "mode": "uncached_full_recompute"},
        "memory_and_steps": meta,
        "luallm_mcp_note": "No callable luaLLM lifecycle tools in session tool catalog; no local AI model leased during benchmarks.",
        "previous_archives_unchanged": unchanged,
        "previous_archive_sha256": post_ck,
    }

    (OUT / "environment.json").write_text(json.dumps(env_data, indent=2) + "\n")
    save_csv(OUT / "raw-results.csv", all_raw)
    save_csv(OUT / "summary-results.csv", summarize(all_raw))
    print(f"\nDONE! Saved {len(all_raw)} raw samples. Archives unchanged={unchanged}", flush=True)


if __name__ == "__main__":
    main()
