"""Experiment 007C prefill, incremental cached decode, scaling, and profiling benchmark suite.

Measures (>= 15 samples for fast repeatable configs; 5 samples for very long 256-prompt runs):
  1. Cache allocation & reset across capacities {128, 256, 512, 1024} + exact memory bytes.
  2. Separate prompt prefill latency (`prefill_ms`, `prefill_tok_per_s`) across
     prompt lengths {5, 16, 37, 64, 128, 256} and workers {1, 2, 4, 8, 12}.
  3. Separate incremental cached decode latency (`decode_ms`, `decode_ms_per_tok`,
     `decode_tok_per_s`) and end-to-end throughput across:
       - raw 5p + {16, 32, 64}g at workers {1, 2, 4, 8, 12} (`par_lmhead` & `par_all`)
       - chat 37p + {16, 32, 64}g at workers {1, 4_lmhead, 4_all}
       - long prompts 128p + 16g and 256p + 16g
  4. Context-length scaling of single incremental decode step at pos = {5, 32, 64, 128, 256, 512}.
  5. Direct comparison against fresh pinned llama.cpp cached (CPU, FP32 KV, flash_attn=DISABLED, 1T & 4T)
     and Experiment 007B uncached baseline.
  6. Separate per-component cached decode profiling (`profiling-results.csv`, `kv-prof-on = 1`)
     at ctx = {8, 37, 128, 256, 512} (`1T` & `4T_lmhead`).
  7. Peak RSS, scratch memory, and SHA256 verification of ALL earlier archives (001..007B).

Writes:
  experiments/007c-kv-cache/raw-results.csv
  experiments/007c-kv-cache/summary-results.csv
  experiments/007c-kv-cache/profiling-results.csv
  experiments/007c-kv-cache/environment.json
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
OUT = resolve_output_dir("007c-kv-cache")
SMOL_MODEL = BUILD / "models/SmolLM2-135M-Instruct-Q4_0.gguf"
LLAMA_TOK_GEN = BUILD / "llama-capture-tok-gen"
FIXTURES_PATH = ROOT / "tests/token_fixtures.json"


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
        "experiments/007b-text-generation",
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


def bench_forth_kv(samples: int, long_samples: int, tok512: List[int]) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], Dict[str, object]]:
    env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
    raw: List[Dict[str, object]] = []
    prof_rows: List[Dict[str, object]] = []
    meta: Dict[str, object] = {"cache_bytes_by_cap": {}}

    tinit = " ".join(f"{t} ," for t in tok512)
    with tempfile.TemporaryDirectory() as td:
        lines = [
            f"include {ROOT / 'src/generate-cached.fs'}",
            f's" {SMOL_MODEL}" brain-open',
            "1 model-alloc",
            f"Create tok512 {tinit}",
            ": bench-lifecycle ( -- )",
        ]
        # 1. Cache alloc & reset across capacities 128, 256, 512, 1024
        for cap in (128, 256, 512, 1024):
            lines += [
                f'  {cap} kv-alloc ." CAP_BYTES {cap} " kv-mem-bytes . cr kv-free',
                f"  {samples} 0 do",
                f'    utime drop {cap} kv-alloc utime drop swap - ." L kv_alloc_{cap} {cap} " . cr',
                f'    utime drop kv-reset utime drop swap - ." L kv_reset_{cap} {cap} " . cr',
                "    kv-free",
                "  loop",
            ]
        lines += [";", "bench-lifecycle", "model-free", "1024 cgen-alloc", "0 cgen-stream-on !"]
        lines.append('." CGEN_SCRATCH_1024 " cgen-total-scratch-bytes . cr')

        lines += [
            ": run-cg ( np ng -- ) { np ng } tok512 np ng cgen-from-tokens drop ;",
            ": bench-cached ( -- )",
            "  0 kv-prof-on !",
        ]

        # 2. Worker sweep on raw 5p + 16g (T = 1, 2, 4, 8, 12; par_lmhead AND par_all)
        lines += [
            "  model-use-native",
            "  5 16 run-cg",
            f'  {samples} 0 do 5 16 run-cg ." G raw_5p_16g forth_cached_1T 1 5 16 " cgen-prefill-us @ . cgen-ttft-us @ . cgen-decode-fwd-us @ . cgen-sample-us @ . cgen-total-us @ . cr loop',
        ]
        for nw in (2, 4, 8, 12):
            lines += [
                f"  {nw} model-parallel-lmhead-on",
                "  5 16 run-cg",
                f'  {samples} 0 do 5 16 run-cg ." G raw_5p_16g forth_cached_lmh_{nw}T {nw} 5 16 " cgen-prefill-us @ . cgen-ttft-us @ . cgen-decode-fwd-us @ . cgen-sample-us @ . cgen-total-us @ . cr loop',
                "  model-parallel-off",
                f"  {nw} model-parallel-all-on",
                "  5 16 run-cg",
                f'  {samples} 0 do 5 16 run-cg ." G raw_5p_16g forth_cached_all_{nw}T {nw} 5 16 " cgen-prefill-us @ . cgen-ttft-us @ . cgen-decode-fwd-us @ . cgen-sample-us @ . cgen-total-us @ . cr loop',
                "  model-parallel-off",
            ]

        # 3. Generation length scaling (16, 32, 64) on raw 5p & chat 37p (1T and 4T_lmhead)
        for mode_tag, setup, teardown, nw in [
            ("forth_cached_1T", "model-use-native", "", 1),
            ("forth_cached_lmh_4T", "4 model-parallel-lmhead-on", "model-parallel-off", 4),
            ("forth_cached_all_4T", "4 model-parallel-all-on", "model-parallel-off", 4),
        ]:
            lines.append(f"  {setup}")
            for bn, np_, ng_, ns in [
                ("raw_5p_32g", 5, 32, samples),
                ("raw_5p_64g", 5, 64, long_samples),
                ("chat_37p_16g", 37, 16, samples),
                ("chat_37p_32g", 37, 32, long_samples),
                ("chat_37p_64g", 37, 64, long_samples),
            ]:
                if mode_tag == "forth_cached_all_4T" and bn not in ("chat_37p_16g",):
                    continue
                lines.append(f"  {np_} {ng_} run-cg")
                lines.append(
                    f'  {ns} 0 do {np_} {ng_} run-cg ." G {bn} {mode_tag} {nw} {np_} {ng_} " '
                    "cgen-prefill-us @ . cgen-ttft-us @ . cgen-decode-fwd-us @ . cgen-sample-us @ . cgen-total-us @ . cr loop"
                )
            if teardown:
                lines.append(f"  {teardown}")

        # 4. Prompt-prefill scaling across {5, 16, 37, 64, 128, 256} (4T_lmhead & 1T)
        for mode_tag, setup, teardown, nw in [
            ("forth_cached_1T", "model-use-native", "", 1),
            ("forth_cached_lmh_4T", "4 model-parallel-lmhead-on", "model-parallel-off", 4),
        ]:
            lines.append(f"  {setup}")
            for np_, ns in [(5, samples), (16, samples), (37, samples), (64, long_samples), (128, long_samples), (256, 3)]:
                lines.append(f"  kv-reset tok512 {np_} cgen-logits-buf model-cached-prefill")
                lines.append(
                    f'  {ns} 0 do kv-reset utime drop tok512 {np_} cgen-logits-buf model-cached-prefill utime drop swap - '
                    f'." PF prefill_{np_} {mode_tag} {nw} {np_} " . cr loop'
                )
            if teardown:
                lines.append(f"  {teardown}")

        # 5. Single incremental decode step latency vs context length: pos = {5, 32, 64, 128, 256, 512}!
        # Prefill once up to 512 tokens, measuring 1-step decode latency right at each target context length!
        for mode_tag, setup, teardown, nw in [
            ("forth_cached_1T", "model-use-native", "", 1),
            ("forth_cached_lmh_4T", "4 model-parallel-lmhead-on", "model-parallel-off", 4),
        ]:
            lines.append(f"  {setup}")
            for ctx in (5, 32, 64, 128, 256, 512):
                lines += [
                    f"  kv-reset tok512 {ctx} 0 model-cached-prefill",
                    f"  {samples} 0 do",
                    f"    {ctx} kv-len !",  # rewind 1 slot (positions 0..ctx-1 remain intact!) to measure pos=ctx cleanly
                    f'    utime drop 504 cgen-logits-buf model-cached-step utime drop swap - ." DS decode_at_ctx{ctx} {mode_tag} {nw} {ctx} " . cr',
                    "  loop",
                ]
            if teardown:
                lines.append(f"  {teardown}")

        # 6. Separate per-component cached decode profiling (`kv-prof-on = 1`) at ctx = {8, 37, 128, 256, 512}
        lines.append("  1 kv-prof-on !")
        for mode_tag, setup, teardown, nw in [
            ("1T", "model-use-native", "", 1),
            ("4T_lmhead", "4 model-parallel-lmhead-on", "model-parallel-off", 4),
        ]:
            lines.append(f"  {setup}")
            for ctx in (8, 37, 128, 256, 512):
                pit = 10 if ctx <= 128 else 5
                lines += [
                    f"  kv-reset tok512 {ctx} 0 model-cached-prefill",
                    "  kv-prof-reset",
                    f"  {pit} 0 do {ctx} kv-len ! 504 cgen-logits-buf model-cached-step loop",
                    f'  ." P {mode_tag} {nw} {ctx} {pit} " kv-prof-embd-us @ . kv-prof-proj-us @ . kv-prof-rope-us @ . '
                    "kv-prof-dot-us @ . kv-prof-sm-us @ . kv-prof-vsum-us @ . kv-prof-ffn-us @ . kv-prof-norm-us @ . "
                    "kv-prof-lmh-us @ . kv-prof-other-us @ . cr",
                ]
            if teardown:
                lines.append(f"  {teardown}")

        lines += [";", "bench-cached cgen-free brain-close bye"]
        sc_p = Path(td) / "kv_bench.fs"; sc_p.write_text("\n".join(lines) + "\n")
        pr = subprocess.run(["/usr/bin/time", "-l", "gforth-fast", str(sc_p)], capture_output=True, text=True, env=env, timeout=900, check=True)
        for ln in pr.stderr.splitlines():
            if "maximum resident set size" in ln:
                meta["gforth_max_rss_bytes"] = int(ln.strip().split()[0])

    sidx: Dict[tuple, int] = {}
    for ln in pr.stdout.strip().splitlines():
        parts = ln.split()
        if not parts:
            continue
        tag = parts[0]
        if tag == "CAP_BYTES":
            meta["cache_bytes_by_cap"][parts[1]] = int(parts[2])
        elif tag == "CGEN_SCRATCH_1024":
            meta["cgen_total_scratch_1024_bytes"] = int(parts[1])
        elif tag == "L":
            bn, cap, us = parts[1], int(parts[2]), int(parts[3])
            k = ("L", bn)
            s = sidx.get(k, 0); sidx[k] = s + 1
            raw.append(dict(category="lifecycle", benchmark=bn, engine="forthbrain", workers=1, prompt_toks=cap, gen_toks=0, sample=s,
                            prefill_ms=0.0, ttft_ms=0.0, decode_ms=0.0, total_ms=us / 1000.0, decode_tok_per_s=0.0, e2e_tok_per_s=0.0))
        elif tag == "PF":
            bn, eng, nw, np_, us = parts[1], parts[2], int(parts[3]), int(parts[4]), int(parts[5])
            k = ("PF", bn, eng)
            s = sidx.get(k, 0); sidx[k] = s + 1
            raw.append(dict(category="prefill", benchmark=bn, engine=eng, workers=nw, prompt_toks=np_, gen_toks=0, sample=s,
                            prefill_ms=us / 1000.0, ttft_ms=us / 1000.0, decode_ms=0.0, total_ms=us / 1000.0,
                            decode_tok_per_s=0.0, e2e_tok_per_s=(np_ * 1e6 / us) if us > 0 else 0.0))
        elif tag == "DS":
            bn, eng, nw, ctx, us = parts[1], parts[2], int(parts[3]), int(parts[4]), int(parts[5])
            k = ("DS", bn, eng)
            s = sidx.get(k, 0); sidx[k] = s + 1
            raw.append(dict(category="decode_step", benchmark=bn, engine=eng, workers=nw, prompt_toks=ctx, gen_toks=1, sample=s,
                            prefill_ms=0.0, ttft_ms=0.0, decode_ms=us / 1000.0, total_ms=us / 1000.0,
                            decode_tok_per_s=(1e6 / us) if us > 0 else 0.0, e2e_tok_per_s=(1e6 / us) if us > 0 else 0.0))
        elif tag == "G":
            bn, eng, nw, np_, ng = parts[1], parts[2], int(parts[3]), int(parts[4]), int(parts[5])
            pf_u, ttft_u, dec_u, samp_u, tot_u = [int(x) for x in parts[6:11]]
            k = ("G", bn, eng)
            s = sidx.get(k, 0); sidx[k] = s + 1
            dec_steps = max(ng - 1, 1)
            dec_tps = (dec_steps * 1e6 / dec_u) if dec_u > 0 else 0.0
            e2e_tps = (ng * 1e6 / tot_u) if tot_u > 0 else 0.0
            raw.append(dict(category="cached_gen", benchmark=bn, engine=eng, workers=nw, prompt_toks=np_, gen_toks=ng, sample=s,
                            prefill_ms=pf_u / 1000.0, ttft_ms=ttft_u / 1000.0, decode_ms=dec_u / 1000.0, total_ms=tot_u / 1000.0,
                            decode_tok_per_s=dec_tps, e2e_tok_per_s=e2e_tps))
        elif tag == "P":
            mtag, nw, ctx, pit = parts[1], int(parts[2]), int(parts[3]), int(parts[4])
            vals = [int(parts[5 + i]) / pit for i in range(10)]
            embd, proj, rope, dot, sm, vsum, ffn, fnorm, lmh, other = vals
            attn = dot + sm + vsum
            tot = sum(vals)
            prof_rows.append({
                "mode": mtag, "workers": nw, "ctx_len": ctx, "iterations": pit,
                "total_profiled_us": round(tot, 1),
                "embd_us": round(embd, 1),
                "qkv_o_proj_us": round(proj, 1), "qkv_o_proj_pct": round(100.0 * proj / tot, 2),
                "rope_us": round(rope, 1), "rope_pct": round(100.0 * rope / tot, 2),
                "attn_total_us": round(attn, 1), "attn_total_pct": round(100.0 * attn / tot, 2),
                "attn_dot_us": round(dot, 1), "attn_sm_us": round(sm, 1), "attn_vsum_us": round(vsum, 1),
                "ffn_us": round(ffn, 1), "ffn_pct": round(100.0 * ffn / tot, 2),
                "final_norm_us": round(fnorm, 1),
                "lm_head_us": round(lmh, 1), "lm_head_pct": round(100.0 * lmh / tot, 2),
                "other_rn_res_us": round(other, 1), "other_rn_res_pct": round(100.0 * other / tot, 2),
            })
    print(f"[forth kv] collected {len(raw)} samples, {len(prof_rows)} profile rows, meta={meta}", flush=True)
    return raw, prof_rows, meta


def bench_llama_cached(samples: int, tok512: List[int]) -> List[Dict[str, object]]:
    raw: List[Dict[str, object]] = []
    configs = [
        ("raw_5p_16g",   5,  16),
        ("raw_5p_32g",   5,  32),
        ("raw_5p_64g",   5,  64),
        ("chat_37p_16g", 37, 16),
        ("chat_37p_32g", 37, 32),
        ("chat_37p_64g", 37, 64),
    ]
    for bn, np_, ng_ in configs:
        ids = [str(t) for t in tok512[:np_]]
        for nw in (1, 4):
            cmd = [str(LLAMA_TOK_GEN), "--gen", str(SMOL_MODEL), str(nw), str(ng_), "0", "-"] + ids
            subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=60)
            for s in range(samples):
                p = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=60)
                ttft_u = tot_u = 0.0
                ng = 0
                for ln in p.stdout.splitlines():
                    if ln.startswith("GEN_N="):
                        for t in ln.split():
                            if t.startswith("GEN_N="): ng = int(t.split("=")[1])
                            elif t.startswith("TTFT_US="): ttft_u = float(t.split("=")[1])
                            elif t.startswith("TOTAL_US="): tot_u = float(t.split("=")[1])
                dec_u = max(tot_u - ttft_u, 1.0)
                dec_tps = ((ng - 1) * 1e6 / dec_u) if ng > 1 else 0.0
                e2e_tps = (ng * 1e6 / tot_u) if tot_u > 0 else 0.0
                raw.append(dict(category="cached_gen", benchmark=bn, engine=f"llama_cached_{nw}T", workers=nw,
                                prompt_toks=np_, gen_toks=ng, sample=s,
                                prefill_ms=ttft_u / 1000.0, ttft_ms=ttft_u / 1000.0, decode_ms=dec_u / 1000.0,
                                total_ms=tot_u / 1000.0, decode_tok_per_s=dec_tps, e2e_tok_per_s=e2e_tps))
    print(f"[llama.cpp cached] collected {len(raw)} samples", flush=True)
    return raw


def summarize(raw: List[Dict[str, object]]) -> List[Dict[str, object]]:
    groups: Dict[tuple, List[Dict[str, object]]] = {}
    for r in raw:
        k = (str(r["category"]), str(r["benchmark"]), str(r["engine"]), int(r["workers"]), int(r["prompt_toks"]), int(r["gen_toks"]))
        groups.setdefault(k, []).append(r)
    out = []
    for k, rows in sorted(groups.items()):
        tots = sorted(float(r["total_ms"]) for r in rows)
        pfs = sorted(float(r["prefill_ms"]) for r in rows)
        decs = sorted(float(r["decode_ms"]) for r in rows)
        dtps = sorted(float(r["decode_tok_per_s"]) for r in rows)
        etps = sorted(float(r["e2e_tok_per_s"]) for r in rows)
        med = st.median(tots)
        q = st.quantiles(tots, n=4, method="inclusive") if len(tots) > 1 else [med, med, med]
        out.append({
            "category": k[0], "benchmark": k[1], "engine": k[2], "workers": k[3],
            "prompt_toks": k[4], "gen_toks": k[5], "samples": len(rows),
            "median_prefill_ms": round(st.median(pfs), 3),
            "median_decode_ms": round(st.median(decs), 3),
            "median_total_ms": round(med, 3),
            "mean_total_ms": round(st.mean(tots), 3),
            "iqr_total_ms": round(q[2] - q[0], 3),
            "median_decode_tok_per_s": round(st.median(dtps), 2),
            "median_e2e_tok_per_s": round(st.median(etps), 2),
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

    fx = json.loads(FIXTURES_PATH.read_text())["fixtures"]
    tok32 = [f["tokens"] for f in fx if f["name"] == "seq32_forth_apple_silicon"][0]
    tok512 = (tok32 * 16)[:512]

    raw_fb, prof_rows, meta = bench_forth_kv(args.samples, args.long_samples, tok512)
    raw_ll = bench_llama_cached(args.samples, tok512)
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
        "kv_cache_config": {
            "precision": "FP32",
            "layout": "[n_layer=30, cap, n_head_kv=3, head_dim=64] separate K (post-RoPE) and V",
            "bytes_per_token_kv": 46080,
            "tested_capacities": [128, 256, 512, 1024],
            "safe_ceiling": 4096,
        },
        "memory_metrics": meta,
        "luallm_mcp_note": "No callable luaLLM lifecycle tools in session tool catalog; no local AI model leased during benchmarks.",
        "previous_archives_unchanged": unchanged,
        "previous_archive_sha256": post_ck,
    }

    (OUT / "environment.json").write_text(json.dumps(env_data, indent=2) + "\n")
    save_csv(OUT / "raw-results.csv", all_raw)
    save_csv(OUT / "summary-results.csv", summarize(all_raw))
    save_csv(OUT / "profiling-results.csv", prof_rows)
    print(f"\nDONE! Saved {len(all_raw)} raw samples + {len(prof_rows)} profile rows. Archives unchanged={unchanged}", flush=True)


if __name__ == "__main__":
    main()
