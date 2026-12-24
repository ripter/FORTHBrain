# R003.G.2D — Reproduction

Run from the canonical checkout with assignment scratch/cache environment:

```sh
cd ~/dev/FORTHBrain-public
export TMPDIR="$PWD/build/tmp/r003g2d"
export XDG_CACHE_HOME="$PWD/build/cache"
export FORTHBRAIN_LIBDIR="$PWD/build"
mkdir -p "$TMPDIR/pids"
make metal-build
E=experiments/r003g2d-metal-recurrent-gating-optimization

# 0. generated sources current (archived sources read-only)
python3 $E/tools/gen_tables.py --check
python3 $E/tools/extract_log_constants.py --check
python3 $E/tools/assemble_kernels.py --check
python3 $E/tools/assemble_production.py --check

# 1. inventory / baseline / numerical qualification
python3 $E/tools/baseline_profile.py
python3 $E/tools/run_kernel_qualification.py --tiny --out build/tmp/r003g2d/kq-tiny.json
python3 $E/tools/run_kernel_qualification.py --out $E/evidence/kernel-qualification.json
python3 $E/tools/verify_numerical_bounds.py

# 2. isolated candidate comparison
python3 $E/tools/run_isolated_bench.py

# 3. whole-model qualification (both models; 27B needs the 31.5 GB GGUF, opt-in for unit test)
python3 $E/tools/run_whole_model_qualification.py --models 08b 27b

# 4. whole-engine benchmark (run alone; owner llama-server untouched)
python3 $E/tools/run_whole_engine_bench.py --mode primary --workloads w3_short,card185,long512 --reps 3 --max-new 48
python3 $E/tools/run_whole_engine_bench.py --mode paired --workloads w3_short,card185 --reps 5 --paired-new 12
python3 $E/tools/run_whole_engine_bench.py --mode 08b --workloads w3_short --reps 3 --max-new 24
python3 $E/tools/run_whole_engine_bench.py --mode paired --paired-model 08b --workloads w3_short,card185 --reps 5 --paired-new 12

# 5. recalculation and charts
python3 $E/tools/recalc_results.py
python3 $E/tools/generate_charts.py

# 6. user-visible CLI and server smoke
python3 $E/tools/run_server_demo_g2d.py   # default: verified 27B loopback demo
printf '/max-tokens 8\n/graph 4\nWhat is the capital of France? Answer in one short sentence.\n/stats\n/quit\n' | \
  make metal-chat \
    METAL_MODEL=qwen38-27b METAL_GRAPH=4 METAL_WORKERS=10 METAL_BATCH=32 \
    METAL_CONTEXT=4096 METAL_KERNEL=q8opt METAL_GEMM=r002 METAL_ELEM=native \
    METAL_BF16_KERNEL=a7 METAL_REC_KERNEL=opt

# 7. focused regressions and archive integrity
python3 $E/tools/run_focused_regressions_g2d.py
python3 $E/tools/verify_archive_integrity.py
python3 -m unittest -v tests.test_metal_recurrent_gating_r003g2d
shasum -a 256 ~/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf
```

Selector switches / env flags:

| Goal | Make / CLI | Server / env |
|---|---|---|
| optimized strict recurrent gating (default) | `METAL_REC_KERNEL=opt` | `FORTHBRAIN_METAL_REC_KERNEL=opt` |
| corrected exact incumbent reference | `METAL_REC_KERNEL=inc` | `FORTHBRAIN_METAL_REC_KERNEL=inc` |
| alias `exact` | — | `FORTHBRAIN_METAL_REC_KERNEL=exact` |
| alias `optimized` | — | `FORTHBRAIN_METAL_REC_KERNEL=optimized` |

`/stats`, server banner/log-stats/`x_fb` and `metal-stats` report the effective
selector and device fallback/guard/certificate counters. Graph=2 remains the
Metal default; `q8opt`, optimized `vsum`, `a7` BF16 and CPU defaults are
unchanged.

Notes:
* The full qualification fixture set includes captured real activation triples
  under `evidence/fixtures/`; regenerate them with `forth/dump_gate_triples.fs`
  if needed (the archive copies are preserved).
* Whole-engine absolute throughput is shared-host dependent; keep raw logs and
  use the paired same-process ratios for optimization attribution.
* The exploratory 0.8B server probe (`DEMO_MODEL_TAG=08b`) is preserved under
  `evidence/failed-attempts/server-08b-prefix-mismatch/`; the default 27B
  server demo is the verified reuse/cancellation demonstration.
* `run_whole_model_qualification.py` accepts `--reuse-existing` to re-parse
  recorded logs; run without it for fresh qualification evidence.
* Captured real triple fixtures were recorded on the CPU path with prompt
  token IDs `760+i*37 mod 5000 +100`, 17 prompt tokens + 2 generated tokens.
