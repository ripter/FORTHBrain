# R003.G.2C — Reproduction

All commands run from the canonical checkout with the assignment's scratch
environment; the 27B steps need
`~/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf` (read-only) and roughly 30 GB of
free page cache.

```sh
cd ~/dev/FORTHBrain-public
export TMPDIR="$PWD/build/tmp/r003g2c" XDG_CACHE_HOME="$PWD/build/cache" FORTHBRAIN_LIBDIR="$PWD/build"
make metal-build
E=experiments/r003g2c-metal-bf16-projection-optimization

# 0. generated sources are current (read-only assembly from archived modules)
python3 $E/tools/assemble_kernels.py --check
python3 $E/tools/assemble_production.py --check

# 1. inventory and numerical contract (CPU only, seconds)
python3 $E/tools/bf16_inventory.py
python3 $E/tools/verify_contract_reference.py

# 2. kernel qualification (reduced durable form ~1 min; full ~17 min)
python3 $E/tools/run_kernel_qualification.py --tiny --out build/tmp/r003g2c/kq-tiny.json
python3 $E/tools/run_kernel_qualification.py            # writes evidence/kernel-qualification.json

# 3. whole-model qualification (both models; 27B ~30 min)
python3 $E/tools/run_whole_model_qualification.py --models 08b 27b

# 4. isolated incumbent-vs-a7 comparison (paired A/B, final kernel)
python3 $E/tools/run_candidates_bf16.py \
  --out $E/evidence/isolated/final-isolated-b1-b7.json \
  --shapes attn_q,attn_k,attn_v --batches 1,2,4,7 --cands a6,a7 --rounds 3 --target-ms 8
python3 $E/tools/run_candidates_bf16.py \
  --out $E/evidence/isolated/final-isolated-b8-b32.json \
  --shapes attn_q,attn_k,attn_v --batches 8,16,19,32 --cands a6,a6b4,a7 --rounds 3 --target-ms 8

# 5. whole-engine comparison (start only when no other assignment job is running)
python3 $E/tools/run_whole_engine_bench.py --mode primary --workloads w3_short,card185,long512 --reps 3
python3 $E/tools/run_whole_engine_bench.py --mode paired  --workloads w3_short,card185 --reps 5

# 6. recalculation and charts
python3 $E/tools/recalc_results.py
python3 $E/tools/generate_charts.py

# 7. user-visible demonstration
printf '/max-tokens 8\n/graph 4\nWhat is the capital of France? Answer in one short sentence.\n/stats\n/quit\n' | \
  make metal-chat METAL_MODEL=qwen38-27b METAL_GRAPH=4 METAL_WORKERS=10 METAL_BATCH=32 \
    METAL_CONTEXT=4096 METAL_KERNEL=q8opt METAL_GEMM=r002 METAL_ELEM=native METAL_BF16_KERNEL=a7
python3 $E/tools/run_server_demo_g2c.py

# 8. focused regressions, archive integrity, model identity
python3 $E/tools/run_focused_regressions_g2c.py
python3 $E/tools/verify_archive_integrity.py
shasum -a 256 ~/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf
```

## Selector switches

| goal | CLI / make | server / env |
|---|---|---|
| optimized strict BF16 (default) | `METAL_BF16_KERNEL=a7` | `FORTHBRAIN_METAL_BF16_KERNEL=a7` |
| incumbent reference | `METAL_BF16_KERNEL=inc` | `FORTHBRAIN_METAL_BF16_KERNEL=inc` |
| a7 for Q decode too (diagnostic) | `METAL_BF16_KERNEL=a7all` | `FORTHBRAIN_METAL_BF16_KERNEL=a7all` |

`/stats`, the server banner/log-stats and `x_fb` report the effective
`bf16_kernel`, `bf16_a7_calls`, `bf16_a7_fallbacks` and the device-measured
`bf16_req_l2_rows` / `bf16_req_l3_rows`.

## Notes

* The Forth drivers (`forth/qualify-bf16-kernel-selectors.fs`,
  `forth/bench-driver-bf16.fs`, `forth/bench-paired-driver-bf16.fs`) are
  generated from the archived R003.G.2B drivers by
  `tools/make_selectors_driver.py` and `tools/make_bench_drivers.py`; the
  archived files are never modified.
* `forth/dbg-graph2.fs` + `tools/dbg_compare_graph2.py` are the debug pair used
  to investigate the graph=2 encoder-binding defect (not part of production).
* The kernel qualification compiles the merged production shader plus the
  candidate file; the production backend compiles the merged
  `metal/kernels.metal`.
* Whole-engine numbers depend on shared-host state; run step 5 alone and keep
  every raw sample (the runner never deletes outliers).
