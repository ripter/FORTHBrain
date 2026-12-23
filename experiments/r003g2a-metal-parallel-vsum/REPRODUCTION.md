# R003.G.2A — Reproduction

Run from repository root `~/dev/FORTHBrain-public` (models read-only in
`~/dev/localGGUF/`). All scratch/process records stay under
`build/tmp/r003g2a/`; shared caches under `build/cache/`.

```sh
export TMPDIR="$PWD/build/tmp/r003g2a"
export XDG_CACHE_HOME="$PWD/build/cache"
export FORTHBRAIN_LIBDIR="$PWD/build"
export FORTHBRAIN_GFORTH="$HOME/local/gforth-1.0.2/bin/gforth-fast"

# 0. Generated source assembly and model identity
python3 experiments/r003g2a-metal-parallel-vsum/tools/assemble_kernels.py --check
python3 experiments/r003g2a-metal-parallel-vsum/tools/assemble_production.py --check
python3 experiments/r003g2a-metal-parallel-vsum/tools/verify_models.py

# 1. Milestone 1 — reproduce R003.G.1 diagnostic result
python3 experiments/r003g2a-metal-parallel-vsum/tools/run_diagnostic_reproduction.py

# 2. Milestone 2 — production kernel qualification + Forth stack/resource
python3 experiments/r003g2a-metal-parallel-vsum/tools/run_vsum_qualification.py
$FORTHBRAIN_GFORTH experiments/r003g2a-metal-parallel-vsum/forth/qualify-vsum-kernel.fs

# 3. Milestone 4 — whole-model qualification (0.8B + 27B)
python3 experiments/r003g2a-metal-parallel-vsum/tools/run_whole_model_qualification.py \
  --models 08b 27b

# 4. Milestone 5.1 — isolated production kernel benchmark
python3 experiments/r003g2a-metal-parallel-vsum/tools/run_isolated_vsum_bench.py

# 5. Milestone 5.2 — whole-engine benchmark
#    (08B was run bounded; 27B primary rotated; 27B other fresh points)
python3 experiments/r003g2a-metal-parallel-vsum/tools/run_whole_engine_bench.py \
  --suite 08b
python3 experiments/r003g2a-metal-parallel-vsum/tools/run_whole_engine_bench.py \
  --suite 27b-primary --reps-primary 3
python3 experiments/r003g2a-metal-parallel-vsum/tools/run_whole_engine_bench.py \
  --suite 27b-other
python3 experiments/r003g2a-metal-parallel-vsum/tools/model_vsum_schedule.py

# 6. Milestone 5.4 — whole-engine profile and before/after categories
python3 experiments/r003g2a-metal-parallel-vsum/tools/run_graph4_profiles_g2a.py
python3 experiments/r003g2a-metal-parallel-vsum/tools/recalc_profile_categories_g2a.py

# 7. Performance analysis and charts
python3 experiments/r003g2a-metal-parallel-vsum/tools/recalc_performance_analysis.py
python3 experiments/r003g2a-metal-parallel-vsum/tools/generate_charts_r003g2a.py

# 8. Focused regressions and archive integrity
python3 experiments/r003g2a-metal-parallel-vsum/tools/run_focused_regressions_g2a.py
python3 experiments/r003g2a-metal-parallel-vsum/tools/verify_archive_integrity.py

# 9. Milestone 6 — real 27B CLI and OpenAI-compatible server demo
printf '/max-tokens 8\n/graph 4\nWhat is the capital of France? Answer in one short sentence.\n/quit\n' | \
  make metal-chat METAL_MODEL=qwen38-27b METAL_GRAPH=4 METAL_WORKERS=10 \
    METAL_BATCH=32 METAL_CONTEXT=4096 METAL_GEMM=r002 METAL_ELEM=native
python3 experiments/r003g2a-metal-parallel-vsum/tools/run_server_demo_g2a.py
```

Notes:
- `run_vsum_qualification.py` also supports `--quick` (used by the durable
  test); the full run covers all 71 structured cases + 46 sequential steps.
- `run_whole_engine_bench.py` records owned child PIDs under
  `build/tmp/r003g2a/pids/` and writes raw logs under
  `experiments/r003g2a-metal-parallel-vsum/evidence/bench-whole/`.
- Historical archive files are read-only; `verify_archive_integrity.py`
  checks every pre-existing file under `experiments/` against starting commit
  `983e5e5` by SHA-256.
- The server demo uses loopback port 18641 and records owned server/child
  PIDs; owner-operated services (e.g. port 8080) are never touched.
