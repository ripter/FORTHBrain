# R003.G.2B — Reproduction

All commands run from `~/dev/FORTHBrain-public` (canonical repository, no
external worktrees). Set the approved repository-local environment:

```sh
cd ~/dev/FORTHBrain-public
export TMPDIR="$PWD/build/tmp/r003g2b"
export XDG_CACHE_HOME="$PWD/build/cache"
export FORTHBRAIN_LIBDIR="$PWD/build"
mkdir -p "$TMPDIR/pids"
```

Verify generated production sources and historical archive integrity:

```sh
python3 experiments/r003g2b-metal-q8-projection-optimization/tools/assemble_kernels.py --check
python3 experiments/r003g2b-metal-q8-projection-optimization/tools/assemble_production.py --check
python3 experiments/r003g2b-metal-q8-projection-optimization/tools/verify_archive_integrity.py
```

Inventory and baseline:

```sh
python3 experiments/r003g2b-metal-q8-projection-optimization/tools/model_inventory.py
python3 experiments/r003g2b-metal-q8-projection-optimization/tools/run_baseline_q8.py --batch-sweep
```

Candidate research / final isolated comparison:

```sh
python3 experiments/r003g2b-metal-q8-projection-optimization/tools/run_candidate_gemv.py \
  --out experiments/r003g2b-metal-q8-projection-optimization/evidence/gemv-candidates.json
python3 experiments/r003g2b-metal-q8-projection-optimization/tools/run_candidate_gemm.py
python3 experiments/r003g2b-metal-q8-projection-optimization/tools/run_gemm_confirm.py \
  --out experiments/r003g2b-metal-q8-projection-optimization/evidence/gemm-confirm-sweep.json
python3 experiments/r003g2b-metal-q8-projection-optimization/tools/run_final_isolated.py
```

Numerical qualification (projection-level, native CPU/independent/negative
controls + Forth selector/dispatch units):

```sh
python3 experiments/r003g2b-metal-q8-projection-optimization/tools/run_kernel_qualification.py
gforth experiments/r003g2b-metal-q8-projection-optimization/forth/qualify-q8opt-units.fs
```

Whole-model qualification both models (requires models in `~/dev/localGGUF/`,
shared host; ~5 minutes):

```sh
python3 experiments/r003g2b-metal-q8-projection-optimization/tools/run_whole_model_qualification.py \
  --models 08b 27b
```

Whole-engine benchmark (rotated 3 reps for 55/166/547; 1 rep for 1352;
2 rotated reps for 0.8B; ~20-30 minutes under shared-host contention):

```sh
python3 experiments/r003g2b-metal-q8-projection-optimization/tools/run_whole_engine_bench_q8.py \
  --suite all --reps-primary 3 --long-reps 1
```

Profile and category recalculation:

```sh
python3 experiments/r003g2b-metal-q8-projection-optimization/tools/run_graph4_profiles_g2b.py
python3 experiments/r003g2b-metal-q8-projection-optimization/tools/recalc_profile_categories_g2b.py
python3 experiments/r003g2b-metal-q8-projection-optimization/tools/recalc_performance_analysis.py
python3 experiments/r003g2b-metal-q8-projection-optimization/tools/generate_charts_r003g2b.py
```

CLI / OpenAI-compatible server demonstration:

```sh
python3 experiments/r003g2b-metal-q8-projection-optimization/tools/run_server_demo_g2b.py
```

Focused regressions (existing selected suites + new R003.G.2B tests):

```sh
python3 experiments/r003g2b-metal-q8-projection-optimization/tools/run_focused_regressions_g2b.py
```

Interactive CLI example (27B graph=4, q8opt default; `METAL_KERNEL=opt`
selects the incumbent Q8 kernel):

```sh
printf '/max-tokens 8\n/graph 4\nWhat is the capital of France? Answer in one short sentence.\n/stats\n/quit\n' | \
  make metal-chat \
    METAL_MODEL=qwen38-27b \
    METAL_GRAPH=4 \
    METAL_WORKERS=10 \
    METAL_BATCH=32 \
    METAL_CONTEXT=4096 \
    METAL_KERNEL=q8opt \
    METAL_GEMM=r002 \
    METAL_ELEM=native
```

Model identity check (27B expected size 31,457,991,680, SHA-256
`af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`; see
`evidence/model-identity.json`).

Notes: the host has an owner-operated `llama-server`; do not terminate it.
Shared-host GPU state changes absolute isolated times (see
`BENCHMARK-METHODOLOGY.md`); paired ratios are the decision metric. No
external worktrees/clones were created.
