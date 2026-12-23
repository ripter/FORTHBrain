# R003.G.1 — Reproduction Commands

Run from repository root `~/dev/FORTHBrain-public` with models read-only in
`~/dev/localGGUF/`. The diagnostic profile bridge and scratch files are built
under gitignored `build/tmp/r003g1/`; all commands use tracked tool scripts.

```sh
export TMPDIR="$PWD/build/tmp/r003g1"
export XDG_CACHE_HOME="$PWD/build/cache"
export FORTHBRAIN_GFORTH="$HOME/local/gforth-1.0.2/bin/gforth-fast"

# 0. Host/model identity and methodology evidence
python3 experiments/r003g1-metal-performance-characterization/tools/host_conditions.py \
  --hardware --out experiments/r003g1-metal-performance-characterization/evidence/host-baseline.json
python3 experiments/r003g1-metal-performance-characterization/tools/model_identity.py
python3 experiments/r003g1-metal-performance-characterization/tools/run_sustained_probe.py \
  --duration-s 30 --pause-s 15 --post-pause-calls 80
python3 experiments/r003g1-metal-performance-characterization/tools/verify_archived_baseline.py

# 1. Fresh rotated baseline campaign (FORTHBrain CPU R002 + Metal g2/g3/g4)
python3 experiments/r003g1-metal-performance-characterization/tools/run_baseline_campaign.py \
  --models 08b 27b --reps 3 --long-reps 2 --log-prefix baseline
python3 experiments/r003g1-metal-performance-characterization/tools/run_llamacpp_comparison_r003g1.py \
  --models 08b 27b --reps 3 --max-new 48
python3 experiments/r003g1-metal-performance-characterization/tools/recalc_summary.py
python3 experiments/r003g1-metal-performance-characterization/tools/summarize_host_campaign.py

# 2. Build diagnostic profile bridge and verify profiling invariance (both models)
python3 experiments/r003g1-metal-performance-characterization/tools/run_profiling_invariance.py

# 3. Whole-engine profile sessions and isolated production-kernel timing
python3 experiments/r003g1-metal-performance-characterization/tools/run_isolated_kernel_bench.py \
  --out experiments/r003g1-metal-performance-characterization/evidence/isolated-kernels.json --reps 7
python3 experiments/r003g1-metal-performance-characterization/tools/run_whole_engine_profiles.py
python3 experiments/r003g1-metal-performance-characterization/tools/build_whole_engine_profile.py

# 4. Strict-vs-native fidelity cost and strict-tax attribution
python3 experiments/r003g1-metal-performance-characterization/tools/run_fidelity_cost.py \
  --out experiments/r003g1-metal-performance-characterization/evidence/fidelity-cost.json --reps 7
python3 experiments/r003g1-metal-performance-characterization/tools/build_fidelity_tax_share.py

# 5. Practical device streaming bandwidth and logical traffic analysis
python3 experiments/r003g1-metal-performance-characterization/tools/run_bandwidth_analysis.py \
  --out experiments/r003g1-metal-performance-characterization/evidence/bandwidth-analysis.json

# 6. Root-cause analysis, roadmap/scenarios, charts
python3 experiments/r003g1-metal-performance-characterization/tools/build_root_cause_analysis.py
python3 experiments/r003g1-metal-performance-characterization/tools/build_roadmap.py
python3 experiments/r003g1-metal-performance-characterization/tools/build_scenarios.py
python3 experiments/r003g1-metal-performance-characterization/tools/generate_charts_r003g1.py

# 7. Focused validation and archive integrity
python3 experiments/r003g1-metal-performance-characterization/tools/run_focused_regressions.py
python3 experiments/r003g1-metal-performance-characterization/tools/verify_archive_integrity.py
```

Note: benchmark and profile drivers record owned child PIDs through
`tools/bench-pids.py` under `build/tmp/r003g1/pids/`; no owner-operated process
or port is touched. Profile-driver logs include `PROF`, `KPROF` and optional
timeline CSV under `evidence/profile/`. The profile bridge is generated from
the archived production `bridge.m` by `tools/build_profile_bridge.py`; the
archived file itself is never modified.
