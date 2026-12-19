# 012E probes — reproducibility

Run from the repository root on the documented environment: Apple Silicon
`arm64`, Gforth `1.0.2` (`gforth-fast`), `TERM=xterm-256color`,
`OPENBLAS_NUM_THREADS=1`, native libraries built by `sh bench/build-engine.sh`
(`FORTHBRAIN_LIBDIR=$PWD/build`), and the pinned reference tools under `build/`.
Model paths are supplied through the public environment variables and are not
literal host paths in this archive:

- `FORTHBRAIN_SMOLLM2` — `SmolLM2-135M-Instruct-Q4_0.gguf`
  (91,893,088 B, SHA-256 `bcc3af2849ad6095af57e9b5cd43775256efdc66e306acb529172f92d0c04b03`)
- `FORTHBRAIN_QWEN35_08B` — `Qwen3.5-0.8B-UD-Q8_K_XL.gguf`
  (1,186,443,520 B, SHA-256 `167183aecc0735359970e977c21a88c7d69112be06aa5d2df27c0d2a23662805`)
- `FORTHBRAIN_QWEN38_27B` — `Qwen3.8-27B-UD-Q8_K_XL.gguf`
  (31,457,991,680 B, SHA-256 `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`)

## Key commands

```sh
# 1. Full discovered broad regression with all three supported models configured
python3 -m unittest discover -s tests -p 'test_*.py' -v > build/tmp/012e/raw/broad-012e.log 2>&1
python3 experiments/012e-alpha2-release-preparation/probes/build_regression_results.py \
  build/tmp/012e/raw/broad-012e.log --exit-code 0 --discover

# 2. Bounded 27B direct-engine complete-logit validation (baseline vs HEAD vs fresh replay)
python3 experiments/012e-alpha2-release-preparation/probes/run_27b_validation.py

# 3. Bounded 27B production-server validation
python3 experiments/012e-alpha2-release-preparation/probes/run_27b_server_probe.py

# 4. Portable successor for the historical 012B benchmark recalculation
python3 experiments/012e-alpha2-release-preparation/probes/recalc_benchmarks.py \
  --out experiments/012e-alpha2-release-preparation/benchmark-recalculation-recheck.json

# 5. Final bounded publication/archive/claims/workflow validation
python3 experiments/012e-alpha2-release-preparation/probes/validate_012e_release.py

# 6. Independent archive-integrity record
python3 experiments/012e-alpha2-release-preparation/probes/archive_integrity.py
```

A `bash`/`zsh` environment helper used for the assignment is retained only in
`build/tmp/012e/env.sh` (gitignored); its exported variable names are the same
as documented above. The 27B model was populated via `FORTHBRAIN_QWEN38_27B`
and was never copied into the repository.

## Files

| File | Purpose |
|---|---|
| `qwen27b_parity.fs` | Forth probe: complete logit vectors at prefill, committed decode, incremental continuation, edited-history replay. |
| `run_27b_validation.py` | Runs pre-remediation (`b661e97`) and HEAD parity probes plus an independent fresh-process forced-replay probe; compares complete vectors by SHA-256. |
| `run_27b_server_probe.py` | Starts real `server.fs` with 27B and validates non-stream/stream parity, committed decode evidence, continuation, edited-history replay, request-local seeds, rejected-request recovery, and clean SIGTERM shutdown. |
| `recalc_benchmarks.py` | Repository-relative portable successor to `experiments/012b-adversarial-claims-remediation/recalc.py`; historical 012B file unchanged. |
| `count_log.py`, `build_regression_results.py` | Independent verbose-unittest recount and result assembly. |
| `validate_012e_release.py` | Final bounded release/claims/cost/workflow/archive/privacy validation. |
| `archive_integrity.py` | Independent working-tree-vs-Git-blob archive integrity record. |

Binary logit captures from the 27B validation remain under
`build/tmp/012e/captures/` (gitignored); the archived `27b-validation-results.json`
records per-phase byte counts and SHA-256 digests, state counters, and histories.
