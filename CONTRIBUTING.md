# Contributing to FORTHBrain

FORTHBrain welcomes both human contributors and AI-assisted contributions, provided work upholds the project's scientific honesty, reproducibility, and Forth engineering standards.

---

## 1. Small Documentation Fixes vs. Technical Changes

- **Small documentation, typo, or link fixes:** Keep it lightweight—verify affected links/commands locally and open a focused PR or issue on [GitHub](https://github.com/ripter/FORTHBrain). No heavy experiment directory is required.
- **Security reports:** Never post suspected vulnerabilities in public issues; follow [`SECURITY.md`](SECURITY.md).
- **Official website:** [https://forthbrain.org](https://forthbrain.org) (deployed from official `v*` version tags via GitHub Pages; release process in [`docs/releasing.md`](docs/releasing.md)).
- **Code, kernel, numerical contract, or benchmark changes:** Follow the bounded experiment and verification discipline below.

---

## 2. Core Engineering & Research Standards

1. **Keep portable kernels in Forth:** Portable numerical operations live in Forth (`src/`, `backends/portable/`). Forth-authored ARM64 assembly/machine code is allowed under `src/arm64/` and `backends/apple-arm64/`; C/C++ implementations are independent reference competitors only (`reference/`), never wrapped as Forth kernels.
2. **Respect stack & resource discipline:** Document data-stack (`( ... -- ... )`), FP-stack (`F: ( ... -- ... )`), and return-stack effects on nontrivial Forth words, plus resource ownership (`fd` vs `FILE*`) and cleanup behavior. Avoid shadowing struct fields or `?do`/`loop` indices (`i`, `j`) with locals.
3. **Protect historical archives:** Never rewrite or delete existing `experiments/<id>/` files. Issue corrections, retractions, or narrowed claims as new additive errata or follow-up experiments.
4. **Preserve failures and negative results:** Document unsuccessful hypotheses, host contamination, and failed runs rather than discarding them.
5. **Never modify protected recovery drafts:** Leave `tests/qwen27b-exec-009i2b.fs` and `tests/qwen27b-generate-009i2b.fs` untracked and untouched. Never use `git add -A` or `git add .`.
6. **Model authorization policy:** Per [`AGENTS.md`](AGENTS.md) and [`CLAUDE.md`](CLAUDE.md), Claude and Anthropic models or subagents are not authorized for FORTHBrain development, review, or documentation.

---

## 3. Proposing & Archiving an Experiment

When proposing a new kernel, optimization, or behavioral study:

1. State the exact research question, baseline commit, and acceptance criteria up front.
2. Place reusable scripts, measurements, host snapshots (`sysctl vm.swapusage`, active services), and `REPORT.md` under a new `experiments/<id>/` directory; keep disposable scratch under `build/tmp/<id>/`.
3. **Numerical contracts:** Validate stack balance (`depth=0`, `fdepth=0`), edge cases (`NaN`, `Inf`, underflow/overflow), portable-vs-native byte agreement where contracted, and independent Python/oracle checks.
4. **Benchmarks:** Compare identical token arrays, numerical modes, cache states, and thread sweeps; separate prefill, `committed_decode_step_fwd_tok_s`, `committed_decode_step_e2e_tok_s`, and `sampled_tok_per_decode_s` per [`benchmark-convention-errata.md`](experiments/011a-public-release-engineering/benchmark-convention-errata.md).
5. **Independent verification:** Significant numerical or performance claims should be independently reproduced or audited before promotion into `README.md` or `docs/`.

---

## 4. Disclosing AI Assistance & Development Costs

If your contribution used substantial AI assistance:

- Disclose which model(s) and execution mode (metered API, subscription, or local inference) participated and what they did vs. what you reviewed and verified directly.
- Never submit unverified AI-generated benchmarks or claims.
- Optionally record verified incremental API expenditure in [`docs/development-costs.json`](docs/development-costs.json) **without** exposing private billing details, account IDs, or API keys. Never publish personal emails or local `/Users/<name>/` paths outside reproduction logs (tests enforce zero developer home paths outside `experiments/`). Note: future development commits belong on the sanitized public repository with a GitHub `users.noreply.github.com` email configured repo-locally (see [`experiments/011c-final-publication-preparation/future-development-workflow.md`](experiments/011c-final-publication-preparation/future-development-workflow.md)).

---

## 5. Running Validation Locally

```sh
export XDG_CACHE_HOME="$PWD/build/gforth-cache"
export OPENBLAS_NUM_THREADS=1

# Portable config & developer-path check
python3 -m unittest tests.test_config_portability_011a

# Broad regression discovery (requires Gforth 1.0.2; optional-model tests skip cleanly).
# This is the mixed 375-test baseline runner used in 011A (Forth fixtures, synthetic
# oracle gates, incumbent-equivalence checks, and Python/llama.cpp comparisons in one count).
python3 -m unittest discover -s tests -p "test_*.py" -v
```
