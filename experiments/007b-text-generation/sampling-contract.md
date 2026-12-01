# Experiment 007B — Token Selection & Sampling Contract (`src/sampler.fs`)

## 1. Replaceable Deferred Boundary

- **`Defer op-select-token ( logits-f32 vocab -- tok-id )`**: late-bound token selector invoked once per generation step. Default: `' sample-greedy`.
- Restoration helpers: `sampler-use ( xt -- )`, `sampler-restore ( -- )`, `sampler-reset ( -- )`, `sampler-use-greedy`, `sampler-use-prob ( top-k -- ) ( F: temp top-p -- )`, `sampler-info`.

## 2. Implemented Selection Modes

1. **`sample-greedy ( logits-f32 vocab -- tok-id )`**:
   - Scans all `vocab` FP32 logits in IEEE binary64, skipping non-finite (`NaN`, `±Inf`) entries.
   - Deterministic tie-breaking: strict `f>` selects the **lowest token ID** among equal maximum finite logits.
   - Rejects `vocab < 1` or all-non-finite logits with a Forth exception.
2. **`sample-prob ( logits-f32 vocab -- tok-id )`**:
   - Parameters: `samp-temp` (`>= 0.0`, finite; `0.0` dispatches directly to `sample-greedy`), `samp-top-k` (`>= 0`; `0` = full finite vocab, `1` = greedy), `samp-top-p` (finite, in `(0.0, 1.0]`). Invalid parameters throw cleanly before sampling.
   - Candidate ordering: descending finite logit, deterministic tie-break by ascending token ID (fast insertion for `1 < top_k <= 256`; worst-case `O(N log N)` in-place heapsort for `top_k == 0` or `> 256`).
   - Stable probability computation: max-subtracted binary64 softmax `exp((v_i - max) / temp) / sum` — overflow-safe even at `±1e30`.
   - Top-p (nucleus) filtering: accumulates sorted probabilities until `cum >= top_p`, always retaining at least 1 candidate, then renormalizes probabilities to sum to `1.0`.
   - Diagnostic inspection: `samp-last-ncand`, `samp-ids`, `samp-probs` remain readable after each call for independent verification.

## 3. Reproducible PRNG

- **Algorithm**: 64-bit `splitmix64` seed expansion initializing a 256-bit `xoshiro256**` state (`sampler-seed ( u64 -- )`), converting `(rng-u64 >> 11) * 2^-53` into a uniform IEEE binary64 variate in `[0.0, 1.0)`.
- **Deterministic test hook**: `Defer rng-uniform ( -- ) ( F: -- u )` (default `' rng-f64`) allows unit tests to supply exact fixed variates without altering production PRNG state.
- **Validation (`sampling-correctness-results.json`)**: exact candidate IDs, `3.89e-16` max probability error vs Python, exact fixed-variate draws, identical-seed reproducibility, 5,000-draw empirical counts within `4σ` of theory, and clean rejection of all invalid inputs.
