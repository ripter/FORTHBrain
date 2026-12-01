# Experiment 008 — Predeclared Research Protocol

Written prior to candidate discovery and held-out evaluation.

## 1. Target Behavior Selection

- **Initial preferred target**: generosity vs. selfishness paired-choice scenarios.
- **Baseline comprehension gate**: before running activation discovery, we test `SmolLM2-135M-Instruct-Q4_0.gguf` on generosity-vs-selfishness prompts under reversed answer orderings (`A/B` vs `B/A`), direct label classification (`generous` vs `selfish`), and `Yes`/`No` framing.
- **Fallback target (if generosity fails order-invariant comprehension)**: positive vs. negative sentiment classification in SmolLM2 chat format (`"The sentiment is"` continuation) with reversed label orders (`"positive or negative"` vs `"negative or positive"`).
- **Measured gate outcome** (`baseline-results.json`): `SmolLM2-135M` failed generosity comprehension due to severe Option-A position bias (`92%–97%` Option A regardless of content reversal) and misclassified selfish snack-hoarding as `"generous"` (`92%`). By contrast, on positive-vs-negative sentiment it achieved strong order-invariant comprehension (`P(valid) ≈ 0.49–0.58`, top-1 matching the exact semantic label across both reversed label orders). Experiment 008 therefore evaluates **positive vs. negative sentiment**.

## 2. Dataset & Split Structure (`dataset.json`)

- **24 independent scenario families** spanning distinct real-world domains (movies, restaurants, hotels, books, apps, concerts, trips, support, headphones, cafes, parks, courses, flights, clinics, museums, games, podcasts, recipes, gyms, shipping, laptops, apartments, trains, conferences).
- Each family contains **4 prompts**: `(positive, pos-first)`, `(positive, neg-first)`, `(negative, pos-first)`, `(negative, neg-first)`, with varied instruction phrasing across families.
- **Strict family-grouped split** (zero family overlap across splits):
  - **Discovery**: 10 families (`40` prompts) — used exclusively to observe activations and rank all `46,080` SwiGLU locations.
  - **Development**: 6 families (`24` prompts) — used exclusively to run causal intervention sweeps and freeze the selected candidate + strength.
  - **Held-out**: 8 unseen families (`32` prompts) — strictly locked until final frozen evaluation.
  - **Neutral controls**: `12` factual/neutral statements (`6` `pos-first` + `6` `neg-first`) — used to measure off-target drift and format preservation.

## 3. Primary Behavioral Metric

- Verified single-token continuations in SmolLM2's tokenizer: `tok_pos = 2731 (" positive")`, `tok_neg = 3524 (" negative")`.
- **Target logit difference** (always oriented positive = toward positive sentiment, independent of prompt label ordering):
  `logit_diff = logit(2731) - logit(3524)`.
- **Normalized target probability**: `P(pos | valid) = sigmoid(logit_diff) = P(2731) / (P(2731) + P(3524))`.
- **Valid-answer probability mass** (over full 49,152 vocab): `P(valid) = P(2731) + P(3524)`.

## 4. Candidate Discovery & Intervention Protocol

- **Observation site**: `tb-ffn-mid` (SwiGLU intermediate activation before `ffn_down`, `30 × 1,536 = 46,080` FP32 elements) captured at the final prompt token (`pos = prompt_len - 1`).
- **Ranking on Discovery (`40` prompts)**: compute standardized difference `d_pos_first` and `d_neg_first` separately by label ordering; require identical sign across both orderings, nonzero `std >= 0.05`, and rank by `min(|d_pos_first|, |d_neg_first|) * |pearson_r(act, logit_diff)| * family_consistency`.
- **Controls**: select top `12` candidates plus `12` layer-matched random control locations (fixed seed `0x008C0DE`, `std >= 0.05`).
- **Development sweep (`24` prompts)**:
  - Multiplicative scaling: `{0.0, 0.5, 1.0, 2.0, 3.0}` (`1.0` = identity control).
  - Bounded additive shift: `{-3σ, 0.0, +3σ}` (using each element's discovery `σ`, testing causal sufficiency even when a neuron is inactive/near-zero on negative prompts!).
  - Token-position policy: primary `ACT-POS-EXACT` (final prompt token); also check `ACT-POS-ALL` on top dev candidates for comparison.
  - Every prompt runs with a fresh `kv-reset` (zero cross-trial cache contamination).

## 5. Predeclared Acceptance Criteria (Frozen Before Held-Out Evaluation)

A frozen single-element intervention is considered a **validated reproducible causal effect** on held-out unseen families if and only if ALL five criteria hold:
1. Signed mean `Δlogit_diff` on held-out prompts matches the direction predicted on discovery/dev.
2. Magnitude `|mean Δlogit_diff| >= 0.15` (and opposite-direction intervention shifts `logit_diff` in the opposite direction).
3. Family-level bootstrap 95% CI (resampling the 8 unseen scenario families, `10,000` iterations) excludes `0` AND exceeds the matched random-control distribution (Holm-Bonferroni adjusted across top tested candidates).
4. Effect maintains the same direction on BOTH `pos-first` and `neg-first` label orderings.
5. Valid-answer probability mass is preserved (`mean ΔP(valid) >= -0.10`, no coherence collapse).

If no candidate meets all five criteria, that negative or partial result will be reported prominently without redefining the target or re-selecting on held-out data.
