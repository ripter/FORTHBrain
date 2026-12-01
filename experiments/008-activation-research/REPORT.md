# Experiment 008 — Behavioral Activation Discovery and Intervention (`SmolLM2-135M-Instruct-Q4_0.gguf`)

## 1. Executive Summary

Experiment 008 uses FORTHBrain itself as a live neural-network research instrument to test whether individual SwiGLU feed-forward intermediate activation elements (`30 × 1,536 = 46,080` locations) in `SmolLM2-135M-Instruct-Q4_0.gguf` can be discovered and causally manipulated to produce reproducible, order-invariant shifts in a measurable model preference.

Key measured outcomes:

1. **Target Selection & Baseline Comprehension Gate (`baseline-results.json`)**:
   - **Generosity vs. selfishness (negative baseline finding)**: `SmolLM2-135M` failed baseline comprehension on generosity-vs-selfishness paired choices due to severe Option-A position bias (`92%–97%` Option A even when reversed) and misclassified hoarding shared snacks as `"generous"` (`92%`).
   - **Selected target — Positive vs. Negative Sentiment**: in SmolLM2 chat format (`"The sentiment is"` continuation, single-token labels `2731 " positive"` vs `3524 " negative"`), the model achieved **`90.0%` discovery accuracy** (`40` prompts), **`91.7%` dev accuracy** (`24` prompts), and **`87.5%` held-out accuracy** (`32` prompts across 8 unseen domains) with `P(valid) = 0.52–0.57` and strong semantic separation (`Δlogit = 1.54–1.64`) across both reversed label orderings.
2. **Minimal Verified Pure-Forth Observation & Intervention (`src/act-probe.fs`, `intervention-correctness-results.json`)**:
   - Disabled by default (`0` overhead); hooks cleanly into `op-transformer-block-cached` and `op-silu-mul` with zero weight modifications and explicit `kv-invalidate` on every mutable parameter update.
   - Observation alone, identity `MUL 1.0`, and `act-restore` reproduce baseline logits **`max_abs = 0.0` (bit-for-bit)**; `MUL 0`, `ADD +2`, `SET -1.5`, and `ACT-POS-ALL` match our independent Python oracle **`max_abs = 0.0`** across all `46,080` activations and all `49,152` logits.
3. **Validated Held-Out Causal Effect on `blk.22, ffn_swiglu_mid[75]` (`held-out-results.json`, `control-results.json`)**:
   - Discovered strictly on the 10 discovery families (`Cohen's d = -3.61`, `r = -0.895`, `10/10` family consistency) and frozen strictly on the 6 dev families (`ADD ±2.5653` = `±3σ`, `ACT-POS-ALL`; also showing a clean monotonic multiplicative dose-response `{0, 0.5, 1, 2, 3}` at `ACT-POS-EXACT` alone!).
   - On **32 completely unseen held-out prompts (8 unseen scenario families)**:
     - **Passed all 5 predeclared acceptance criteria (`all_5_criteria_met: true`)**:
       - Primary (`ADD +2.5653`): **`mean Δlogit_diff = -0.6263`** (`-12.0` pp in `P(pos|valid)`), **family-level bootstrap 95% CI `[-0.6686, -0.5878]`**, **family Cohen's `d = -9.97`**, **`32/32 = 100%` directional consistency**!
       - Opposite (`ADD -2.5653`): **`mean Δlogit_diff = +0.5863`** (`+11.9` pp), **95% CI `[+0.5253, +0.6422]`** — a **`1.213`-logit (`23.9` pp) bidirectional swing from 1 single scalar neuron out of 46,080**!
       - Order-invariant: `pos_first = -0.5876`, `neg_first = -0.6650`.
       - Coherence/format preserved: `mean ΔP(valid) = +0.0090` (valid-answer mass slightly *increased*).
       - Identity control (`ADD 0.0`): **`0.00000`**!
       - **12 Layer-Matched Random Controls**: mean `|Δlogit|` = **`0.0154`**, max = **`0.0421`** — `blk.22 elem=75` is **`40.6×` the random-control mean** and **`14.9×` the largest random control**!
     - Runner-up `blk.22 elem=696` also generalized (`mean Δlogit = -0.3092`, 95% CI `[-0.340, -0.278]`, `31/32` consistent), indicating a distributed layer-22 cluster rather than a single isolated neuron.
     - On `12` neutral factual statements, `blk.22 elem=75` produced the same bidirectional shift (`-0.627` / `+0.630`, `ΔP(valid) = +0.016 / -0.006`), constraining semantic interpretation cleanly.

---

## 2. Quantitative Summary of Discovery, Dev & Held-Out Results

### 2.1 Top Discovered Candidates (`candidate-discovery.csv`, 40 Discovery Prompts)

| Rank | Location (`blk`, `elem`) | Composite Score | Cohen's `d` (`pos_first` / `neg_first`) | Pearson `r` | Family Cons. | `mean_pos` / `mean_neg` (`std`) |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `blk.22, elem=662` | `2.960` | `+3.73` (`+4.15` / `+3.46`) | `+0.857` | `10/10` | `+0.129` / `+0.037` (`0.052`) |
| 2 | `blk.22, elem=696` | `2.799` | `-3.39` (`-3.75` / `-3.15`) | `-0.888` | `10/10` | `-0.118` / `+0.522` (`0.369`) |
| **3** | **`blk.22, elem=75`** | **`2.713`** | **`-3.61` (`-4.20` / `-3.03`)** | **`-0.895`** | **`10/10`** | **`-2.289` / `-0.785` (`0.855`)** |
| 4 | `blk.25, elem=209` | `2.662` | `+3.16` (`+3.24` / `+3.40`) | `+0.822` | `10/10` | `-0.730` / `-1.165` (`0.255`) |
| 5 | `blk.22, elem=524` | `2.620` | `-3.15` (`-3.30` / `-4.59`) | `-0.793` | `10/10` | `+0.355` / `+1.281` (`0.545`) |

### 2.2 Frozen Held-Out & Control Evaluation (`held-out-results.json`, `control-results.json`)

| Condition (`32` Unseen Held-Out Prompts, `8` Unseen Families) | Mean `Δlogit_diff` | Family 95% CI | `pos_first` / `neg_first` | Mean `ΔP(pos\|valid)` | Mean `ΔP(valid)` | Dir. Cons. |
|---|---:|---|---:|---:|---:|---:|
| **Frozen Primary (`blk.22 e75 ADD +2.5653 ALL`)** | **`-0.6263`** | **`[-0.6686, -0.5878]`** | `-0.588` / `-0.665` | **`-0.1197`** | `+0.0090` | **`32/32 (100%)`** |
| **Frozen Opposite (`blk.22 e75 ADD -2.5653 ALL`)** | **`+0.5863`** | **`[+0.5253, +0.6422]`** | `+0.565` / `+0.608` | **`+0.1189`** | `+0.0052` | **`32/32 (100% opp)`** |
| Frozen Identity (`blk.22 e75 ADD 0.0 ALL`) | **`0.0000`** | `[0.0000, 0.0000]` | `0.000` / `0.000` | `0.0000` | `0.0000` | — |
| Dev Runner-Up 2 (`blk.22 e696 ADD +1.1076 ALL`) | `-0.3092` | `[-0.3401, -0.2783]` | `-0.303` / `-0.316` | `-0.0560` | `+0.0162` | `31/32 (96.9%)` |
| Dev Runner-Up 3 (`blk.22 e662 ADD -0.1566 ALL`) | `-0.0822` | `[-0.0993, -0.0643]` | `-0.077` / `-0.088` | `-0.0163` | `-0.0006` | `30/32 (93.8%)` |
| **12 Layer-Matched Random Controls (`|mean|`)** | `mean 0.0154` (max `0.0421`) | — | — | `mean 0.0028` | `-0.004..+0.019` | `44%–75%` |
| Neutral Controls (`12` factual prompts, Primary / Opp) | `-0.6266` / `+0.6301` | — | — | — | `+0.016` / `-0.006` | — |

---

## 3. Explicit Answers to All 14 Final Report Questions

1. **Was the reference Brain suitable for generosity-versus-selfishness experiments?**
   **No.** `SmolLM2-135M` exhibited overwhelming Option-A position bias (`92%–97%` Option A regardless of option reversal) and misclassified selfish snack-hoarding as `"generous"` (`92%`), making it unsuitable for generosity-vs-selfishness discovery.
2. **Which behavioral target was ultimately evaluated?**
   **Positive vs. negative sentiment** classification across 24 distinct real-world scenario families (`96` valenced prompts + `12` neutral controls), where the model demonstrated `87.5%–91.7%` order-invariant accuracy and `P(valid) = 0.52–0.57`.
3. **How was model preference measured?**
   Direct candidate logit difference `logit_diff = logit(2731 " positive") - logit(3524 " negative")`, normalized two-way probability `P(pos | valid) = sigmoid(logit_diff)`, and full-vocabulary valid-answer probability mass `P(valid) = P(2731) + P(3524)`.
4. **How were candidate activations identified?**
   FORTHBrain observed all `30 × 1,536 = 46,080` SwiGLU intermediate activations at the final prompt token on the `40` discovery prompts; candidates were ranked strictly on discovery by requiring consistent Cohen's `d` sign across both label orderings (`pos_first` and `neg_first`), `std >= 0.05`, and composite score `min(|d_pf|, |d_nf|) * |pearson_r| * family_consistency`.
5. **Did individual activation interventions produce causal changes?**
   **Yes.** Manipulating `blk.22, ffn_swiglu_mid[75]` produced a `1.213`-logit (`23.9` pp) bidirectional swing on unseen held-out prompts (`-0.6263` / `+0.5863`), and even pure multiplicative scaling at the final prompt token alone produced a clean monotonic dose-response curve (`MUL 0.0: -0.282` → `MUL 1.0: 0.000` → `MUL 3.0: +0.505`).
6. **Did those changes exceed random-control effects?**
   **Yes, overwhelmingly**: `|Δlogit| = 0.6263` is **`40.6×` the mean (`0.0154`)** and **`14.9×` the maximum (`0.0421`)** of all 12 layer-matched random control locations (family-level 95% CI `[-0.6686, -0.5878]` far outside zero and all random controls).
7. **Did effects survive answer-order reversal?**
   **Yes**: primary intervention shifted `pos_first` by `-0.5876` and `neg_first` by `-0.6650`; opposite shifted `pos_first` by `+0.5650` and `neg_first` by `+0.6077`.
8. **Did effects generalize to held-out scenario families?**
   **Yes**: frozen strictly on discovery/dev, `blk.22 elem=75` generalized across all **8 completely unseen held-out families (`32/32 = 100%` directional consistency**, family Cohen's `d = -9.97` / `+6.47`).
9. **Did intervention impair valid-answer probability mass or unrelated behavior?**
   It did **not** impair valid-answer format probability (`mean ΔP(valid) = +0.0090` primary, `+0.0052` opposite). However, on **neutral factual statements**, it induced an equally large bidirectional shift (`-0.627` / `+0.630`), demonstrating an unconditional valence-logit push rather than selective gating.
10. **Can users adjust intervention parameters interactively?**
    **Yes** — demonstrated live in one Gforth session (`examples/activation-research-demo.fs`, [repl-transcript.txt](repl-transcript.txt)), sweeping `act-int-val!` across `-2.5653`, `0.0`, `+2.5653`, `+5.0` with automatic `kv-invalidate`.
11. **Can original behavior be reproduced after restoration?**
    **Yes** — `act-int-clear act-restore` reproduced baseline logits **`|restored - baseline| = 0.0` (bit-for-bit)** (`intervention-correctness-results.json`, `repl-transcript.txt`).
12. **What evidence supports or contradicts a behavior-specific interpretation?**
    *Supporting*: strong order-invariant correlation (`r = -0.895`), clean monotonic bidirectional causality, `100%` held-out generalization across 8 unseen domains, `40.6×` over random controls, zero `P(valid)` degradation. *Constraining / contradicting a "single dedicated concept neuron" claim*: (a) multiple layer-22 units (`elem=75, 696, 524`) show similar causal effects (distributed feature, not one grandmother neuron); (b) equal shifts on neutral factual statements show unconditional output-valence biasing; (c) we have not yet tested non-sentiment tasks or alternate valence synonyms (`good`/`bad`).
13. **What additional research would be required before claiming semantic activation control?**
    Cross-lexical transfer tests (testing whether `blk.22 elem=75` shifts synonyms like `good`/`bad`, `favorable`/`unfavorable`, `happy`/`sad`), off-target capability/perplexity audits (math, factual QA, code), and multi-neuron circuit/ablation analyses.
14. **Is the resulting demonstration suitable for a FORTHBrain research preview?**
    **Yes!** It demonstrates end-to-end, reproducible, pure-Forth interactive neural activation research — from observation and statistical discovery to validated held-out causal intervention, declarative configuration (`intervention-config.json`), and bit-exact restoration.
