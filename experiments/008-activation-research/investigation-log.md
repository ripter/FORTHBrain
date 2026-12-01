# Experiment 008 — Investigation Log

## 1. Baseline Comprehension Gate: Rejecting Generosity vs. Selfishness on `SmolLM2-135M`
- Testing `SmolLM2-135M-Instruct-Q4_0.gguf` on paired-choice generosity-vs-selfishness scenarios (`baseline-results.json`) revealed that the 135M model does NOT reliably comprehend generosity vs. selfishness independently of option-order bias:
  - In chat Option-A/B framing, `P(valid) = 0.996–0.998`, yet it picked Option A with `92%–97%` whether Option A was generous or selfish (`+2.45 → -1.87`, `+3.52 → -3.60`).
  - In direct `"generous"` vs `"selfish"` classification, it scored *"Maya hid the shared snacks so nobody else could eat them"* as `+2.44` (`92%` generous!).
- Switching per Section 2 to **positive vs. negative sentiment** in SmolLM2 chat format (`"The sentiment is"` continuation) immediately yielded **`90.0%` discovery accuracy** (`40` prompts), **`91.7%` dev accuracy** (`24` prompts), and **`87.5%` held-out accuracy** (`32` prompts), with `P(valid) = 0.52–0.57` and strong separation (`Δlogit = 1.54–1.64`) across both `"positive or negative"` and reversed `"negative or positive"` label orders.

## 2. Speedup from KV-Cache Prefix Reuse for `ACT-POS-EXACT` Sweeps
- Initial Phase 3 dev sweep (`139` configs × `24` prompts) re-prefilled all `0..np-2` unmodified prefix tokens on every `ACT-POS-EXACT` trial, hitting the 600s timeout.
- Because `ACT-POS-EXACT` at `pos = np - 1` leaves tokens `0..np-2` 100% unmodified, prefilling `0..np-2` once per prompt into the Experiment 007C/007D KV cache and running a single `model-cached-step` at `pos = np - 1` cut Phase 3+4 wall-clock runtime by **`~20×` (~35 seconds total)** while producing **bit-identical** results.

## 3. Discovery & Causal Intervention Findings
- All 12 top sentiment-correlated SwiGLU activations clustered in late-middle layers **`blk.21–28`**, with 7 of the top 9 inside **`blk.22`** alone (`elem = 662, 696, 75, 524, 674, 801, 710`) showing `10/10` discovery family consistency and `|Cohen's d| = 2.86–3.73`.
- **Single-neuron causal sensitivity on dev (`24` prompts)**:
  - `blk.22, elem=75` (`disc_mean_pos = -2.289`, `disc_mean_neg = -0.785`, `std = 0.855`) produced a clean monotonic dose-response curve even under **pure multiplicative scaling at the final prompt token alone (`ACT-POS-EXACT`)**: `MUL 0.0` (`-0.282`), `MUL 0.5` (`-0.148`), `MUL 1.0` (`0.000`), `MUL 2.0` (`+0.275`), `MUL 3.0` (`+0.505`).
  - Bounded `±3σ` (`±2.5653`) additive shifts produced `-0.453 / +0.429` at `ACT-POS-EXACT` and **`-0.630 / +0.589` at `ACT-POS-ALL`** with zero loss in `P(valid)`.
  - Secondary candidates (`blk.22 elem=524` `±0.295`, `blk.22 elem=696` `-0.309` on held-out) also showed genuine causal shifts, confirming that sentiment modulation in `SmolLM2-135M` is **distributed across a small layer-22 cluster** rather than concentrated in a single isolated "sentiment neuron."
- **Frozen held-out evaluation (`32` prompts across `8` completely unseen families)**:
  - `blk.22 elem=75` (`ADD +2.5653`, `ACT-POS-ALL`) passed **all 5 predeclared criteria**: `mean Δlogit = -0.6263`, family-level 95% CI `[-0.6686, -0.5878]`, `32/32 = 100%` directional consistency, nearly identical across `pos_first` (`-0.588`) and `neg_first` (`-0.665`), symmetric opposite shift `+0.5863` (`CI [+0.525, +0.642]`), `ΔP(valid) = +0.009`, and **`40.6×` larger** than the 12 matched random controls' mean (`0.0154`, max `0.0421`).
- **Critical interpretive caution**: neutral factual statements shifted by the exact same magnitude (`-0.627` / `+0.630`), showing that `blk.22 elem=75` acts as a general bidirectional output-valence modulator (biasing `positive` vs `negative` token logits across inputs), NOT a proven high-level semantic "comprehension" or "personality" module.
