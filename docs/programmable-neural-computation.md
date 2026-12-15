# Programmable Neural Computation in FORTHBrain

Most LLM runtimes expose a fixed prompt-in, text-out pipeline. FORTHBrain treats the neural forward pass itself as a programmable Forth system: operations cross explicit `DEFER` boundaries, intermediate activations can be inspected or perturbed without recompiling, numerical profiles can be swapped at runtime, and state compatibility is tracked automatically.

---

## 1. Replaceable Neural Operations (`DEFER` Boundaries)

Core tensor operations in `src/nn-ops.fs` and format modules dispatch through Forth deferred words:

- Matrix-vector / matrix-matrix projections (`op-matvec-q4_0`, `op-matvec-q8_0`, `op-matvec-f16`, `op-matvec-bf16`)
- Cached GQA attention (`op-attn-cached`)
- RMS normalization (`op-rmsnorm`), SwiGLU (`op-silu-mul`), Gated DeltaNet recurrence (`op-ssm-delta`), and causal convolution (`op-ssm-conv`)

From the interactive CLI (`cli.fs`) or public Forth engine (`forthbrain.fs`), you can inspect and switch active implementations live:

```text
fb> /ops          \ Print every bound implementation and worker-pool kernel
fb> /portable     \ Switch to pure-Forth portable implementations (zero .dylib kernels)
fb> /native       \ Switch to Forth-authored ARM64 NEON/SDOT implementations
fb> /strict 10    \ Enable qualified strict-parity BF16/FP16 kernels at 10 workers
fb> /profile reference   \ Switch Qwen to R001 reference-compatible portable bindings
fb> /profile precision   \ Restore precision-preserving default bindings
```

---

## 2. Numerical Contracts & Persistent-State Compatibility

Swapping an operation at runtime changes floating-point rounding or state layouts. FORTHBrain computes an execution-policy state signature over active operation bindings and profiles. When a binding changes:

1. Tracked incompatible bindings are invalidated: persistent KV caches or recurrent DeltaNet matrices guarded by the execution-policy state signature are not silently reused across mismatched kernels. The signature covers tracked operation bindings and profiles — hidden state changed behind the same execution token (for example, patching a buffer in place) is **not** tracked and requires a rebuild/reset; the guarantee is scope-limited, not unconditional.
2. In interactive chat sessions (`src/chat-session.fs`) and the stateless HTTP server (`tools/server/`), switching profiles or interrupting a stream triggers replay from committed history on the next turn. Chat resume is factual state recovery from committed history; it is not a semantic guarantee about partial generations.
3. Strict-parity tests verify byte-exact agreement between contracted portable and native paths where applicable (`009I.5A`, `009I.5B`, `009I.6`).

---

## 3. Live Activation Observation, Intervention & Restoration

The module [`src/act-probe.fs`](../src/act-probe.fs) and runnable script [`examples/activation-research-demo.fs`](../examples/activation-research-demo.fs) demonstrate live inspection and intervention inside `SmolLM2-135M-Instruct-Q4_0.gguf` (`30` blocks × `1,536` SwiGLU hidden units = `46,080` intermediate sites):

1. **Observation with zero perturbation (`act-obs-enable`):**
   Records the activation at `blk.22 elem=75` (`-2.2986` on the tested positive sentiment review prompt) while verifying `obs_preserves_logits_bytes_differ = 0` across all `49,152` output logits.
2. **Controlled additive intervention (`ACT-OP-ADD` via `act-int-set` / `act-int-val!`):**
   - Applying `-2.5653` at `blk.22 elem=75` shifts `logit(" positive") - logit(" negative")` from `+0.265` to `+0.773` (`148,172` bytes differ across the captured review's logit buffer — `49,152` logits × 8 binary64 bytes = `393,216` bytes total).
   - Applying `+2.5653` shifts the margin down to `-0.142` (`149,901` bytes differ, same buffer).
   - Applying the same intervention to a **neutral factual meeting statement** shifts its margin from `-0.388` to `+0.074` (`-2.5653`) and `-1.131` (`+2.5653`).
3. **Bit-exact baseline restoration (`act-int-clear`, `act-restore`, `fb-reset`):**
   Removes hooks, resets state, re-evaluates the prompt, and asserts `|restored - baseline| = 0.` and `restored_bytes_differ = 0`. This proves restoration of the captured review's logit buffer, not reversal of previously generated text and not equality of all internal state.

### Honest Interpretive Boundaries (008B / 008D Errata, 012B Wording)

- **Scope of the finding:** Both displayed prompts shifted the positive-minus-negative margin in the same direction under each dose. Observation and reset/re-evaluation restored identical review logits. This does not isolate sentiment or train weights: it is a consistent label-margin shift within this task frame, not a dedicated "sentiment neuron" or general semantic control knob. A development-fitted constant offset closely predicts the binary decisions on this sample (63/64), which limits claims of contextual selectivity.
- **Not learning or training:** Inference-time activation intervention modifies a forward pass transiently without updating model weights or persisting across restarts.

---

## 4. Interactive Forth REPL & Direct Embedding

Typing `/forth` inside `cli.fs` drops directly into Gforth sharing the live loaded Brain, allowing researchers to inspect memory, measure single-word timing, or test custom Forth words before returning via `chat-resume` (which resets cached state from committed history). `/forth` evaluates trusted code in the loaded process with the process's full privileges — it is a research facility, not a sandbox. Applications can also embed [`forthbrain.fs`](../forthbrain.fs) directly without loading the CLI (`examples/embed-engine.fs`).

---

## 5. Future Directions (Not Yet Implemented)

Long-term research goals—such as **Brainware** (persistent, shareable activation/numerical intervention profiles), **Neural Mapping**, and **Continual Learning / Training**—are exploratory directions described in [`docs/vision.md`](vision.md) and are **not** implemented in `v0.1.0-alpha.1`.
