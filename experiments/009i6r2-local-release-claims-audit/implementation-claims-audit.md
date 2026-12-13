# 009I.6.R2 — Implementation and Capability Claims Audit

**Reviewer:** Qwen4-35B-A3B (local). **Method:** source inspection of production code,
build scripts, and backend selection paths; archive cross-references. No production code
was modified.

## 1. Native operation inventory — what is actually implemented

Verified by reading `src/arm64/generate-*.fs` / `emit-r002-*.fs` (the Forth programs that
emit Apple ARM64 assembly ahead of time) and the `bind-*.fs` ABI wrappers, plus
`backends/apple-arm64/build.sh` and the `bench/build-*.sh` scripts.

| Operation | Portable reference | Native implementation | Generation method | Parallelism | SIMD status | External deps |
|---|---|---|---|---|---|---|
| Q8_0 GEMV (decode) | `fused2` path | `gemm_q8_0_q8_0_forth_neon` (MR=2, NR=4, SDOT) | Forth generator → AOT asm | worker pool | SDOT dot-product instructions (ARMv8.6a-class, present on M3) | none beyond libm/ABI glue |
| BF16/FP16 GEMV | portable binary64 | `generate-bf16.fs` / `generate-f16.fs` kernels | Forth generator → AOT asm | worker pool | binary64 `.2d` lanes | none |
| BF16/FP16 batched GEMM (R002, opt-in `--gemm r002`) | portable | `_r002_bf16_gemm_{b4_pw,l1tile}` via `emit-r002-gemm-*.fs`; generator is a verbatim copy of the R002 research generator | Forth generator → AOT asm | worker pool | binary64 `.2d` | none |
| RMS normalization | `rms-norm-f32` | `rms-norm-f32-forth-neon` (serial only) | Forth generator → AOT asm | serial binding; pooled for some shapes | **Pass 1 scalar** (bit-exact left-to-right accumulation), **pass 2 8-wide NEON** | none |
| SiLU-gated multiply | `silu-mul-f32` | `silu-mul-f32-forth-neon` + `pool-silu-mul` | Forth generator → AOT asm | worker pool (threshold 2048) | **scalar** — 1 element/iter around `bl _exp` | platform libm `exp` |
| Sigmoid-gated multiply | `sigmoid-mul-f32` | `sigmoid-mul-f32-forth-neon` + `pool-sigmoid-mul` | Forth generator → AOT asm | worker pool | **scalar** — same structure | platform libm `exp` |
| Vector addition | `vec-add-f32` | `vec-add-f32-forth-neon` (+ unbound `pool-vec-add`) | Forth generator → AOT asm | serial in production | 8-wide NEON (`.2d`) | none |
| Attention / SSM / conv / quantize | portable words | `generate-attn-cached.fs`, `generate-ssm.fs` family, quantize kernels | Forth generators → AOT asm | worker pool | mixed (see archives) | none |

Key source-level facts confirmed by this review:

1. **All 17 `add-lib` sites in `src/` load `libforth*` libraries** built from the Forth
   generators. No engine code path loads a llama.cpp/GGML library.
2. The elementwise kernels target **baseline ARMv8.0-A AdvSIMD only** (no SVE/SME/FHM/
   BF16-extension instructions in these four) — stated in the generator header and
   consistent with the emitted instructions (`fcvtl`, `fmul.2d`, `fadd.2d`, …).
3. SiLU/sigmoid genuinely call the platform binary64 `_exp` per element in a scalar loop
   (`generate-elementwise.fs:181–195`, `223–237`). Calling them "vectorized" would be
   false; the measured gains (2.4–2.5× serial, 3.4–16.6× pooled) come from removing Gforth
   interpreter overhead and partitioning work across workers.
4. RMS-norm pass 1 is deliberately scalar (`fadd d0, d0, d3/d5/d4` in index order) to
   preserve the portable reference's exact left-to-right binary64 accumulation order.
   This is a correctness-driven design decision, not an oversight — but it means the
   kernel is *partly* SIMD, and "fully vectorized RMS norm" would overstate it.
5. The R002 GEMM production emitter is a verbatim copy of the research generator with the
   standalone entrypoint guarded — the research-phase retractions (R002.C E1/E2 bandwidth
   figures, SMMLA nw=10 advantage) concerned *performance descriptions*, not kernel
   correctness; the production integration was validated by the corrected harness
   (`ebe0864`, 009I.5C.R) and re-validated in 009I.6/009I.6.R.

## 2. Wording accuracy

| Wording | Verdict | Required caveats |
|---|---|---|
| "Forth-authored native ARM64 kernels" | **Accurate** | "Forth-authored" = a Forth program emits the assembly AOT (not JIT, not hand-written asm committed as source-of-truth, though the generator is human/agent-authored Forth). Must not imply the machine code is somehow "more Forth" than emitted asm. |
| "Neural inference engine written in Forth" | **Accurate with caveats** | Engine orchestration, architecture packages, chat handling: Forth. Kernels: Forth-generated ARM64 assembly. ABI glue: C generated at runtime by Gforth's `libcc` and compiled by the system clang. Runtime: Gforth 1.0.2 (GPL-3.0-or-later, separately installed). Research C competitors exist in `reference/`/`bench/` but are never linked into the engine. Honest one-liner: "written in Forth on Gforth, with Forth-generated native ARM64 kernels and runtime-generated C ABI glue." |
| "No llama.cpp runtime dependency" | **Accurate** | Confirmed at source level. llama.cpp/GGML are independent validation references only (pinned commit, CPU-only build, C drivers). |
| "CPU-only acceleration" | **Accurate** | No GPU path exists. (Transparency: the audit host itself runs an unrelated owner GPU service.) |
| "Vectorized SiLU/sigmoid" | **False** | See §1 item 3. Use "native ARM64 kernels" or "scalar native loops with worker partitioning". |
| "NEON/SDOT native kernels" (README) | **Accurate for GEMV/GEMM** | SDOT is real in the Q8_0 GEMV. Do not extend to the elementwise four. |

## 3. Capability status matrix

Status legend: **V** = implemented and verified; **L** = implemented with known
limitations; **X** = not implemented (must not be advertised as current).

| # | Capability | Implementation | Supporting evidence | Status |
|---|---|---|---|---|
| 1 | GGUF loading, metadata validation, mmap weights | `forthbrain.fs` `fb-open`; 010A unified loader | 010A archive; digest checks this review (SmolLM2 recomputed, matches) | V |
| 2 | Portable Forth inference (no native libs) | `backends/portable`; `src/nn-ops.fs` | Parity cases on 0.8B + SmolLM2 (52-logit suite includes portable fallback cases); `FORTHBRAIN_PORTABLE_CORE=1` works with no build (fresh-clone log) | L — much slower; portable 27B prefill impractical; **no-build default CLI/server paths currently fail (RB-1)** |
| 3 | Native ARM64 acceleration | `backends/apple-arm64` + `src/arm64/` generators; 23 dylibs | 009I.6.R production dispatch counts (158,401 rmsnorm etc. on 27B); fresh-clone native CLI works after complete build | L — Apple ARM64 macOS only; requires complete build |
| 4 | Worker-pool execution | pure-Forth persistent pool (003a lineage); `pool-*` wrappers | 003a bandwidth results; pool dispatch overhead ~0.14 µs at spin=5000; adversarial check at nw ∈ {1,4,8,10} | V — pooled wrappers non-reentrant by design (single generation at a time) |
| 5 | Batched prompt processing | qwen35 chunked prefill, B ≤ 16 (009I.4D) | 0-byte parity across B ∈ {1,2,4,8,16}; partial-batch case (55 = 3×16+7) | L — **SmolLM2 has no batched prefill** (sequential fallback); B=8 is the 27B optimum |
| 6 | Persistent KV + recurrent state | `src/kv-cache.fs`, GDN state, 010B reuse | persistent-state-verification.json (reuse, edited replay, committed continuation, selection invalidation both directions, custom-op fallback, dirty-slot reset) on all three models | V |
| 7 | Replaceable neural operations | `Defer` operation boundaries (`op-vec-add` etc.); custom-op fallback | custom-op rejection/fallback tested; `/ops` shows live bindings | V |
| 8 | Neural activation inspection | `src/act-probe.fs` (`act-obs-enable`, `act-obs@`, `act-info`) | 009I.6.R feasibility probe: observed blk22 elem75 = −0.38095… | V |
| 9 | Programmable activation interventions | `act-int-set`/`act-int-val!`/`act-restore` | Feasibility probe: +5.0 intervention changed 151,361/196,608 logit bytes; restore → 0 bytes | L — supported finding is unconditional output-label logit bias on tested prompts, **not** semantic control or a dedicated neuron (008B/008D errata); archived example script broken (RB-4) |
| 10 | Interactive CLI | `cli.fs`, `tools/cli/` | Fresh-clone runs (portable + native); 009I.3a terminal tests | V |
| 11 | Standalone OpenAI-compatible server | `server.fs`, `tools/server/` | 010B.1–010B.4, 010BR; fresh-clone `/health` + chat completion; 009I.6.R server bench | L — single-flight; loopback-only; no auth; no tool calling/logprobs/`/v1/completions`/`/v1/embeddings` (HTTP 400) |
| 12 | Incremental streaming (SSE) | 010B2 | Archived server tests; disconnect cancellation | L — not re-tested by 009I.6.R (archived evidence only) |
| 13 | Conversation editing / continuation | exact-prefix reuse + safe full replay (010C1) | edited-replay and continuation parity cases on all three models; `x_fb.replayed` semantics | V |
| 14 | SillyTavern compatibility | `docs/sillytavern.md`; Custom (OpenAI-compatible) | 010C1 validated with SillyTavern 1.19.1 | L — UI not re-tested since 010C1; sampler params must stay neutral |
| 15 | Dynamic context capacity | 010C2 dirty-slot KV reset | Capacity-independent logits 512/4096/16384 (incumbent path); 27B dirty-slot reset re-verified at 4096 | L — see §4 |
| 16 | Metal GPU acceleration | — | — | **X** (R003 research, not started) |
| 17 | Qwen4 / MoE support | — | — | **X** |
| 18 | Brainware / adaptive learning / training | — | — | **X** |
| 19 | Tool calling / vision / MTP / speculative decoding | — | — | **X** |
| 20 | Concurrent Brains / multi-stream | — | — | **X** |

## 4. Context-capacity distinctions (must not be blurred)

| Model | GGUF metadata context | Max configurable | Qualified (verified execution) | Actually exercised in recent evidence |
|---|---|---|---|---|
| SmolLM2-135M | 8192 | 4096 | 1–4096 | short prompts; ≤4096 capacity tests |
| Qwen3.5-0.8B | 262144 | 32768 | 1–16384 (>5,000 and >8,200-token actual execution; 512–32768 capacity-independent logits) + 32768 stretch allocation & bounded turns | server runs at 1024; parity at 4096 |
| Qwen3.8-27B | 262144 | 32768 (allocation-only) | 1–16384 startup/allocation/multi-turn; 512/4096/16384 capacity-independent logits (incumbent path) | **009I.6.R benchmark ran at cap=4096 with 55/185-token prompts**; multi-thousand-token 27B prefills take minutes (~13–19 tok/s) and were not part of the matched comparison |

A public statement of "32K context" for any model must say which of these it means. The
27B benchmark headline (B1) says nothing about long-context qualification and must not be
read as such.

## 5. "Programmable neural computer" identity

The differentiating capability — runtime inspectability and intervenability of activations
and replaceability of numerical operations — is **genuinely implemented** (items 7–9),
not merely planned. The honest public framing:

- Implemented: observe activations mid-forward, install additive interventions, sweep
  strength, restore bit-exactly; swap numerical bindings at runtime; compare against
  independent oracles.
- Not implemented / withdrawn: "sentiment neuron", validated semantic control, Brainware
  persistence, adaptive learning. The 008 errata boundary must travel with any activation
  demo.