# Experiment 009G.2 — Complete Qwen35 Hybrid Neural Execution

**Starting commit:** `7f5e4be82312b107bf95f7e73c389be18440ca5f`  
**Scope:** complete portable text-trunk execution for Qwen3.5-0.8B, complete
vocabulary logits from real input tokens, whole-model hybrid state and lifecycle,
interventions, architecture preparation, and focused measurements. No CLI
integration, no Qwen generation, no 27B execution.

**Result: complete.** The full 0.8B text trunk executes in portable Forth and
produces complete 248,320-way logits from real tokens. Single-token and five-token
results match pinned llama.cpp within the pre-declared accumulated Q8_0 bounds;
top-1 and the top-5 set agree. Prefill, sequential step, reset/replay, and rebuild
are bit-identical. Qwen35 remains intentionally unregistered in the architecture
catalog.

## Reference Brain and pinned graph

```text
executed:  Qwen3.5-0.8B-UD-Q8_K_XL.gguf
           1,186,443,520 bytes
           sha256 167183aecc0735359970e977c21a88c7d69112be06aa5d2df27c0d2a23662805
pinned:    llama.cpp fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3
inspected: Qwen3.8-27B-UD-Q8_K_XL.gguf (read-only; not executed)
```

No model was downloaded. Weights remain in the ignored external model directory.

## Model execution contract

`model-execution-contract.md` records:

- F16 tied embedding `[1024, 248320]`, row decode;
- 24 trunk layers, full layers 3/7/11/15/19/23, 18 gated delta-net layers;
- final F32 RMSNorm and tied F16 vocabulary projection;
- 248,320 vocabulary, 262,144 metadata context;
- 0.8B has no `output.weight`; the 27B has a BF16 untied output and a Q8_0
  embedding but is not executable here (65-block MTP metadata and unsupported
  embedding type fail closed);
- scratch, state ownership, position bounds, and fail-closed validation.

`hybrid-state-contract.md` records commit, invalidation, reset/rebuild, release,
and intervention semantics.

## Implementation

`src/qwen35-model.fs` composes the verified blocks without rewriting their
algorithms:

- `q35m-init` validates embedding, final norm, tied/untied output, vocabulary,
  types and shapes, and calls the 009E/009F metadata validators.
- `q35m-alloc/free/reset` own KV, recurrent matrices, convolution history, token
  history and model scratch.
- `q35m-step`, `q35m-prefill`, `q35m-forward-last`, `q35m-rebuild` run the complete
  pass. Per-layer shared block lengths are synchronized so each full layer writes
  its own KV region at the committed token index.
- `q35m-logits` projects the final normalized hidden state.
- `q35m-layer-hook` is an in-place whole-model observation/intervention boundary.
- Whole-model validity includes all numerical operations, both block signatures,
  the Brain generation, and all three hooks.

The explicit architecture package `architectures/qwen35/arch.fs` now binds the full
`arch-*` contract to the complete model, including prefill/step/rebuild/reset and
history. It is not in `architectures/catalog.txt`; `arch-select` still rejects
qwen35. Production registration is deferred to 009G.3.

## Acceptance criteria and complete-model results

Criteria were fixed before the formal multi-token run, following from the block
contract plus an explicit accumulated-Q8_0 allowance. They are recorded verbatim in
`complete-model-correctness-results.json`.

| Quantity | Single token | Five tokens (last) | Bound |
|---|---|---|---|
| Final hidden max abs | 0.2700 | 0.1664 | 0.5 |
| Final hidden max rel | 8.36e-3 | 5.48e-3 | 2e-2 |
| Final hidden cosine | 0.999836 | 0.999931 | >=0.9995 |
| Logits max abs | 0.2171 | 0.1431 | 0.5 |
| Logits max rel | 1.74e-2 | 8.21e-3 | 3e-2 |
| Logits cosine | 0.999946 | 0.999940 | >=0.9995 |
| Top-1 | 2614 = 2614 | 888 = 888 | exact |
| Top-5 set | exact | exact | exact |

Per layer, layers 0-6 remain at fp32-roundoff scale. Layer 7, the first all-Q8_0
full-attention block, is the first measurable activation-quantization divergence
(6.26e-6 max relative). Layer 8 is the first above 1e-5 relative. By layer 23 the
per-layer maximum reaches 2.74e-2 relative / 0.0449 absolute, within the 5e-2
complete-model layer bound. This is accumulation, not a layout defect.

Per-layer token records and the earliest-divergence analysis are in
`per-layer-comparison-results.json`.

## Independent Python reference

`tests/qwen35_full_attention_ref.py` independently implements a full-attention
block. For pinned layer inputs:

| Layer | Mode | max abs | max rel |
|---|---|---|---|
| 3 | execution-matched Q8_0 | 2.36e-4 | 4.13e-4 |
| 3 | mathematical (no activation quant) | 1.80e-3 | 3.14e-3 |
| 7 | execution-matched Q8_0 | 1.55e-3 | 7.55e-4 |
| 7 | mathematical | 7.24e-3 | 3.53e-3 |
| 23 | execution-matched Q8_0 | 1.82e-3 | 2.97e-4 |
| 23 | mathematical | 2.64e-2 | 4.30e-3 |

Execution-matched mode meets the established 009E block tolerance. Mathematical
mode is retained as the distinct higher-precision comparison and is not used to
relax the execution criteria.

## Incremental execution and lifecycle

`incremental-execution-results.json`:

- prefill vs sequential step: layers, final hidden, logits and state/conv/positions
  bit-identical;
- reset and replay: bit-identical;
- rebuild from committed token history: bit-identical final/logits;
- per-token logits all match top-1 and top-5 sets.

`hybrid-state-results.json`:

| Linear layer | State max rel | Conv max rel |
|---|---|---|
| 0 | 2.6e-7 | 2.0e-7 |
| 4 | 1.4e-7 | 2.1e-7 |
| 17 | 8.3e-3 | 4.9e-3 |
| 22 | 6.4e-3 | 7.9e-3 |

Earlier layers are effectively exact; later layers inherit accumulated upstream
differences. Positions after five tokens are `[0,1,2,3,4]`.

Lifecycle guards (`hybrid-state-results` / guard flags) verify: empty valid state;
invalid token and capacity rejection without modifying the prior valid state;
mid-layer failure invalidating model/KV/recurrent state; operation and hook changes
invalidating until reset; reset/replay restoration; release and reinitialization;
`FINAL_DEPTH=0`.

## Intervention

`intervention-results.json`:

- observation-only model hook leaves final hidden and logits bit-identical;
- changing the hook invalidates existing hybrid state;
- scaling only layer 6 changes complete-model output
  (`max abs 33.4` in final hidden for the probe);
- restoring the no-op hook and resetting reproduces baseline.

This is numerical programmability only; no semantic interpretation is claimed.

## Memory and performance

0.8B, cap 16, portable single-thread:

| Item | Bytes |
|---|---:|
| Model-owned total | 20,603,200 |
| Full-attention KV | 393,408 |
| Recurrent + conv state | 20,201,472 |
| Model hidden scratch | 8,192 |
| Token history | 128 |
| Caller logits buffer | 993,280 (excluded) |

Measured on the final run (`performance-results.json`):

- init 0.40 ms, alloc 1.94 ms;
- single-token trunk 2.73 s;
- tied F16 vocabulary projection 3.31 s;
- complete single token 5.89 s (runs varied ~5.9-6.3 s with machine load);
- five-token prefill 16.57 s (3.31 s/token; logits only on the last token).

The tied F16 vocabulary projection is the largest single cost (~56%). Portable
scalar GEMV dominates. No native F16 kernel, optimization, or 27B extrapolation is
claimed. Existing native Q8_0 boundaries were left optional and unused in the
portable acceptance run.

## Regressions

The five pre-existing 009G.1 broad-discovery failures were obsolete setup
assumptions: optional parallel words were used without loading
`src/interactive-parallel.fs`. Commit `aed35fa` fixes the active test/example setup
only; no assertion or tolerance changed. All five pass.

- Selected existing suite plus the complete 009G.2 suite: **124/124 passed** in
  600.3 s (`evidence/regression-tests.log`). This includes the 009D accepted set,
  full 009E/009F, 009G.1 chat sessions, the repaired 004/005/006 suites, SmolLM2
  complete execution, KV cache, architecture selection, backend independence,
  activation, and release blockers.
- Broad `unittest discover`: **135/135 passed** in 643.2 s
  (`evidence/full-discover.log`). The five historical failures are gone; no
  remaining pre-existing failures.

## Historical archives

All prior experiment files tracked at the starting commit remain byte-identical.
The new `experiments/009g2-qwen-model-execution/` tree is additive. The final
manifest is recorded in `regression-results.json`; no historical archive was
edited.

## Known limitations

- Qwen3.8-27B was inspected read-only and not executed. Its 65-block metadata
  (64 trunk + MTP), Q8_0 embedding, and BF16 untied output are fail-closed by this
  module.
- Complete-model gapped positions are not claimed; the block-level 009E contract
  retains that coverage. `forward-last` supports an explicit contiguous position
  base.
- Tool calls, vision, MTP/speculative decoding, training, API server, CLI
  integration, and new native kernels are out of scope.
- The mathematical Python reference covers full-attention blocks only; a
  memory-bounded independent Python full-model reference was not attempted.
- No performance optimization is claimed. The portable vocabulary projection is
  slow on this host.
- Qwen35 is not registered as a production-selectable architecture yet.

## Model used and duration

DeepSeek V4.1 Flash 1017 (OpenRouter). No Claude or Anthropic model was used.
Wall-clock implementation and validation: approximately 2.5 hours on 2026-12-01.

## Reproduction

```sh
# Complete-model acceptance (captures pinned intermediates in a temp dir).
python3 -m unittest -v tests.test_qwen_model_009g2

# Selected existing regressions, including 009E/009F/009G.1 and SmolLM2 suites.
python3 -m unittest -v \
  $(cat experiments/009g1-chat-sessions/accepted-regression-tests.txt) \
  tests.test_qwen_full_attention_009e \
  tests.test_qwen_recurrent_009f \
  tests.test_qwen_model_009g2 \
  tests.test_chat_sessions_009g1 \
  tests.test_transformer_block tests.test_gguf_loader \
  tests.test_interactive_gemv

# Rebuild evidence JSON from the latest metrics.
python3 experiments/009g2-qwen-model-execution/tools/collect_evidence.py
```

No model was downloaded; nothing was pushed or published.
