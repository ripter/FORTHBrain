# R002.V — Independent Claims Verification

**FORTHBrain — the programmable neural computer.**

An independent verification round over the claims that `README.md` and
`docs/research.md` make about this repository, plus the claims made by the two
most recent experiments (`R002.S`, `R002.P`). Every check below was performed at
the starting commit by re-deriving the claim from primary artifacts (Git tree
blobs, model files, archived raw measurement JSON, fresh executions) rather than
by re-reading the reports that state it.

- **Starting commit (actual):** `85910b8d793cd46783f0df2a2434119146996cd7`
  (`R002.P: overnight hardware research infrastructure`)
- **Final commit:** recorded in the completion report.
- **Model used:** MiniMax-M4 (`openrouter`, `minimax/minimax-m4`) through the
  OpenCode harness. No Claude or Anthropic model was used and no subagent was
  delegated (`AGENTS.md` model authorization respected).
- **Hardware:** Apple M3 Max (`12` P + `4` E cores, `128 GiB` unified memory),
  macOS `27.2.1` (`26B131`), Gforth `1.0.2` arm64, Apple clang `21.0.0`,
  Python `3.14.8`, NumPy `2.5.3`. See [`environment.json`](environment.json).
- **Scope:** claims that can be verified on this host with the models present.
  Claims that require hardware, models, or reference builds that are absent are
  listed as not verified rather than assumed.

## 1. Verdict summary

| # | Claim (source) | Verdict | Evidence |
|---|---|---|---|
| 1 | Historical experiment archives are unmodified (`R002.S`, `R002.P`, `AGENTS.md`) | **Verified** | [`evidence/archive-integrity-baseline.json`](evidence/archive-integrity-baseline.json) |
| 2 | The two recovery drafts are untracked and byte-identical | **Verified** | same |
| 3 | Reference Brain digests and sizes match the documented values (`README.md`) | **Verified** (3/3) | [`evidence/model-digests.txt`](evidence/model-digests.txt) |
| 4 | Model architecture facts: 30-layer Llama SmolLM2; 24-layer/1024/3584/8-2/interval-4 Qwen3.5-0.8B with 18 recurrent + 6 full-attention layers; 27B 64-layer trunk with excluded MTP block and no vision tensors | **Verified** (19/19) | [`evidence/model-metadata.txt`](evidence/model-metadata.txt) |
| 5 | Portable execution uses no Apple numerical libraries; no GPU; kernels are Forth-authored ARM64 generators | **Verified** (5/5) | [`evidence/engine-boundaries.txt`](evidence/engine-boundaries.txt) |
| 6 | R001 local-accuracy claim: "lower local numerical error on every evaluated operation family, by factors from about `1.96x` to `43,300x`" (`README.md`, `docs/research.md`) | **Qualified — wording overstates the archived data** | [`evidence/r001-ratio-recomputation.txt`](evidence/r001-ratio-recomputation.txt) |
| 7 | R001 reference-compatible profile: 100% byte identity at position zero for token `760` (64 layers, hidden state, 248,320 logits) | **Verified** — both digests reproduced exactly (section 7.5) | [`evidence/27b-pos0-reference-identity.json`](evidence/27b-pos0-reference-identity.json) |
| 8 | Engineering correctness: broad regression suite | **Verified** — `273/273` passed, `0` failed, `0` errors, `0` skipped | [`evidence/regression-full.log`](evidence/regression-full.log) |
| 9 | `R002.P` harness: 19/19 self-check byte identity | **Verified** — `19/19` PASS, every case `bytes_differ=0` | `experiments/r002b-benchmark-round/evidence/kern-r002p-harness-selfcheck.log` |
| 10 | `R002.P` harness: deliberately incorrect candidates are rejected | **Verified at `nw=1`; archived reproduction command does not reproduce the archived evidence** (section 7.1) | `…/kern-r002p-wrong-*.log` |
| 11 | `R002.P` oracle gate: `18/19` with a documented `nw=8` tree-order note | **Qualified** — fresh run gives `19/19`; the `nw=8` pooled-vs-portable difference is run-dependent (section 7.2) | `…/kern-r002p-oracle-incumbent.log` |
| 12 | `R002.S` hardware and performance claims (DRAM ceiling, kernel bandwidth, decode rates) | **Verified within run-to-run variation** (section 7.3) | `experiments/r002b-benchmark-round/REPORT.md` |
| 13 | Headline numbers quoted in `README.md`/`docs/research.md` trace to archived evidence | **Verified** (spot audit, section 8) | section 8 |

## 2. Provenance and integrity

`tools/verify_archives.py` compares the Git tree blobs of every tracked file
under `experiments/` at the starting commit against the working tree, using the
same method and manifest format as the `009I.4R.3`, `R002.S`, and `R002.P`
tools.

| Item | Result |
|---|---|
| Historical archive files at `85910b8` | `1,198` |
| Missing | `0` |
| Changed | `0` |
| Manifest SHA-256 | `9797151532649050860d1b10a44e15f01f2ed8dbe3ecc15aca5014a1be306051` |
| `tests/qwen27b-exec-009i2b.fs` | untracked, SHA-256 `14538532…` unchanged |
| `tests/qwen27b-generate-009i2b.fs` | untracked, SHA-256 `4f91d6a6…` unchanged |

`1,198` is the `1,184` reported by `R002.P` plus the `14` files that `R002.P`
itself added, which is the expected relationship.

The two untracked recovery drafts are pre-existing user files. They were left
untracked and unmodified, and nothing in this round writes to them.

## 3. Reference Brain provenance

Whole-file SHA-256 and `stat(2)` sizes of the three reference Brains:

| Brain | Documented digest | Measured | Size |
|---|---|---|---|
| `SmolLM2-135M-Instruct-Q4_0.gguf` | `bcc3af28…c04b03` | identical | `91,893,088` B |
| `Qwen3.5-0.8B-UD-Q8_K_XL.gguf` | `167183ae…3662805` | identical | `1,186,443,520` B (documented value) |
| `Qwen3.8-27B-UD-Q8_K_XL.gguf` | `af36ecb6…d990377` | identical | `31,457,991,680` B (documented value) |

All three digests and both documented sizes match `README.md` exactly.

## 4. Model architecture claims

`tools/verify_model_metadata.py` parses each GGUF with the repository's
independent parser (`tests/gguf_ref.py`; no engine code) and checks the
documented facts. Layer-type counts are derived from the tensor names actually
present in each block — full-attention blocks carry the four separate
projections (`attn_q/attn_k/attn_v/attn_output`), recurrent blocks carry `ssm_*`
tensors — rather than inferred from `full_attention_interval`.

`19/19` documented architecture claims verified, including:

- SmolLM2-135M is a 30-layer `llama` model.
- Qwen3.5-0.8B is exactly 24 layers, width `1024`, FFN `3584`, `8` query heads,
  `2` KV heads, full-attention interval `4`; `6` full-attention blocks
  (`3, 7, 11, 15, 19, 23`) and `18` recurrent blocks, with every block exactly
  one of the two kinds; vocabulary `248,320`.
- Qwen3.8-27B reports `block_count = 65`: a `64`-layer text trunk (`blk.0`…
  `blk.63`) plus one trailing MTP block (`blk.64`, identified by its
  `nextn.eh_proj/enorm/hnorm/shared_head_norm` tensors). The trunk contains `16`
  full-attention and `48` recurrent layers. No vision tensors exist in the
  executed GGUF (the projector lives in a separate `mmproj` file). Vocabulary
  `248,320`.

This confirms the `README.md` statement that "the execution configuration covers
the 64-layer text trunk; the trailing MTP block and vision are not executed".
Note that the raw GGUF metadata value is `65`, so any future reader checking
`block_count` directly should expect `65`, not `64`.

## 5. Engine-boundary claims

`tools/verify_engine_boundaries.py` scans `src/`, `backends/`, `architectures/`,
`forthbrain.fs`, and `cli.fs` (80 files) and inspects the linked libraries of
every `build/libforth*.dylib`:

| Claim | Result |
|---|---|
| No Apple numerical library references in engine/backend/architecture code | PASS (`0` code hits) |
| No Metal/GPU references | PASS (`0` hits) |
| No native numerical dylib links Accelerate/vecLib/BNNS | PASS (`11` dylibs inspected, all link only `libSystem`) |
| ARM64 kernels exist as Forth generator sources | PASS (`10` `generate-*.fs`, `10` `bind-*.fs`) |
| Generators have emitted assembly | PASS (`11` `*-forth-neon.s` files) |

## 6. R001 local-accuracy claim — qualified

`tools/recompute_r001_ratios.py` re-derives every comparison in
`experiments/r001-numerical-fidelity/r001_1_oracle/r001_1_results.json` that has
both a FORTHBrain precision-preserving result and a pinned-GGML result against
the independent exact oracle, and recomputes `ratio = ggml_rmse / forth_rmse`.

`43` comparable rows:

| Bucket | Count |
|---|---:|
| FORTHBrain lower error (`ratio > 1.01`) | `31` |
| Tie within 1% | `10` |
| GGML lower error (`ratio < 0.99`) | `2` |

Observed win range: **`1.04x` … `54,988x`**, against the published
"`1.96x` … `43,300x`".

What the archived data supports:

- The two published endpoints are real rows: SwiGLU on real 27B activations is
  `1.957x`, and BF16 GEMV Regime A on real 27B `blk.3.attn_q` is `43,294x`.
- FORTHBrain's portable binary64 kernels are closer to the exact oracle than
  pinned GGML on every operation family where the two differ materially.

What the published wording does not carry:

1. **The range is a selection, not the extremes of the suite.** Eleven
   additional wins fall below the published minimum (down to `1.038x` for
   DeltaNet state on 27B L62 t7, `1.166x` for RMSNorm on 27B `attn_norm`
   `n=5120`, `1.003x` for the composed D1 pipeline), and three rows exceed the
   published maximum (BF16 Regime A synthetic `54,988x`, and the cancellation
   dot where FORTHBrain is exactly correct).
2. **"Every evaluated operation family" glosses over ties and one marginal
   loss.** Ten comparisons are ties within 1% — all of the Q8_0 GEMV Regime A
   rows (where activation quantization dominates and every implementation
   carries the same `1.173e-3` RMSE), the composed D1 pipeline (`1.003x`), and
   the native `fused2` Q8_0 GEMV versus GGML *unrepacked* on real 27B data
   (`0.9944x`). Two comparisons are marginal losses: native `fused2` Q8_0 GEMV
   in Regime B on synthetic data (`0.977x` vs repacked, `0.957x` vs unrepacked).
3. **"Default kernels" is ambiguous for Q8_0 GEMV.** The accuracy leader in the
   archive is the portable binary64 scalar path (`3.45e-9` RMSE, `0 ULP`); the
   native `fused2` kernel that production binds for Q8_0 GEMV measures
   `2.34e-8` and is not more accurate than pinned GGML unrepacked. A reader of
   "FORTHBrain's default kernels" can reasonably take that to include the native
   path.

This is not a new discovery by this round: the repository's own independent
verification already classified the claim as **Qualified** and stated that
"`1.96×–43,300×` is a selection of results, not a range covering the suite"
(`experiments/r001r-independent-verification/claim-verification.md`). The
finding here is that `README.md` and `docs/research.md` still carry the
unqualified wording at the current HEAD.

Recommended correction (to be issued as a new document or an erratum, not a
silent rewrite, per the archive's correction policy):

> On the tested operations and inputs, FORTHBrain's precision-preserving
> portable kernels were closer to the independent exact oracle than pinned GGML
> wherever the two differed materially — by factors from about `1.04x` to
> `54,988x` across all 43 archived comparisons, with `1.96x` (SwiGLU) and
> `43,300x` (BF16 Regime A) as the headline real-27B cases. Ten comparisons are
> ties within 1% (Q8_0 GEMV Regime A, the composed D1 pipeline, and the native
> `fused2` Q8_0 GEMV versus GGML unrepacked), and the native `fused2` Q8_0 GEMV
> is marginally less accurate than GGML unrepacked on synthetic Regime B inputs.

## 7. Regression suite, `R002.P` harness, and `R002.S` claims

### 7.0 Broad regression suite

`python3 -m unittest discover -s tests -p 'test_*.py' -v` at the starting
commit:

| Metric | Result |
|---|---|
| Tests run | `273` |
| Failures / errors / skipped | `0` / `0` / `0` |
| Wall time | `1,747.916 s` (`29.1 min`) |
| Test modules covered | `47` (all `tests/test_*.py`) |
| Exit status | `0` |

This covers every module added since the archived `009I.4A` broad run
(`246/246`), including the `009I.4C/D/D.1/R/R.1/R.2/R.3`, `R001.2`, `R001.M`,
and `R002.*` suites, the `27B` acceptance and block-execution modules, and the
`0.8B`-versus-pinned-`llama.cpp` generation module. No test was modified,
skipped, or filtered.

### 7.1 `R002.P` wrong-candidate rejection — the archived command does not reproduce

`R002.P` reports that the harness rejects two deliberately incorrect kernels
(`wrong.bf16.offset`, `wrong.bf16.f32acc`), and its `REPORT.md` section 7 gives
this reproduction command:

```sh
FB_R002P_KERNEL_FILE=$PWD/experiments/r002p-hardware-research-preparation/tools/r002p-wrong-candidates.fs \
FB_R002P_REF=bf16.fused2 FB_R002P_CANDIDATE=wrong.bf16.offset \
gforth-fast experiments/r002p-hardware-research-preparation/tools/r002p-harness.fs
```

Run at the same commit, that command **crashes with SIGSEGV** (`exit 139`)
after the first case. The first case reproduces the archived evidence exactly:

```
R002P FAIL GEMV label=real-attn-q M=4096 K=1024 nw=1 … bytes_differ=10234  maxabs=1.2291192356497
```

(archived: `bytes_differ=10234`, `maxabs=1.2291192356497` — identical.) The
next case in the archived driver is the same tensor at `nw=8`, which dispatches
the *portable* demonstration kernel through `pool-gemv-rowbytes`; that path
faults (`Invalid memory address` in `src/parallel-gemv-q4_0-q8_0.fs`). The same
crash occurs for `wrong.bf16.f32acc` and for the oracle-gate variant.

Cause: the archived evidence was produced by an **unarchived working-copy
variant** (`build/r002p/r002p-harness-wrong.fs`) whose case matrix is restricted
to `nw=1` for GEMV. The archived driver has no such restriction, so:

- the *claim* ("the harness rejects deliberately incorrect candidates") is
  **verified at `nw=1`**, with byte-identical numbers to the archive;
- the *archived reproduction command* is **not sufficient** to reproduce the
  archived evidence;
- `USAGE.md` states that the wrong candidates "are only run at `nw=1` (they are
  not pool-dispatch safe); documented in the driver" — that restriction is not
  present in the archived driver.

A driver that dispatches an arbitrary kernel xt through the worker pool without
checking pool-safety is a latent hazard for the upcoming Neon assignment: a
researcher's experimental portable kernel can crash the harness instead of being
measured. The archived diff between the two drivers is preserved in
`experiments/r002b-benchmark-round/evidence/r002p-harness-wrong-variant.diff`.

### 7.2 `R002.P` oracle gate — the `nw=8` note is run-dependent

`R002.P` records `18/19` PASS for `bf16.portable` versus `bf16.fused2` under the
oracle gate, with the single FAIL being the `nw=8` pool-partitioned case
(`bytes_differ=3`, `maxabs=0.00371295074000955`) explained as a tree-order note.

The fresh run at the same commit gives **`19/19` PASS** with no FAIL. The
pooled `nw=8` result therefore differs from the portable binary64 reference in
some runs and not others — the archived note describes a possible outcome, not a
stable property. Nothing in the archive should be read as "the `nw=8` case
always differs by 3 bytes".

### 7.3 `R002.S` hardware and performance claims

Re-measured in `R002.B` (see that report for the full tables):

| `R002.S` claim | Fresh measurement | Verdict |
|---|---|---|
| CPU DRAM read ceiling `127.15 GB/s` at 10 threads | `125.42 GB/s` at 10 threads; `123.35–126.00 GB/s` across `4–16` threads; `88.70 GB/s` single-threaded (archived `90.95`) | Consistent within ~1.5%; the "ceiling" is `~125–126 GB/s` in this run rather than `127.15` |
| `0.8B` decode `68.9–69.5 tok/s` (8w, batch 8) | `69.6–70.3 tok/s` | Verified |
| `27B` decode `3.63–3.70 tok/s` (10w, batch 8) | `3.63–3.65 tok/s` | Verified |
| BF16/FP16 single-worker `21.3–21.6 GB/s` vs Q8_0 `62.9 GB/s` | `20.1–23.3 GB/s` (BF16/FP16) vs `63.9 GB/s` (Q8_0) | Verified |
| Portable `0.8B` decode "seconds per token" (`009H`: `4.82 s/token`) | `4.73–4.78 s/token` at 1 worker | Verified |
| Native `0.8B` decode "tens of milliseconds per token" | `53.5–55.2 ms/token` at 1 worker, `14.2 ms/token` at 8 workers | Verified |

Two archive-hygiene observations about `R002.S`:

1. The archived kernel log and `current-bottlenecks.json` disagree for four of
   six GEMV entries (e.g. Q8_0 `ffn_gate` `nw=1`: log `60.93 GB/s`, JSON
   `62.89 GB/s`) and for two of three elementwise timings, so the JSON is not a
   summary of the archived capture. The two `nw=8` values do match exactly.
2. The archived `kernel-bench-small.log` has no `SILU_MUL` line, while a fresh
   run of the same tool emits one.

### 7.4 Unit labelling defect in two archived tools

`bench-kernels-small.fs` and the `R002.P` harness print
`bytes / median_us * 1000` under the label `GB/s`. That value is `10^6` times
the decimal GB/s it appears to name (`60928000. GB/s` is `60.93 GB/s`). The
`R002.S` JSON normalised it, but the raw logs — which are the archived evidence —
are mislabelled. `R002.B`'s collector normalises the values and records the raw
printed number alongside, so no reader has to guess.

### 7.5 27B position-zero reference-compatible byte identity

`tools/verify_27b_pos0_reference_identity.py` re-runs the recorded single-token
pass at the current HEAD with the configuration `R001.M` used — pure portable
execution (`FORTHBRAIN_PORTABLE_CORE=1`, `FORTHBRAIN_LIBDIR` unset) plus
`q35m-use-reference-compatible` — and hashes the dumped final hidden state and
full logits. The log confirms the reference-compatible portable bindings were
active (`quantize-f32>q8_0-scalar`, `gemv-q8_0-q8_0-ggml`,
`rms-norm-f32-ggml-exact`, `ssm-*-ggml`, `causal-gqa-attn-cached-f32`).

| Quantity | Expected (`R001.M` / `009I.4A`) | Measured | Verdict |
|---|---|---|---|
| Hidden SHA-256 | `d6aa798f126f870976cecc9e9aeb6d548e5753cd34becdd0910b40603ad97b31` | identical | PASS |
| Hidden size | `20,480` B (`5,120` binary32) | `20,480` B | PASS |
| Logits SHA-256 | `4c9707b1bb7649300b02020d40644781b19ef4dd51930f7658aa169f4650a30e` | identical | PASS |
| Logits size | `993,280` B (`248,320` binary32) | `993,280` B | PASS |
| Run | — | exit `0`, `55.3 s` wall, no timeout | PASS |

This is position-zero evidence only. It does not extend to multi-token
agreement, which the archives record as unresolved, and this round did not
re-test it.

### 7.6 Environmental note affecting `R002.B` timings

An unrelated workload was intermittently active on this host during the
benchmark round (another agent session in a different project, plus a
long-running `gateway.py`). Correctness results are unaffected; timings are, and
the effect is quantified in `R002.B` section 6 with per-step load averages.
See `experiments/r002b-benchmark-round/evidence/external-load-observation.txt`.

## 8. Documentation-to-evidence traceability audit

Each headline number in `README.md`/`docs/research.md` was traced to the archive
that records it:

| Published statement | Archive source | Status |
|---|---|---|
| Parallel GEMV: `315.6 µs` at 1 worker → `48.6 µs` at 8 (`6.49x`, `81.2%` efficiency) | `003a-parallel-gemv/REPORT.md` (also in `raw-results.csv`/`scaling-results.csv`) | traces |
| `~128 GB/s` DRAM-streaming saturation; within ~1% of persistent multithreaded GGML | `003a` (`99.9%–101.3%` at `T=8..12` on `131072×4096`) | traces |
| Native kernels: portable `4.82 s/token` → `123.7 ms/token` (1w) with bit-exact FP16/BF16 agreement | `009h-qwen-native-acceleration/REPORT.md`, `baseline-results.json` | traces |
| Bounded six-token completion matched pinned `llama.cpp` token-for-token | `009g3-qwen-generation-cli/REPORT.md` | traces |
| 27B generated "Hello! How can I help you today?" from `Hi`, matching pinned `llama.cpp` | `009i2b4`/`observations.json` (`candidate_text == reference_text`) | traces |
| 27B chat: ~28 GiB RSS, tens of seconds prefill, ~1 tok/s | `009i3`/`REPORT.md` (`29,745,741,824 B` = `27.70 GiB`; `1.00–1.15 tokens/s`) | traces |
| Experiment 008 observed all `30 × 1,536 = 46,080` activations; `all_5_criteria_met` withdrawn | `008`/`REPORT.md`; `008b-review-remediation/scientific-erratum.md` | traces |
| Pure Forth F03 unresolved at `16/19`; host-`libm` `19/19` is diagnostic only | `r001_4_f03/summary.md`; `r001r`/`claim-verification.md` | traces |
| Reference-compatible profile: `48/48` blocks and 100% position-zero byte identity | `r001m`/`integration-results.md`; `r001r` (**Verified**) | traces (re-executed in section 7) |

No published headline number was found that has no archive backing. The one
wording problem found is in section 6.

### 8.1 Documentation currency

Two rows of the `README.md` roadmap table no longer match the repository state
at the starting commit:

| Roadmap row (as published) | Repository state at `85910b8` |
|---|---|
| `1 \| Complete-model performance engineering \| Next assignment (009I.4)` | The `009I.4` series is complete through `009I.4R.3` (`009I.4A`, `009I.4C`, `009I.4D`, `009I.4D.1`, `009I.4R`, `009I.4R.1`, `009I.4R.2`, `009I.4R.3`), and `R002.S`/`R002.P` have since followed. |
| `2 \| Incremental conversation state reuse \| Planned` | Delivered by `009I.4C` (incremental conversation) and `009I.4D.1` (conversation usability); `README.md`'s own "Established and validated" list already credits dynamically sized multi-turn history. |

This is staleness rather than a false claim, but the roadmap is the document a
new reader uses to decide what is next, so it should be refreshed.

## 9. Reproduction

```sh
export PATH="/Users/<user>/local/gforth-1.0.2/bin:$PATH"
export FORTHBRAIN_LIBDIR="$PWD/build" XDG_CACHE_HOME="$PWD/build/gforth-cache-009"
export OPENBLAS_NUM_THREADS=1 TERM=dumb

python3 experiments/r002v-claims-verification/tools/verify_archives.py
python3 experiments/r002v-claims-verification/tools/verify_model_metadata.py
python3 experiments/r002v-claims-verification/tools/verify_engine_boundaries.py
python3 experiments/r002v-claims-verification/tools/recompute_r001_ratios.py
python3 experiments/r002v-claims-verification/tools/verify_27b_pos0_reference_identity.py
python3 -m unittest discover -s tests -p 'test_*.py' -v
```

All tools are read-only with respect to the repository; temporary products are
written under the ignored `build/` tree.
