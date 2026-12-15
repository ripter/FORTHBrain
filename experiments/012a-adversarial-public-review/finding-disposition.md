# 012A — Finding register and dispositions

**Assignment:** 012A · **Recorded:** 2026-12-15 · **Register version:** 1.0
**Sources:** `REPORT.md` (consolidated, byte-for-byte) and `research_notes/*.md` (nine notes, byte-for-byte), as preserved in this archive.
**Machine-readable counterpart:** [findings.json](findings.json) (same IDs and dispositions).

## 0. Policy

- The recovered review is an **adversarial artifact** (fictional competitive role-play;
  see [REVIEW-METHODOLOGY.md](REVIEW-METHODOLOGY.md)). Its verdicts are inputs, not
  conclusions. This register dispositions every finding on its own evidence.
- **Later evidence governs.** Where the review conflicts with archived or later project
  evidence, the conflict is recorded here and the register takes the position supported
  by the better evidence.
- **No silent edits** to recovered documents. Corrections are additive (errata pattern).
- **012A changes no production source.** Runtime defects are dispositioned
  `accepted-deferred-to-012c` and handed off; 012B corrects active public claims only.
- Historical defects already corrected are dispositioned `accepted-already-corrected`
  and are **not reopened** as current claims.
- Failed attacks are **preserved with their attached limitations** (§4).

### Disposition vocabulary

Extends the `008b-review-remediation` precedent (Fixed / Corrected through documentation
/ Confirmed limitation / Deferred with justification / Disputed with independent
evidence) for the 012A→012B→012C split:

| Disposition | Meaning |
|---|---|
| `accepted-corrected-in-012b` | Accepted; an active public surface (site/README/docs/ledger) is corrected in 012B. |
| `accepted-deferred-to-012c` | Accepted; production-source/runtime remediation deferred to 012C with handoff. |
| `accepted-confirmed-limitation` | Accepted as a true limitation; documented, no code change required. |
| `accepted-already-corrected` | Accepted as a historical defect already withdrawn/corrected in the public record; register confirmation only. |
| `partially-accepted` | Accepted in part with an explicit correction or qualification; later evidence governs the rest. |
| `recorded-subjective-criticism` | Recorded as reviewer opinion, not a factual defect. |
| `rejected-failed-attack` | The attack did not survive; preserved with its attached limitations (§4). |
| `open-question` | Neither accepted nor rejected; unresolved, routed to the research backlog. |
| `recorded-verification` | A verification the reviewer performed, recorded as outcome/evidence; no independent disposition. |

Entry `kind` is one of `finding`, `verification`, `evidence`.

### ID scheme

- `R01`–`R10`: the report's ten headline findings, in the report's own numbering.
- `R11`–`R78`: additional report findings in document order (sections: seven pages,
  benchmark audit, Forth/engineering, science, process, product).
- `N01`–`N06`: findings appearing in the research notes but not separately numbered in
  the report, each driving an action or an explicit preservation statement.

---

## 1. Headline findings (report §"Ten findings survive the strongest defense")

### R01 — The ten-thread memory comparison was never isolated
- **Kind:** finding · **Report label:** MISLEADING PRESENTATION · **Severity:** high for
  deployment decisions · **Confidence:** very high · **Source:** report finding 1;
  `research_notes/performance.md`, `research_notes/method.md`.
- **Substance:** "applies specifically to the matched 10-thread comparison"
  (`site/benchmarks.html:78–101`). The C driver emits one `BENCH_RSS` per process **after**
  the thread loop (`llama-bench-011a.c:167–202`); the runner copies one scalar into every
  thread cell (`run_cpu_bench_011a.py:269–287`). Stage 2 peaks: FORTHBrain 10-thread
  process 29,766,434,816 B (F10) and a separate 12-thread observation 29,766,909,952 B;
  llama.cpp repack-off 31,735,595,008 B and repack-on 56,336,662,528 B are **stage-process
  maxima over [10, 12, 16] threads and both prompts**. No isolated ten-thread llama.cpp
  RSS value exists.
- **Survives:** yes — **attribution only**. Real peaks; both alternatives shown; the peak
  might already have occurred at ten threads.
- **Disposition:** `accepted-corrected-in-012b`.
- **012B action:** replace the matched-thread RSS claim on every active surface with the
  corrected wording: *observed Stage 2 whole-process peak RSS was 27.72 GiB for
  FORTHBrain's ten-thread process, compared with 52.47 GiB for llama.cpp with repacking
  enabled and 29.56 GiB with repacking disabled; each llama.cpp process exercised 10, 12
  and 16 threads; these are observed process peaks, not isolated matched-thread memory
  measurements* (~47.2% vs repacked; ~6.2% vs unrepacked; distinguish RSS from minimum
  RAM / private footprint / steady-state / model size / per-request). Relabel chart and
  tables; link raw stage logs directly.
- **Follow-up:** isolated fresh-process RSS per engine×threads×prompt belongs to the 012C
  counterbenchmark / research backlog (see R40, RB-1).

### R02 — A handled chat error breaks the declared Forth stack contract
- **Kind:** finding · **Report label:** VERIFIED DEFECT · **Severity:** medium in a
  persistent service · **Confidence:** very high (static) · **Source:** report finding 2
  and §"The strongest adverse source excerpt"; `research_notes/engineering.md` item 1.
- **Substance:** `api-chat-guarded` (`tools/server/api.fs:1797–1826`) saves only the
  exception code after a two-input `catch`. Under standard `CATCH`/`THROW` semantics a
  handled failure restores **two** slots; the JSON caller (`api.fs:1828–1841`) and
  connection loop (`api.fs:1986–1997`) never remove them → **net +2 data cells per handled
  throw**. CLI analog: `cli-load-with` (`tools/cli/cli.fs:504–544`) catches three restored
  slots, consumes only the code. The lifecycle fixture `catch-code`
  (`tests/model-lifecycle-010a1.fs:52–57`) declares one output but a failed `fb-load`
  returns three restored slots. No observed crash or exhaustion rate is claimed; this is a
  static proof, not a reproduced runtime incident.
- **Survives:** yes. Existing HTTP/serializer tests do not observe this guard's depth.
- **Disposition:** `accepted-deferred-to-012c`.
- **012C action (handoff):** discard exactly the restored arguments on the failure branch
  (server: `2drop`; CLI: three slots), preserving the exception; follow the engine's
  failure-only cleanup pattern (`src/generate-cached.fs:252–267`); assert `depth` and
  `fdepth` across rejection and recovery, including the fixture helpers.

### R03 — The original experiment reported a confirmation test it did not perform
- **Kind:** finding · **Report label:** VERIFIED DEFECT (historical) · **Severity:** high
  historically, reduced after correction · **Confidence:** very high · **Source:** report
  finding 3; `research_notes/science.md`, `research_notes/process.md`.
- **Substance:** the 008 protocol required Holm–Bonferroni adjustment; the original runner
  used an unadjusted interval plus a point comparison; `held-out-results.json`
  (`:123–130`) nonetheless recorded `"all_5_criteria_met": true`. Two runner-up effects
  were attached to the wrong interventions (named e696/e662 ADD ALL; actual `dev_top2/3`
  were e524/e801 MUL 3 EXACT, −0.309205 and −0.082157; replaying the named edits yields
  +0.052466 and −0.005154).
- **Survives:** yes **as a failure of historical validation**; **no** as a charge that the
  current release still claims five passes.
- **Disposition:** `accepted-already-corrected`. 008B withdrew the claim; 008C found the
  runner still emitted it; 008D removed it (missing criterion recorded `not_evaluated`,
  two-sided df=7 Holm t sensitivities 5.42466×10⁻⁸ / 7.58493×10⁻⁷ / 5.77629×10⁻⁵ with
  unchanged rejection decisions); the active gate passes `multiplicity_result=None` and
  emits `unverified_pending_prospective_multiplicity_correction` on descriptive success.
- **012B action:** none beyond ensuring active surfaces link the superseding decisions
  (covered by R39/R71 stale-summary cleanup). Not reopened as a current claim.

### R04 — "Only archived" is contradicted by the archive
- **Kind:** finding · **Report label:** VERIFIED DEFECT · **Severity:** medium for
  evidence control · **Confidence:** very high · **Source:** report finding 4;
  `research_notes/performance.md`, `research_notes/process.md`.
- **Substance:** `README.md:111–115` and the 011E erratum call 009I.4D the **only**
  archived cross-engine 0.8B comparison, but 009I.4A (`REPORT.md:99–116`) separately
  tabulates **111.4 vs ~627 tok/s** on W3 (sequential FORTHBrain vs batched llama.cpp;
  decode 71.2 vs 85.5). 4D is the more pertinent **batched** comparison
  (182.75 vs 626.84, ≈3.430×, matching eight IDs).
- **Survives:** yes — **not an attack on the corrected 3.4× loss**.
- **Disposition:** `accepted-corrected-in-012b`.
- **012B action:** on every active surface (README, `docs/benchmarks.md`, `docs/faq.md`,
  site), replace "only archived cross-engine 0.8B comparison" with "the historical
  **batched** W3 comparison cited here (009I.4D)", distinguish sequential-vs-batched
  methods, and point directly at the 011E erratum. Additive note recorded in the 012B
  archive; historical erratum text itself is not rewritten.

### R05 — The client guide gives the wrong meaning for a seed
- **Kind:** finding · **Report label:** VERIFIED DEFECT · **Severity:** medium for
  reproducibility · **Confidence:** very high (static) · **Source:** report finding 5;
  `research_notes/engineering.md` item 3.
- **Substance:** `docs/sillytavern.md:58–62` says "`-1` uses server RNG/unseeded step
  unless set." Code: any supplied integer is marked set (`api.fs:746–750`,
  `1692–1697`) and applied even after greedy mode selection (`api.fs:1308–1321`);
  `fb-seed` rewrites all four generator cells (`src/sampler.fs:17–53`). A seeded greedy
  turn can reset the stream used by a later unseeded probabilistic turn. Cross-request RNG
  isolation is an **open question of intended policy** (the snapshot/restore contract
  covers "mode + parameters", not generator cells).
- **Survives:** yes for the guide.
- **Disposition:** `accepted-corrected-in-012b` (guide wording) + `open-question`
  component (sentinel/range/generator-lifetime policy).
- **012B action:** correct `docs/sillytavern.md` to describe the implemented behavior
  (any integer seed is honored deterministically; no `-1` sentinel exception) and state
  that seeded calls reset the generator. **012C follow-up:** define sentinel, signed
  range, and generator lifetime; test a seeded turn between two controlled probabilistic
  turns (handoff RH-5).

### R06 — "Validated Context" mixes capacity with actual sequence length
- **Kind:** finding · **Report label:** MISLEADING PRESENTATION · **Severity:** high for
  long-context users · **Confidence:** very high · **Source:** report finding 6;
  `research_notes/product.md`.
- **Substance:** `site/index.html:119–124` says "16K verified" (0.8B) and "1–16384
  tested" (27B). The 010C.2 matrix reports **~8,269–8,291 occupied positions** at 16K
  capacity for 0.8B (32K stretch exercised 26–57 tokens), and the 27B 16K-capacity test
  **started with a 217-token prompt**; 32K was allocation/step only. Separately,
  `docs/models.md:53` says "validated inference and benchmarks used `ctx <= 4096`" while
  010C.2.R ran **4,110 prompt tokens** at capacity 8,192 with exact reuse/replay logits
  (first prefill 1,263.6 s under memory pressure; appended turn 9.13 s) — the opposite
  direction error (see R74).
- **Survives:** yes — **as ambiguous qualification, not evidence those windows fail**.
- **Disposition:** `accepted-corrected-in-012b`.
- **012B action:** split "Tested" from "Stretch/allocation-only" on the site model table
  and in docs; present verified positions (0.8B ~8.3K at 16K; 27B tested lengths) first;
  reconcile `docs/models.md` with 010C.2.R; keep the authors' own qualification ("not a
  qualification of every position through 8192, 16384 or 32768").

### R07 — A progress exception can block the next model load
- **Kind:** finding · **Report label:** VERIFIED DEFECT · **Severity:** medium for
  embedders · **Confidence:** high (conditional static proof) · **Source:** report
  finding 7 and §"Other contracts"; `research_notes/engineering.md` item 2.
- **Substance:** `src/model-load.fs:109–124` requires both flags clear after a failed
  swap, but `src/brain.fs:49–80` sets `brain-is-open` before `forthbrain.fs:324–361`
  sends the quarter-progress notification, before the guarded architecture catch and
  `1 fb-ready !`. `src/progress.fs:39–55` calls application code directly. A callback
  throwing there leaves the mapping open while `fb-close` exits early on false readiness;
  the next open meets "a Brain is already open (close first)". The default callback is
  inert; the progress test installs its callback **after** opening; nothing establishes
  that ordinary CLI callbacks throw.
- **Survives:** yes — **for a throwing callback**.
- **Disposition:** `accepted-deferred-to-012c`.
- **012C action (handoff):** put all post-acquisition work under staged cleanup
  independent of readiness; test throwing callbacks at every load notification; assert
  both flags and a successful reload (handoff RH-2).

### R08 — The "full" AI inventory overlooks explicit records
- **Kind:** finding · **Report label:** VERIFIED DEFECT · **Severity:** low for
  execution, medium for audit trust · **Confidence:** very high · **Source:** report
  finding 8; `research_notes/process.md`.
- **Substance:** `site/index.html:89–92` advertises a "full AI model contribution
  inventory". `AI-DEVELOPMENT.md:65–68` says model IDs were not explicitly recorded for
  007D and 008, yet `experiments/007d-native-attention/environment.json:2–5` and
  `experiments/008-activation-research/environment.json:1–5` both identify
  `openrouter/google/gemini-4-neon` on line 4. The linked ledger already gets this right.
- **Survives:** yes — **an indexing error**. Nothing here establishes false authorship.
- **Disposition:** `accepted-corrected-in-012b`.
- **012B action:** site wording → "Documented AI Model Contributors" (per terminology
  directive); correct the `AI-DEVELOPMENT.md` 007D/008 note additively (IDs are recorded
  in both `environment.json` files); generate the inventory from assignment records and
  date its cutoff.

### R09 — An internal edit adds little decision evidence beyond a constant
- **Kind:** finding · **Report label:** VALID LIMITATION · **Severity:** high for a
  semantic-control interpretation · **Confidence:** high within this sample ·
  **Source:** report finding 9 and §"A constant offset predicts 63 of 64";
  `research_notes/science.md`.
- **Substance:** two development means `c = −0.63003, +0.58932` (fitted on development
  rows only) predict positive iff `M_baseline + c > 0`: agreement **32/32 and 31/32**
  across the two edit arms (63/64 = two edits of the same 32 cases, not 64 independent
  trials); sole mismatch opposite-dose ID 93 (predicted +0.00331 vs observed −0.09551).
  Full-vocabulary top-1 accuracy moves **28→26/32** in each direction; only 4/32 (primary)
  and 2/32 (opposite) top-id choices change. The primary shift actually ranges −0.891 to
  −0.434 (not literally constant); neutral controls shift the same way (12/12 each way).
  The offset comparison shows little incremental decision-level evidence for contextual
  selectivity.
- **Survives:** yes **against contextual selectivity**; **no against causal influence** on
  this margin (identity, reversal, dose response, direct buffer edit are real causal
  checks).
- **Disposition:** `accepted-confirmed-limitation`.
- **012B action:** replace "unconditional output-label logit bias" with the tested scope
  ("both displayed prompts' label margins shifted in the same direction under each dose;
  this does not isolate sentiment") on all active surfaces (see R18).
- **Research backlog (RB-2):** cross sentiment content with randomized label codes and
  reversed mappings, synonyms, non-sentiment uses, blind free responses; test
  content × intervention interaction beyond a fixed offset; state-swap/ablation/rescue;
  prompt-only vs final-only doses; off-task accuracy/perplexity.

### R10 — The benchmark leaves the most relevant CPU alternative unmeasured
- **Kind:** finding · **Report label:** VALID LIMITATION · **Severity:** high for a
  purchasing claim · **Confidence:** high in settings, unknown effect · **Source:**
  report finding 10 and §"Hardware order, kernels and fidelity";
  `research_notes/method.md`.
- **Substance:** 011A compares an opt-in native FORTHBrain profile against a BLAS-off
  custom C driver. At the llama.cpp pin, **Apple BLAS defaults on**; the custom driver
  does **not attach a thread pool** (upstream `llama-bench` does); the generic GGML CPU
  `ggml_vec_dot_bf16` has **no explicit ARM NEON path** (fallback: expanded pairs, double
  sum) while Q8 has ARM repacking; the project itself estimates **~4.89 GB of BF16 work
  per step**. These are source-level observations, not disassembly, observed dispatch,
  bus traffic, or measured attribution.
- **Survives:** yes — **as a limit on generalization**. Whether appropriate tuning closes
  the gap is an **open question**.
- **Disposition:** `accepted-confirmed-limitation` + `open-question` (counterbenchmark).
- **012B action:** disclose these limits on benchmark surfaces (no claim of optimality
  across untested flags/hosts already exists; make the specific unmeasured alternatives
  explicit).
- **Research backlog (RB-3) / 012C:** the counterbenchmark protocol (R40).

---

## 2. Additional report findings

### Seven pages section

- **R11 — Overview/quick-start framing.** KIND finding · SUBJECTIVE CRITICISM of "The
  programmable neural computer" and "Radical Engineering Transparency"; MISLEADING
  PRESENTATION risk in "Load GGUF models", "zero-build portable Forth",
  "OpenAI-compatible", "Validated Context"; metadata description lacks the visible scope
  callout. The visible alpha callout, three downloads, pinned digest and explicit
  exclusions strongly counter concealment charges. **Disposition:**
  `recorded-subjective-criticism` (tagline retained per owner directive) +
  `accepted-corrected-in-012b` for the metadata/lead scope wording. 012B: social/meta
  copy carries the scope; lead keeps "FORTHBrain — The programmable neural computer" but
  adds the experimental scope adjacent to it.
- **R12 — Quick Start execution context and Demo A captures.** KIND finding · VALID
  LIMITATION. The quick-start block begins with model-directory setup and assumes
  checkout/runtime; the site SVG shows 12 vs 24 token limits (portable 4.46/3.75 vs
  native 323.16/266.75 tok/s) while an archived 011A transcript shows 4.25/3.66 and
  303.55/252.48 at 31 prompt tokens, one worker, B1. Do not merge captures or infer
  falsification from different rates. **Disposition:**
  `accepted-corrected-in-012b`. 012B: "Start in the checkout containing `cli.fs` after
  Installation; ~92 MB is the model download; verify its digest; Demo A uses `Hello`, 12
  portable or 24 native tokens; illustrative sessions, not matched trials"; label model
  memory consistently (working set vs buffers+mmap vs process peak).
- **R13 — Benchmarks page labels combine scopes.** KIND finding · MISLEADING
  PRESENTATION. "Best Measured Configuration per Engine ({8,10,12,16} Threads)" is a set
  of phase winners; "Matched 10-Thread & Peak RSS Comparison" combines different process
  scopes. The page's own warning ("Do not combine…") cannot fix the collection.
  **Disposition:** `accepted-corrected-in-012b`. 012B: "Best confirmed median per phase
  after a four-count screen" and "Ten-thread rates; separate whole-process peaks:
  FORTHBrain 10, llama.cpp 10→12→16 per mode, both prompts"; link screen/confirmation/raw
  samples directly.
- **R14 — Throughput figure wording defects.** KIND finding · VALID LIMITATION + VERIFIED
  DEFECT (label) + UNSUPPORTED CLAIM. (a) ambiguous `t` axis → `tokens`/`threads`; add
  warmup and spread; label "W3 55 / CARD 185 input tokens; eight greedy choices, seven
  timed forwards; n=5 per confirmed cell". (b) "token 0 already forwarded during prefill"
  is wrong: **prefill produces the logits for choice 0; choices 0–6 are fed back** (token
  0's logits come from prefill; token 0 itself is the first decode input). (c) "matched
  100% identically across all runs" → "Eight generated IDs per prompt agree in all 128
  timed rows; warmup IDs unreported." (d) **expf label is a verified defect**: the emitters
  widen, call `bl _exp` (scalar binary64 system `exp`), and narrow — say "scalar binary64
  system `exp` per element". (e) "GPU execution on llama.cpp is much faster" is
  unsupported **in this comparison** → "No Metal or quantized-KV comparison here."
  **Disposition:** `accepted-corrected-in-012b` on all surfaces (site, SVG, README,
  docs/benchmarks.md, docs/research-index.md).
- **R15 — Memory/0.8B chart framing.** KIND finding · MISLEADING PRESENTATION (label) +
  FAILED ATTACK (hidden-loss suggestion). Best fair screenshot is the full 1040×420 memory
  + 0.8B contrast SVG with "Where llama.cpp Is Faster & Explicit Boundaries", retaining
  both zero-based panels, all three memory values, legend, labels, historical qualification
  and bottom note. Recommended caption: "Stage 2 process peaks: 27.72 GiB versus 52.47
  repacked or 29.56 unrepacked, with different thread scopes. Separate historical batched
  0.8B W3 prefill favored llama.cpp 3.43×. The two 27B speed comparisons favored
  FORTHBrain." **Disposition:** `accepted-corrected-in-012b` (chart/caption) +
  `rejected-failed-attack` preserved (§4 item 2).
- **R16 — Programmable page unbounded assurances.** KIND finding · UNSUPPORTED CLAIM if
  "never silently corrupt cached state" / "chat-resume safely" is read as covering
  arbitrary code. Real invalidation exists for **tracked** changes; not a general proof
  about user words. **Disposition:** `accepted-corrected-in-012b`. 012B: "Tracked binding
  and policy changes invalidate incompatible state. Rebuild after changing hidden state
  behind the same execution token. `/forth` evaluates trusted code in the loaded
  process."
- **R17 — Demo B typeset-excerpt scope.** KIND finding · VALID LIMITATION. One exact-prefix
  SmolLM2 KV reuse case (46 prompt tokens, 0 reused, 141.0 ms; 65 = 48+17, 52.8 ms,
  `replayed: false`, context 70/512), includes an ellipsis. Does not test hybrid recurrent
  reuse, every request field, or comparative speed. **Disposition:**
  `accepted-corrected-in-012b`. 012B caption: "Typeset excerpt: one exact-prefix SmolLM2
  KV reuse case; selected unsupported features return HTTP 400."
- **R18 — Demo C wording scope.** KIND finding · VALID LIMITATION. Keep the neutral row
  and "Scientific Honesty Bound" in any crop. Replace "unconditional" with: "Both displayed
  prompts shifted the positive-minus-negative margin in the same direction under each
  dose. Observation and reset/re-evaluation restored identical review logits. This does
  not isolate sentiment or train weights." The 148,172/149,901 differences are **bytes**
  (logit buffer), not scores/tokens/utility; 49,152 counts logits. The transcript prints
  "The sentiment is negative." twice. Typeset format is not evidence of fabricated output.
  **Disposition:** `accepted-corrected-in-012b` (site, docs/demonstrations.md,
  docs/programmable-neural-computation.md, docs/faq.md, README, docs/research-index.md).
- **R19 — Architecture page and diagram scope.** KIND finding · MISLEADING PRESENTATION.
  "pure Forth without any compiled `.dylib`" is misleading if it includes the runtime and
  OS (the diagram itself specifies Gforth, libcc, POSIX, scalar libm, 16 optional
  libraries). "IMPLEMENTED (v0.1.0-alpha.1 PROPOSED)" lags the public tag. `qwen35` is the
  shared architecture package for 0.8B and 27B (explain, don't imply an error).
  **Disposition:** `accepted-corrected-in-012b`, using the owner terminology directive:
  **"Portable Forth"** (no FORTHBrain kernel-library build required; runtime wrappers may
  compile) and **"Native Acceleration"** (16 optional libraries assembled/linked with
  system clang) replace "no .dylib"/"16 .dylib" labels; keep the tagline; label the
  version consistently; preserve the dashed research boundary and the Qwen4-reviewer vs
  supported-model distinction.
- **R20 — AI development page inventory and cost framing.** KIND finding · MISLEADING
  PRESENTATION risk ("full" vs "Documented AI Model Contributors"); "AI review alone never
  establishes correctness" is exactly right. **Disposition:**
  `accepted-corrected-in-012b`. 012B: owner-directed framing; documented contributors by
  assignment and evidence type; "Through Dec 14: $305.99 reported partial metered charges
  plus $67.40 domain. Total cost unknown." → updated by R72 to $307.04/$374.44 after the
  011E DeepSeek row is added; label 375/375 as a mixed regression suite; identify external
  replication separately.
- **R21 — History page claims.** KIND finding · UNSUPPORTED CLAIM + OPEN QUESTION.
  "saturating M3 Max DRAM bandwidth (~128 GB/s)" lacks a comparable sustained ceiling in
  the reviewed evidence → "Project reports ~128 GB/s on this workload; publish the byte
  convention and measured ceiling." "complete chronological commit topology" is an open
  question against an unavailable original. Define "31 wins, 10 ties, 2 losses across 43
  shared comparisons" (not 43 model races); label "48/48" as **six blocks × eight inputs**
  with the separate position-zero model check. Keep published negative results.
  **Disposition:** `accepted-corrected-in-012b` + `open-question` (topology equivalence).
- **R22 — FAQ platform/RAM framing.** KIND finding · FAILED ATTACK + VALID LIMITATION.
  The narrow "No runtime or build dependency on llama.cpp/GGML exists" for the engine
  survives (§4 item 3). "ordinary computers" and a ~200 MiB figure do not establish a
  platform matrix. **Disposition:** `accepted-corrected-in-012b`: "Forth implements
  inference and generates ARM64 assembly. Gforth, OS interfaces, system math and build
  tools remain dependencies. Only Apple Silicon macOS validated; ~200 MiB refers to
  SmolLM2. Metal was not benchmarked."

### Benchmark audit section

- **R23 — Model identity and provenance.** KIND verification · FAILED ATTACK
  (different model files / invented revision) **refuted**: both probes point to Unsloth
  `Qwen3.8-27B-UD-Q8_K_XL.gguf`, rev `4af51b3542f775b0a8e4b310bfb3f17e01c306c9`,
  31,457,991,680 bytes, SHA-256 `af36ecb6…90377`; published HF LFS metadata agrees;
  `qwen35` file type 15 is an architecture identifier, **not uniform Q8_K** (Q8_0
  embeddings/FFN, BF16 attention projections, untied 5120×248320 output = 2,542,796,800 B,
  F32 tensors; 48 DeltaNet + 16 full-attention text blocks; NextN/MTP and vision excluded).
  The report's M2 hash `e285832d…` maps via the 011C export mapping to public
  `d672aeeea754f1a41dd4153b630cdc9324ca1576` (parent of benchmark commit `0b3fbd4…`).
  **Limitation:** no independent weight download or per-process rehash; neither pin proves
  the binary actually loaded. Template SHA-256
  `12827f24b742ea4e80cdc12dbcf9622227056b9f797252a3149263d4f9aaadce`; `add_bos_token=false`.
- **R24 — Reproduction stops short of a binary manifest.** KIND finding · VALID LIMITATION.
  `gforth-fast` 1.0.2 + `bench/build-engine.sh` + `clang` steps are documented, but the
  **exact custom-C probe compile/link command is not recovered** (an inference is recorded
  in `method.md`); 011A gives library hash **prefixes** (older full hashes for libggml-cpu
  `7a2ea1e1…` and libllama `f6866eb6…` are corroboration, not execution attestations);
  `OPENBLAS_NUM_THREADS=1` is not evidence BLAS executes or a global thread cap.
  **Disposition:** `accepted-confirmed-limitation`; research backlog RB-4 (clean build
  manifest, CMake cache, checksums, loaded-library paths).
- **R25 — Token-path equivalence and output audit.** KIND verification · FAILED ATTACK
  (skipped prompts / hidden cache hit / free eighth step) **refuted**: Forth cells and C
  arrays agree in order 55/55 W3, 185/185 CARD; first ID 248045, suffix
  `248045,74455,198,248068,271,248069,271`; no added BOS, no runtime templating, no C
  padding; every timed row `gen=8 fwd_calls=7`; W3 IDs
  `9,256,2972,10327,7428,770,20675,92217`, CARD `15771,49942,13,561,6331,369,8751,694`;
  no end-of-generation stop. **Limitations:** matching logic stores distinct strings and
  flags, not a hard failure gate; **16 distinct prompt-position choices**, not 1,024
  independent confirmations; warmup outputs suppressed; 4,096 is capacity (final committed
  lengths 62 and 192); the eighth choice is never fed back; neither these fragments nor
  the SmolLM2 study is a quality test of the 27B task.
- **R26 — API overhead boundary.** KIND finding · VALID LIMITATION. C times batch init,
  allocation, filling, decode, free per call; Forth reuses resident buffers; conversely
  `llama_get_logits_ith` synchronizes after the C forward clock inside sampling. At the
  winning decode counts the C median for **all eight** selections incl. retrieval is
  2.115/2.117 ms (W3/CARD) vs Forth 7.147/7.169 ms; no evidence of a large deferred CPU
  bill. **Disposition:** `accepted-confirmed-limitation`. 012B: call these **warm API /
  internal timings**, not isolated kernel times or customer response times.
- **R27 — Row reconciliation and repeat structure.** KIND verification. **128/128**
  distinct timed `BENCH` rows match the JSON field by field (stage supplied from process
  grouping); **48 screen rows** (3 configs × 4 counts × 2 prompts × 2 reps) + **80
  confirmation rows** ((2F + 3L0 + 3L1) × 2 prompts × 5); 64 timed rows per prompt; 40
  expected unprinted warmups; `rep=0` is timed; **five repeats only at the 16 selected
  cells**, not at every count. Rate = numerator × 10⁶ / median µs; numerators: prompt
  length (prefill), **7** (`decode_fwd_us`, committed `decode_us`), 8 only for generation
  rate; CV% = 100 × population SD / mean **of durations**. **Disposition:**
  `recorded-verification`; 012B recalculates independently from the archived raw rows into
  `benchmark-recalculation.json`.
- **R28 — Thread cherry-pick attack refuted; supported headlines preserved.** KIND
  verification · FAILED ATTACK **refuted**. Best-per-engine ratios (F/L1): prefill
  **1.8881/1.6621** (12 vs 16 threads) = **+88.81%/+66.21%**; decode **1.4792/1.4651**
  (10 vs 12) = **+47.92%/+46.51%**. Matched 10: 2.3697/2.1240 and 1.6149/1.5995; matched
  12: 2.1718/1.8804 and 1.4679/1.4506. W3 matched-10 prefill from raw times is +136.97%
  (displayed +136.9%; no material consequence). Pooling all confirmed counts and both L
  modes: fastest L duration / slowest F still **1.721/1.571** prefill and **1.408/1.392**
  decode; including screens, worst CARD prefill 1.145×, decode 1.262× — groups remain
  separated. With sampling: 1.4743/1.4603. **Single-config totals** (one fixed count per
  engine minimizing median total): F12 vs L1×16 = **4.436645 vs 8.051439 s** (1.815×;
  **44.9% less**) and **11.369451 vs 18.899655 s** (1.662×; **39.8% less**); vs fastest
  L0 totals 9.222197/24.295973 s = 2.079×/2.137×. **Limitations:** descriptive extrema,
  not future bounds; warm internal timings; not client latency or sustained generation.
  **Disposition:** `rejected-failed-attack` + `recorded-verification`. 012B retains
  ~66–89% prefill and ~47–48% committed-forward decode headlines and **adds** the
  single-config totals labeled warm internal timings.
- **R29 — Optimum stability and dispersion.** KIND finding · VALID LIMITATION. L0×16 CARD
  forward time spans 2,833,742–4,263,083 µs (CV 14.63%); L1×16 W3 2,815,551–3,220,000 µs
  (5.21%); the condensed table leaves 16-thread decode blank; F10 CARD's five ordered
  decode observations 1837.518, 1832.852, 1747.521, 1745.854, 1748.053 ms; using 7/mean
  instead of median puts F12 ahead of F10 on both prompts (4.026 vs 4.009; 3.979 vs
  3.927). Selection and repeats share the same prompts; five repetitions share one process
  per cell; no out-of-sample tuning or cross-machine/day uncertainty. **Disposition:**
  `accepted-corrected-in-012b` (show spread/warmup; fill or qualify the condensed table) +
  `accepted-confirmed-limitation`.
- **R30 — RSS observational unit (R01 detail).** KIND evidence · MISLEADING PRESENTATION —
  correct byte arithmetic, wrong observational unit. `use_extra_bufts` is **not** an mmap
  on/off switch (extra buffers default on; AUTO loading begins mmap-enabled with
  fallback); Forth maps read-only; `/usr/bin/time -l` maximum resident set size agrees
  with the process headers; the separate "peak memory footprint" values (F10 238,016,520 /
  L0 866,949,944 / L1 25,503,391,752 B) are **not RSS** and cannot be silently
  substituted. Raw-byte reductions: 1−F/L1 = **47.1633%** (24.74545 GiB); 1−F/L0 =
  **6.2049%** (1.83392 GiB; 1.84/6.22% from rounded labels vs 1.83/6.20% direct);
  (L1−L0)/(L1−F10) = **92.5888%** of the absolute gap vanishes with the comparator change;
  L1−L0 = 22.91153 GiB. Stage 1 peaks (L1 50.8384, L0 29.5558, F10 27.7222 GiB) corroborate
  direction and variability. One high-water mark per process; no median of memory samples;
  no isolated ten-thread L value; no inference-only or minimum-RAM measurement.
- **R31 — What buying extra memory achieves.** KIND evidence. At 10 threads L1 improves
  prefill **19.96/28.55%** vs L0 and forward decode only **0.034/0.018%**; at best counts
  **22.01/27.68%** prefill and **0.137/0.100%** decode; F beats best L0 by **2.304/2.122×**
  prefill and **1.481/1.467×** decode. L1 is defensible as the speed comparator; **L0 is
  the strongest existing memory counterexample**, particularly for decode-heavy use. Stage
  2 `total_load_us` 1.130036 vs 9.683709 s (extra 8.553673 s); L1×16 saves 1.170758/
  5.396318 s per median total; holding rates fixed, amortization after ceil(7.31)=**8 W3**
  or ceil(1.59)=**2 CARD** requests (arithmetic, not observed break-even). F `open_us`
  0.149034/0.159026 s measures `fb-open`, not a fully faulted-in load.
- **R32 — Host-state confound.** KIND finding · OPEN QUESTION (+ FAILED ATTACK component).
  Runner order: F screen → F confirmation → L0 screen → L0 confirmation → L1 screen → L1
  confirmation, ascending counts, W3 before CARD; order remains confounded with engine.
  Page faults: first F8 screen 194,061; next F10 36; confirmation F10/F12 20/36, L0 16,
  L1 136,324 (include setup/warmups; cannot be charged to timed steps). Window 23:44:08–
  00:30:05 UTC Dec 13–14: load averages 1.95/2.07/2.28 → 18.97/15.39/13.63; free-memory
  indicator 96→87%; compressor pages 118,737→841,396 (~1.81→12.84 GiB); swap used static
  26.38M; swapouts 1688→1688; swapins 160→184; another resident Qwen4 service accumulated
  only 4.13 s CPU time. F16 screen W3 falls to 13.82/3.497 vs F12 21.28/4.025. Blaming
  E-cores or the competing service is **unsupported without placement evidence**.
  **Disposition:** `open-question` (RB-5: balanced blocks, continuous telemetry) +
  `rejected-failed-attack` preserved (§4 item 19).
- **R33 — Worker-lifetime asymmetry.** KIND finding · VALID LIMITATION. FORTHBrain uses
  main + T−1 persistent pthreads; the custom C driver sets equal batch/decode counts but
  does **not attach a pool**; upstream's own benchmark creates and attaches one before
  warmup; null defaults lead to a disposable GGML pool per graph, not per layer; OpenMP may
  reuse physical workers. Source establishes a difference, not its elapsed cost or actual
  core use. **Disposition:** `accepted-confirmed-limitation` + RB-6 (A/B attached vs
  disposable pools).
- **R34 — BF16/BLAS counterfactual unmeasured.** KIND finding · OPEN QUESTION. Precision
  mode leaves F32 activations intact for BF16 weights; portable reference profile rounds
  separately; native BF16 GEMV widens to binary64 FMA then narrows to F32; R002 changes
  bounded batched BF16/F16 GEMM, not single-token GEMV; Q8_0 uses quantized activations,
  SDOT, scaled FP32 accumulation. Generic GGML CPU traits specify BF16×BF16 with
  activation conversion and Q8_0×Q8_0; `ggml_vec_dot_bf16` has no explicit ARM NEON path
  (fallback: expanded pairs, double sum); no corresponding ARM BF16 case in the optional
  llamafile or tiled switches, unlike Q8 repacking. Project estimate **~4.89 GB BF16 work
  per step**. Apple BLAS defaults on at the pin; `min_batch = 32` can admit prompt widths
  (not singleton decode); actual dispatch/eligibility/conversion overhead/arithmetic/thread
  use must be measured. **Disposition:** `open-question` (RB-3/RB-7) +
  `accepted-confirmed-limitation` (disclose on benchmark surfaces). Retaining more
  activation bits does not demonstrate a lower-precision shortcut.
- **R35 — "BLAS on would reverse decode".** KIND verification · FAILED ATTACK
  **unsupported on this evidence** (§4 item 7). BLAS-off is a legitimate native GGML
  comparison, not Apple's default CPU stack.
- **R36 — Quality/logits equivalence boundary.** KIND finding · UNSUPPORTED CLAIM.
  Identical quality or logits is **not** established: F32 KV and equal IDs do not equalize
  rounding, reductions, or recurrence. 009I.6.R's 14/14 complete-logit and timed
  final-row checks compare with **the Forth incumbent**; R001.R's 48/48 are isolated block
  cases; fresh full 64-layer hidden/logit equality is token 760, position zero, portable
  reference profile. Earlier 009I.2B.3 retained 2,190 relative-limit failures (including
  near-zero sensitivity); 009I.2B.4 had 13/13 ordered top-five matches yet greeting max
  logit errors 0.16389–0.44062 and total variation 0.00000063–0.002760. Neither measures
  quality loss in 011A. The release itself acknowledges unresolved arbitrary multi-token
  parity. **Disposition:** `accepted-corrected-in-012b` ("same tested greedy tokens",
  never "same logits/quality") + `accepted-confirmed-limitation`.
- **R37 — Historical numerator dispute and reversals.** KIND finding · VERIFIED DEFECT
  (historical reporting, not a new denominator error). The older **8/1.872426 = 4.27** vs
  **7/1.872426 = 3.74** disagreement is a 14.29% numerator increase for the same wall
  duration; neither is the new forward-only result (corrected by
  `benchmark-convention-errata.md`). 009I.6.R W3 ten-worker numbers: default F
  13.90–13.99 prefill / 3.72–3.74 sampling-inclusive committed decode; optimized
  18.16–18.85 / 4.05–4.10; L1 8.21 / 2.49 forward. 009I.5C.R: separate 22-token 0.8B
  internal gain fell **1.471×→1.036×** on cleaner conditions; original raw timing logs
  lost; 221 vs 185 card tokens are not matched. **Disposition:**
  `accepted-already-corrected`; preserved as concrete reasons to repeat the work, not
  grounds to subtract a guessed penalty from 011A.
- **R38 — 009I.4A vs 4D structure (R04 detail).** KIND evidence. 4A: sequential F vs
  batched L, 0.8B W3 **111.4 vs ~627** (~5.63× for L), decode 71.2 vs 85.5; L's 8-thread
  rows give 55e6/median(87475,87886) = 627.2774; the ~734 figure belongs to **ten**
  threads; even 27B W3 then lost 3.94 vs 8.05 before F batching. 4D: F B8 at eight workers
  301,337/300,574 µs (median 300,955.5) vs L1 median 87,742 µs → **182.75 vs 626.84,
  3.430× for L** with matching eight IDs; B16 184.33 still loses; sequential L 132.39
  loses to batched F. The 4D file contains F samples and an L summary; the L comparisons
  need not be independent runs.
- **R39 — Stale CARD pair.** KIND finding · UNSUPPORTED CLAIM. 011A's "authoritative"
  **155.3 vs 45.3** prefill and F decode 68.5 passed 011C's cross-page check, but
  009I.6.R's optimized 0.8B `card_184` actually used **185** tokens, 16 choices, five
  repeats, **275.89/80.39**; both L invocations were **27B**. 011D challenged the
  attribution; 011E retracted it. The unfavorable direction survives in **another
  experiment**, not a recovered CARD pair. A stale 011A summary still circulates. No
  current 011A-style small-model comparison or crossover size is established.
  **Disposition:** `accepted-corrected-in-012b` (ensure active surfaces don't repeat the
  pair; link the 011E erratum; flag the stale summary additively).
- **R40 — Counterbenchmark thresholds and protocol.** KIND finding · OPEN QUESTION
  (proposed experiment; no results claimed). To tie with F held fixed, L1 must remove
  **47.0%/39.8%** from prefill times 5.081899/15.974274 s or **32.4%/31.7%** from
  seven-forward times 2.560315/2.561055 s: **118.5/116.1 ms per decode call** — demanding
  break-even thresholds, not estimated gains. Protocol: reproduce pins/IDs/F32 KV/flash
  off/equal thread budgets, one fresh process per engine×mode×count×prompt, randomized
  balanced blocks, defined pressure recovery, matched page conditions, continuous thermal/
  clock/power/affinity/P-E/faults/compression/service telemetry, archived build commands
  and CMake cache, cold-open/staging/warm-steady/reset/synchronized-logits/sampling/TTFT/
  whole-request separation, mapped/private memory by phase; then BLAS on/off × repack
  on/off, microbatch sweeps, vectorized BF16×BF16 kernel vs reference-rounding arm;
  **fidelity before ranking** (frozen tolerances, teacher-forced identical tokens, all
  248,320 logits, top-k, TV/KL, perplexity; natural inputs around 8/32 boundaries, 512,
  2K, near-4K, 128–512 generated steps; intervention runs separate). A tuned,
  quality-qualified reversal defeats broader deployment inferences without rewriting the
  archived observation. **Disposition:** `open-question` → research backlog RB-3, informs
  012C.

### Forth/engineering section

- **R41 — Wrapper accusation refuted.** KIND verification · FAILED ATTACK **refuted**
  (§4 item 8). Forth parses GGUF metadata/tensor bounds, performs ranked BPE merges, runs
  the SmolLM2 stack, dispatches Qwen layers, implements nested DeltaNet state arithmetic;
  `tb-proj-q4_0` traces through projection → portable binding → row loop →
  `dup $0f and 8 -  yb 2 + i + s8@  *` (actual signed nibble-by-byte multiplication);
  native selection reaches a C ABI declaration for a Forth emitter's explicit `sdot`
  assembly. Census of 100 production `.fs` files: `src/arm64` = 18 emitter/generator + 14
  binding files (44 direct `c-function`, 58 direct `\c` lines); no standalone C/C++ there;
  the server **does** embed real SIGTERM C with fallback. Excludes runtime/tests/
  experiments/benchmarks/dynamic strings; says nothing about cycles.
- **R42 — Speed attribution and the expf correction.** KIND finding · VALID LIMITATION +
  VERIFIED DEFECT (label). Authors design ARM64 register schedules and generate assembly
  ahead of time; clang assembles and links — neither automatic vectorization of ordinary
  Forth nor a C numerical implementation disguised by a binding. The emitted SiLU and
  sigmoid widen, call **`bl _exp`**, and narrow (as does SSM math): this contradicts
  README's `expf`, not its scalar qualification. **Disposition:**
  `accepted-corrected-in-012b` (README.md:95, docs/benchmarks.md:16,
  docs/research-index.md:43, site/benchmarks.html:52 → "scalar binary64 system `exp` per
  element").
- **R43 — Policy dispatch and operation shares.** KIND evidence. Engine starts auto
  policy, one worker; `FORTHBRAIN_PORTABLE_CORE=1` precedes `FORTHBRAIN_CONFIG`; auto tries
  native bindings/package then portable; explicit native fails if unavailable; `exec=0`
  identifies policy, not the resolved implementation; stock native still binds Forth
  normalization, SiLU, sigmoid, add; `/strict`, `/gemm r002`, `/elem native` select
  different changes; `/portable`/`/native` clear overrides; server backend policy is
  separate. Historical 009I.6 incumbent (real 0.8B, 184-token, 8 workers, B8): **42.57%**
  native FP16+Q8 GEMM, **33.04%** portable elementwise/norm, **6.60%** portable split/L2/
  copies; with R002+native elements `(q8_gemm_us+f16_gemm_us)/total_us` =
  **54.66/54.61/54.53%** in three profiles (operation timings incl. dispatch, not 27B
  instruction shares).
- **R44 — Portable-can-infer.** KIND verification · FAILED ATTACK **refuted** (§4 item 9)
  + limitation preserved. 009A.1 reports all 30 SmolLM2 layers without project native
  libraries, `max_abs_error = 0.0` vs its Python oracle (IDs `260 3575`); 011A isolation
  covers CLI, server, SSE, explicit-native failure. The scalar backend is useful for
  teaching/debugging/reference/small-model work; it is **not** competitive at 27B or
  validated outside the documented Gforth/macOS environment; Gforth libcc, mmap, POSIX
  threads, sockets and possible cold compilation remain. A clean second OS/ISA run with
  loaded symbols, resolved words, emitted hashes and a common full-logit oracle would
  improve portability evidence (RB-8).
- **R45 — "Just a prompt shell" refuted.** KIND verification · FAILED ATTACK **refuted**
  (§4 item 10). `forthbrain.fs` exposes preflight/open/load/close, tokenizer, sampling,
  streaming, continuation, context, reset/rebuild and chat metadata without either UI;
  `/forth` evaluates in the loaded dictionary; `chat-resume` clears stacks and returns;
  `with-matvec` saves/restores an XT even on throw; `sampler-use` replaces selection; a
  token hook can stop generation.
- **R46 — Intervention-capability facts.** KIND evidence. `src/qwen35-block.fs:902–904`
  receives the SwiGLU buffer **after nonlinearity and before down-projection**; the FFN
  test multiplies FP32 by 1.5, checks a difference, restores the no-op; a convolution
  intervention before DeltaNet changed output and recurrent state
  (max diff **0.119210213422775**), byte-equal after reset/rerun; the SmolLM2 end-to-end
  probe wraps block and SiLU operations, edits before quantization/down-projection,
  captures the post-edit vector, supports **up to eight simultaneous ADD/MUL/SET
  specifications** over all/exact/subsequent positions, and invalidates KV when edited.
- **R47 — Dynamic does not mean unconstrained.** KIND finding · VALID LIMITATION.
  Supported backend changes reject busy generation; Qwen tracks hook identities and falls
  back to sequential prefill for nondefault attention-gate/FFN/convolution/layer hooks;
  prefix reuse checks compatible state, token history, hook and logits (can reset and
  replay); mutable values behind an unchanged XT cannot be inferred from identity;
  architecture changes require restart. **Never assign 011A's B8 speed to an
  intervention-enabled path without timing it.** **Disposition:**
  `accepted-confirmed-limitation` (already disclosed; ensure no surface overstates).
- **R48 — General neural computing / learning through use.** KIND finding · UNSUPPORTED
  CLAIM for today. Weights are mapped `PROT_READ MAP_PRIVATE`; KV/recurrent state retain
  context; autotune profiles serialize identities/kernels/workers/spin/timings; none is a
  learned parameter update. What would defeat "an unusual inference engine": a researcher
  defining a genuinely new conditional intervention live, tracing fallback, rebuilding and
  restoring fixed-input logits, then running a non-language neural workload through the
  same contracts. What would establish learning: update rule, persisted artifact, restart
  on fresh context and unchanged base hash, beat no-update/sham controls on held-out data,
  remove artifact and recover baseline. The roadmap itself calls these exploratory.
  **Disposition:** `accepted-confirmed-limitation` (no surface may imply current
  learning).
- **R49 — Server-guard static proof (R02 detail).** KIND evidence · VERIFIED DEFECT.
  Full trace: guard `api-chat-guarded ( fd root -- )` → locals consume inputs →
  `S fd root xt` → on normal completion `catch` leaves `S 0`; on `throw` it restores
  depth: `S x₁ x₂ n`, assignment consumes `n` only → **net +2 data cells**, not a retained
  JSON tree, floating-stack imbalance, or per-rethrow leak. CLI helper consumes the code
  but not three slots; the outer CLI handler correctly discards two; the lifecycle
  fixture's `catch-code` declares one output, returns three restored slots on failed
  `fb-load`. Use the engine's failure-only cleanup pattern; test handler, fixture, and
  next successful operation. **Disposition:** `accepted-deferred-to-012c` (RH-1).
- **R50 — Partial-initialization lifecycle (R07 detail).** KIND evidence · VERIFIED
  DEFECT. `brain-open` sets `brain-is-open`; `PROGRESS-LOAD 1 4 progress` precedes the
  architecture catch and `1 fb-ready !`; a callback throwing only there leaves `fb-loaded?`
  false and `brain-open?` true; `fb-close` exits on false readiness; a new open meets "a
  Brain is already open (close first)". Resource ownership should follow acquisition, not
  readiness. **Disposition:** `accepted-deferred-to-012c` (RH-2).
- **R51 — Conditional allocation recovery and prompt-buffer ownership.** KIND finding ·
  VERIFIED DEFECT. `sampler-ensure-cap` (`src/sampler.fs:98–116`) publishes capacity
  (`dup samp-cap !`) **before** three `allocate throw` calls; a partial failure can leave
  the next same-size consumer (`sampler.fs:224–251`) trusting incomplete storage; decode
  cleanup invalidates neural state and clears busy but does not reset sampler capacity;
  teardown does free it. Second boundary: caller-owned prompt allocation
  (`src/chat-session.fs:638–647`) precedes ID allocation outside the tokenization catch
  (`tools/server/api.fs:1716–1731`); failure of the latter bypasses `pbuf` cleanup; the
  outer guard restores sampling and the next caller frees the JSON tree — neither owns
  `pbuf`. Publish capacity last, free partial storage, guard the entire request lifetime,
  test failed acquisition followed by retry. No incidence or byte-loss rate measured.
  **Disposition:** `accepted-deferred-to-012c` (RH-3).
- **R52 — Inconsistent interfaces (seed/stop/model-ID).** KIND finding · VERIFIED DEFECT.
  JSON negative-integer conversion preserves sign; the seed path uses the low cell, not a
  `−1` exception; its wrapper resets the generator even if greedy never draws; a reuse
  test checks greedy output, not generator isolation; shipped temperature starts at 0.8.
  Startup stop handling (`api.fs:1029–1038`) silently ignores a **65-byte** value while
  JSON validation (`api.fs:794–805`) reports the 1–64-byte rule. Requests compare model
  IDs strictly against the canonicalized default. Document `/v1/models` as authoritative,
  share validation rules, test boundary values. **Disposition:**
  `accepted-deferred-to-012c` (RH-4: server-side) + `accepted-corrected-in-012b` for the
  guide's default-model-ID wording (see R53).
- **R53 — SillyTavern guide default-model-ID wording.** KIND finding · VERIFIED DEFECT
  (docs). The guide says the default model matches `--model`, but
  `api.fs:160–177` canonicalizes `qwen35-27b` → `qwen38-27b` and requests compare strictly,
  so repeating the legacy spelling in a request yields `model_not_found`.
  **Disposition:** `accepted-corrected-in-012b` (docs/sillytavern.md: point at
  `/v1/models` as authoritative; document both accepted CLI spellings and the canonical
  request ID).
- **R54 — Maintainability and stop-rescan cost.** KIND finding · VALID LIMITATION (+
  FAILED ATTACK component). One large request word (`api.fs:1544–1788`) mixes parsing,
  allocation, sampling, generation, transport, manual cleanup. Buffered output with a
  nonmatching stop submits prefixes of lengths 1…N for N ASCII bytes (matching starts at
  the flush cursor `api.fs:464–475`; scanning precedes streaming advancement
  `api.fs:542–570`): **N(N+1)/2 bytes of search ranges**, not a measured time; no stops
  exits early. Maintain a separate match cursor with maximum-stop-length minus one
  overlap. FAILED ATTACK component: the `fabs < 1e300` predicate is not exact binary64
  finiteness but **rejects no finite F32 logit**; softmax subtracts the maximum; none of
  these invalidates the numerical benchmark (§4 item 17). **Disposition:**
  `accepted-deferred-to-012c` (RH-6, algorithmic cost only, unmeasured impact).

### Science section

- **R55 — Three-hypothesis separation.** KIND finding. (1) Does changing a coordinate
  **cause a score change** with input fixed? **FAILED ATTACK** on the first hypothesis as
  mere correlation is refuted — identity, reversal, dose response, direct buffer edit are
  real causal checks. (2) Does it **selectively change sentiment**? (3) Does the
  coordinate **normally mediate** sentiment judgments? Both are **UNSUPPORTED CLAIM** on
  present data. The release explicitly declines the dedicated-neuron interpretation.
  **Disposition:** `rejected-failed-attack` (first) + `accepted-confirmed-limitation`
  (second/third).
- **R56 — Offset-comparator evidence and sign convention (R09 detail).** KIND evidence.
  +2.5653: mean ΔM **−0.626304** [−0.668589, −0.587751], 32/32 down, conditional-positive
  change −11.965 pp, c = −0.63003, agreement **32/32**, MAE 0.07865 logits. −2.5653:
  **+0.586327** [+0.525256, +0.642186], 32/32 up, +11.886 pp, c = +0.58932, **31/32**,
  MAE 0.08164. Sole mismatch: opposite-dose ID 93 (predicted +0.00331, observed
  −0.09551). Primary shift ranges −0.891 to −0.434 → **not literally constant**; eight
  family means −0.72547 to −0.56184; identity dose changes the metric by zero. The
  opposite arm's `directional_consistency: 0.0` compares against the **primary** sign, not
  its own hypothesized direction. Primary shifts " positive" by −0.170 and " negative" by
  +0.456; ΔP(valid) +0.00896 measures only their summed mass. "63/64" = two edits of the
  same 32 cases. **Disposition:** `recorded-verification`; drives N01 (sign convention).
- **R57 — Top-vocabulary, accuracy, neutral controls (R09 detail).** KIND evidence. The
  higher-scoring label was also the top vocabulary token on all 32 reviews in baseline,
  primary, and opposite. Only 4/32 top-id choices change under the primary edit (IDs 65,
  73, 77, 94: three right→wrong, one wrong→right); 2/32 under the opposite (86, 87, two
  versions of one negative clinic review, both right→wrong). Top-1 correct **28→26/32** in
  either direction — descriptive only; a successful direction test can coexist with lower
  accuracy. Neutral controls: six factual texts × two orders still asked to classify
  sentiment and completed with "The sentiment is"; **no neutral choice exists**; mean
  shifts −0.626587/+0.630062; the offset matches **12/12 each way**. This is a content
  control, not a task control, and similar means are not a formal equivalence test.
- **R58 — Dose-response defense.** KIND evidence. Development final-position multiplication
  by 0, 0.5, 1, 2, 3 moves the mean margin by −0.282, −0.148, 0, +0.275, +0.505
  (monotone); final-only ADD also works (−0.453/+0.429 vs all-position −0.630/+0.589). A
  meaningful feature forcibly driven irrespective of content might also look like a bias;
  a near-constant decision proxy does not show the feature lacks information.
- **R59 — Small effective sample.** KIND finding · VALID LIMITATION. Discovery 10
  families/40 prompts, development 6/24, held-out 8/32; held-out = **16 distinct reviews**,
  eight topic clusters, three recurring instruction patterns, shared prefix, wording
  overlap with discovery; order-specific baseline accuracy 15/16 vs 13/16. Eight
  convenience families, not 10,000 bootstrap draws, constrain inference. The discarded
  generosity framing: "92%–97% Option A" was not a frequency (four conditional
  probabilities span 88.80–92.64%); the hoarding case moves P(generous | two labels) from
  92.00% to 34.33% on reversal; a promised Yes/No diagnostic is absent from the eight
  cases. Rejecting that framing is defensible; diagnosing general incapacity from it is
  not. **Disposition:** `accepted-confirmed-limitation` + RB-2/RB-9 (larger
  independently-authored corpus, prospective registration).
- **R60 — Asymmetric selection menu.** KIND finding · VALID LIMITATION. 46,080
  final-position sites scored by minimum absolute order-specific standardized difference ×
  absolute correlation with the same margin × family consistency, with sign/SD filters;
  e75 was discovery rank 3 (r = −0.8952, SD 0.8551). Of 138 nonbaseline development rows,
  90 candidate / 48 control; ALL add arms reserved on dev for the three highest discovery
  ranks; 62 candidate rows passed identity/valid-mass/sign filters; sorting by absolute
  single-arm mean and deduplicating sites yields e75, e524, e801 — not the "largest
  bidirectional swing" implied by an older comment. The win is for an intervention chosen
  from an **asymmetric menu**, not a fair ranking of all units under one operation.
  **Disposition:** `accepted-confirmed-limitation` + wording action N02.
- **R61 — Controls answer a narrower question.** KIND evidence · VALID LIMITATION.
  Twelve seeded sites match layer mix (seven at block 22), exclude the top 100, require
  SD ≥ 0.05; controls use the primary ADD ALL operator at their own signed 3 SDs —
  absolute doses **0.1509–1.8375**, all below 2.5653; they do not match the runners'
  MUL 3 EXACT or undergo comparable winner selection. SD matching is legitimate; equal
  absolute drive, outgoing weight norms, and dose-response are different controls. Mean
  across controls of |mean_prompt ΔM| = **0.015405**, max **0.042104** → primary is
  **40.66× mean, 14.88× max**; reversing aggregation to mean_prompt |ΔM| gives controls
  **0.044098**, max **0.063237** → **14.20× and 9.90×**. The former measures consistent
  directional bias (opposing shifts cancel); the latter asks typical disturbance. The
  effect remains large either way.
- **R62 — Wrong gate and wrong identities (historical).** KIND finding · VERIFIED
  DEFECT. The protocol says "Written prior to candidate discovery and held-out
  evaluation"; it and the results appear in **one public commit** (`a9497e8…`) — that
  neither proves prospective sealing nor proves leakage. The old code did not apply the
  specified Holm adjustment. Original report assigned effects to e696/e662 ADD ALL; actual
  `dev_top2/3` were e524/e801 MUL 3 EXACT (−0.309205, 31/32 down; −0.082157, 30/32);
  replaying the named edits yields +0.052466 (opposite sign) and −0.005154 (near zero);
  the third actual winner falls below the original 0.15 magnitude bar. The primary e75
  result is distinct. **Disposition:** `accepted-already-corrected` (008B erratum).
- **R63 — Multiplicity nulls and sign-flip limits.** KIND finding · VALID LIMITATION +
  OPEN QUESTION. Averaging four paired deltas per family and enumerating 2⁸ sign
  assignments: against zero, each actual winner yields 2/256 = **0.0078125**, Holm across
  three = **0.0234375** each; vs maximum control, e801 rises to **0.140625**, others
  remain 0.0234375. Empirical site rank against 12 controls cannot beat 1/13 =
  **0.076923** unadjusted / **0.230769** adjusted; a hypothetical 12-test first Holm step
  cannot beat **0.09375** with eight families; nine additional held-out tests were not
  performed. These are **different nulls**, not interchangeable rescue attempts.
  Mechanical multiplication of held-out p-values by 46,080 would also be wrong if
  discovery/development were genuinely separate. Exact sign-flip inference requires
  invariance under independent family sign reversals — not established by this convenience
  sample. Alternative analyses were not jointly corrected. **Disposition:**
  `accepted-confirmed-limitation` + RB-9 (prospective preregistration).
- **R64 — Repair chain 008B–008E.** KIND verification · already corrected. 008B withdrew
  the five-criterion claim; 008C found the runner could still emit it; 008D fixed reporting
  and two-sided df=7 Holm t sensitivities (5.42466×10⁻⁸, 7.58493×10⁻⁷, 5.77629×10⁻⁵;
  decisions unchanged; missing criterion recorded `not_evaluated`); the current caller
  passes `multiplicity_result=None` and the gate withholds confirmation
  (`unverified_pending_prospective_multiplicity_correction`); 008E verified a 14-case
  reporting truth table, not a new cohort. Old machine-readable success flags remain
  historically accessible under an explicit additive errata policy.
  **Disposition:** `accepted-already-corrected`.
- **R65 — Reproducibility boundary.** KIND finding · VALID LIMITATION. The original
  archive stores a shape and SHA-256 for the 40×30×1536 tensor, top 24 rows, development
  summaries, and aggregate held-out results — **not** original individual scores, tensor,
  or bootstrap draws. 008A's 760 replay rows are **fresh prompt-condition measurements**
  (same implementation/model), not recovered originals or 760 independent subjects; the
  replay resets and prefills each condition. Three aggregate means match with recorded
  absolute difference 0. The independent Python oracle uses **five tokens, block 12
  element 42**, comparing whole arrays for selected operations — not a second e75 study on
  the study corpus. Valuable corroboration with limited independence.
  **Disposition:** `accepted-confirmed-limitation`.
- **R66 — Novelty and priority.** KIND finding · FAILED ATTACK (existence of an
  interesting instrument) refuted; UNSUPPORTED CLAIM (priority) declined. Prior art:
  Radford/Jozefowicz/Sutskever 2017 (sentiment unit in a byte-level RNN); Tigges et al.
  2023 (sentiment directions/circuits); Meng et al. 2022 (causal tracing vs weight
  editing — ROME; FORTHBrain's ADD injects a fixed displacement; `act-restore` removes
  hooks, which is restoration, not clean-to-corrupt patching); Zhang & Nanda (metric and
  corruption sensitivity); Makelov et al. (steering can diverge from faithful
  attribution); Turner et al. ActAdd; Panickssery et al. CAA; TransformerLens, pyvene,
  NNsight/NDIF; even llama.cpp's CLI documents scaled layer-ranged control vectors. No
  exhaustive priority search or matched head-to-head was available; prior work supports
  methodological overlap, **not** a claim of copying, exact feature parity, or lack of
  implementation value. The credible contribution is a working Forth/GGUF implementation
  combining live operation rebinding, editable SwiGLU coordinates, cache handling, and
  restoration checks; available evidence does not establish priority even for that
  combination. No independent external replication of the precise e75 result was located;
  **absence of public evidence is not evidence of misconduct**. **Disposition:**
  `rejected-failed-attack` + `accepted-confirmed-limitation` + RB-10 (matched toolchain
  comparison; outside replication).

### Process section

- **R67 — Review-process independence.** KIND finding · VALID LIMITATION. "Independence"
  covers different kinds of checks: 009I.2B.3 and its metric review 3A both name GPT-6.2
  Sol and reuse the same single-token rows, but retain the failure (same-model reanalysis,
  not a retroactive pass); the local Qwen4 audit gave runtime identity checks and ran **no
  benchmark** (its challenge produced the useful 4.27-vs-3.74 reconciliation); 011D's
  clean checkout used SmolLM2, not a fresh 27B replication. Matching model IDs do not
  prove matching sessions; a runtime account is not a provider attestation. Roles are
  reported, not attestations of every decision or a measured authorship percentage.
  **Disposition:** `accepted-confirmed-limitation`; 012B distinguishes review assignments
  from demonstrated outside replication (see R20).
- **R68 — Historical negative-control failures.** KIND finding · VERIFIED DEFECT
  (historical). R002.P's claimed 5/5 rejection of FP32 accumulation was confounded by
  indexing; after correction, tolerance 1e-5 admitted the wrong accumulator (differences
  ~1.8e-7) in a **19-pass suite**, not 19 separate injections; a byte gate rejected it;
  later review detected 8/8 deliberately wrong rows and both injected failure modes
  exited 1. 009HR.2 records seven validation defects (layer 4 embeddings instead of layer
  3 output; numeric equality called bit identity; final-position-only checks). Fixing
  self-consistency did not erase extended reference failures. **Disposition:**
  `accepted-already-corrected`; preserved as the reason gates need isolated wrong
  controls and missing-input tests.
- **R69 — 010B.1 service-diagnosis lesson.** KIND finding · VERIFIED DEFECT (historical).
  Integer fd `8` passed where a `FILE*` was expected; a stack-order error; Forth `−9`
  (invalid memory) suppressed as if termination → exit 0. Follow-up probes challenged the
  `libcc`/mmap diagnosis. A lesson about foreign interfaces and exit status, **not** proof
  of a current runtime defect or of what the owner personally understood.
  **Disposition:** `accepted-already-corrected`.
- **R70 — 375/375 and the circularity charge.** KIND verification · FAILED ATTACK
  **refuted** (§4 item 13). The first broad run recorded 16 failures and one error; the
  final 011A log records 375 OK. Three counted cases exercise the Gate E **evaluator** on
  synthetic inputs; others explicitly compare Python and llama.cpp. A mixed regression
  count is legitimate, not 375 independent model validations. Demand: a per-claim matrix
  (serializer checks, synthetic gates, incumbent equivalence, independent numerical
  oracle, other engine, external replication), an isolated wrong control and a
  missing-input test for every gate. **Disposition:** `rejected-failed-attack` +
  `accepted-confirmed-limitation` (label 375/375 as a mixed suite — R20).
- **R71 — Archive volume and traceability.** KIND finding · VALID LIMITATION. The tree
  contains 622 Markdown paths (3,710,015 bytes; 577 under `experiments/`, 96
  `/REPORT.md`) against 358 `.fs` paths (2,254,150 bytes). Calling that too much prose is
  subjective; the concrete problems are **contradictory "authoritative" summaries,
  incomplete captures, and identifiers that need translation**: 011A's archive record
  names historical `d9cd09ce…` and `4dc2180b…` that did not resolve publicly at review;
  011D reports 220 mapped pairs, no topology/timestamp problems, 715 sanitized files of
  3,139 at export comparison, zero production sources changed at that tip — internal
  checks, not access to the original. **Disposition:** `accepted-corrected-in-012b`
  (add an assignment → public SHA → raw digest → superseding-decision index; flag missing
  data; ensure cited raw logs are tracked) + FAILED ATTACK preserved (§4 item 14: hash
  changes or absent originals alone establish no fabrication).
- **R72 — Expenditure arithmetic verified; ledger completeness defect.** KIND finding ·
  FAILED ATTACK (arithmetic wrong) refuted + VERIFIED DEFECT (ledger completeness). The
  live and repository ledgers matched byte-for-byte: $86.45 cumulative **supersedes**
  $72.94 (do not add both); $215.43 + $2.56 + $1.55 = **$219.54** owner-reported later
  charges → **$305.99** recorded metered AI subtotal; domain $66.40 + $1.00 (privacy $0)
  → **$373.39** combined. **UNSUPPORTED CLAIM** if represented as an audited build price:
  $86.45 is reported metadata (`reported_prior_project_spend_usd`), not a receipt; the
  inventory calls $2.56 "confirmed" while the JSON says `owner_reported`; 008–008D and
  009I.6.R are unknown; subscriptions, local compute, hardware, electricity, human time
  excluded; the validator checks copies and fixed totals, not billing. **Completeness
  defect:** 011E identifies OpenRouter **DeepSeek V4 Flash Latest** without a dedicated
  ledger row; owner-supplied amount **$1.05**. **Disposition:**
  `rejected-failed-attack` (arithmetic) + `accepted-corrected-in-012b`: add the 011E
  DeepSeek row ($1.05) to `docs/development-costs.json`/`.md`, recompute metered subtotal
  **$307.04** and combined **$374.44**, update every surface quoting the totals, and state
  that the Astra adversarial review was **subscription-based with no metered dollar cost
  (amount unknown; never invent a figure)**.
- **R73 — Product-fit judgment.** KIND finding · VALID LIMITATION. Pick this alpha for a
  trusted single-user Gforth host, an inspectable small-model experiment, or investigation
  of the 27B CPU result; choose an established inference stack for ordinary chat, multiple
  users, or varied model files; choose a training framework for gradient work. Feature
  comparison uses llama.cpp `1a7536a`, **not** the timed `fe14cad`; available features are
  not measured speed or parity promises. Three supported model entries; preflight checks
  layout/presence/dimensions/formats — not a cryptographic allowlist. "Hybrid" in the Qwen
  models is a **model architecture** (Gated DeltaNet + attention), not CPU/GPU placement
  or MoE. **Disposition:** `accepted-confirmed-limitation` (fit guidance belongs in docs;
  no claim change required beyond R11/R19 wording).
- **R74 — Context guide contradiction (opposite direction).** KIND finding · MISLEADING
  PRESENTATION. `docs/models.md` says validated inference and benchmarks used
  `ctx <= 4096`, but 010C.2.R ran **4,110 prompt tokens** at capacity 8,192 (three
  committed steps + 20 appended tokens; exact replay logits; first prefill 1,263.6 s,
  appended turn 9.13 s, synthetic and memory-pressured). Do not project that latency onto
  the optimized build or represent a single crossing as full-window validation.
  **Disposition:** `accepted-corrected-in-012b` (reconcile with R06).
- **R75 — Integration depth and loopback wording.** KIND finding · VALID LIMITATION.
  010B.4 covers curl, requests, httpx, isolated SillyTavern 1.19.1; client verification
  separates live 0.8B client use from 27B direct HTTP; later edit/Continue and Author's
  Note work is substantive; the reviewed 0.8B reuse path requires an override; edits can
  force replay. "Loopback-only" in the guide (`docs/sillytavern.md:40`) should say
  **default and supported use**, consistent with configurable binding (`httpd.fs:188–202`)
  — treat local-only as supported use, not enforced isolation. No comprehensive official
  SDK, soak, or concurrent-service qualification is established. Release notes mention
  historical worker-slice mismatch and native SIGILL caveats; not present-day crash
  reproductions. **Disposition:** `accepted-corrected-in-012b` (wording).
- **R76 — Maintenance capacity and the missing regression runner.** KIND finding ·
  VERIFIED DEFECT (onboarding). One listed contributor; zero stars/forks on creation day;
  a tag but no GitHub Releases entries; only `deploy-pages.yml` in the workflow directory.
  `CONTRIBUTING.md:55–60` points to **`tests/run_regressions.py`, which is absent** from
  the pinned tests listing (confirmed still absent at the remediation base). Adoption
  snapshots are no quality score or SLA. Compare llama.cpp's ~139k stars/27k forks, C API
  versioning, releases. THIRD_PARTY_NOTICES correctly distinguishes MIT engine,
  GPL-3.0-or-later Gforth, Apache-2.0 reference weights; contributor restrictions differ
  from licensing. **Disposition:** `accepted-corrected-in-012b` (fix the CONTRIBUTING
  reference to an actually-present command; see 012B); priority: clean-install CI,
  executable contributor instructions, client matrices, endurance evidence (RB-11).
- **R77 — Competitors expose internals.** KIND verification · FAILED ATTACK refuted in
  both directions (§4 item 16). Claiming FORTHBrain has nothing distinctive fails; so does
  claiming alternatives are black boxes: llama.cpp evaluation callbacks, LoRA/control
  vectors, context/sequence state I/O, WIP training example; PyTorch forward hooks,
  autograd, optimizers, state dicts; TransformerLens/pyvene/NNsight interventions; MLX LM
  generation/quantization/fine-tuning and persistent prompt caches. The defensible
  difference is editing a numerical binding, observing a particular intermediate, and
  managing cache validity in the same live Forth environment. Whether the integrated
  workflow is faster to use or more reliable is an **open question** (RB-10).
- **R78 — Roadmap feasibility assessments.** KIND finding · OPEN QUESTION assessments
  (not forecasts or delivery commitments): CPU optimization/concurrency (engineering;
  009 autotuner took **20.5% more elapsed time** than static native on an independent
  workload — 94,436 vs 78,394 units — require held-out end-to-end wins including tuning
  cost); Metal/hybrid (high engineering cost, no language impossibility; demonstrate one
  resident block, then parity/memory/latency with probes on/off); Qwen4/MoE (hybrid
  recurrent/attention ≠ expert routing; sparse activation doesn't remove expert storage);
  Linux Pi/embedded (portability project; Pico 2 faces a **hard capacity limit**: 4 MiB
  flash, 520 KiB SRAM vs smallest file 91,893,088 B); Brainware/persistence (plausible as
  versioned hash-bound profiles with replay tests; distinct from persisting KV/weights/
  settings); modification/training/coordination (adapter import < training; continual
  learning needs supervision/retention/transfer/forgetting tests; ~1B Core Brain question
  requires tool support and held-out success). **Disposition:** `open-question` →
  research backlog RB-12.

---

## 3. Note-only findings

- **N01 — `directional_consistency` sign convention and supersession map.** KIND finding.
  The active runner records runner-up specs but still computes direction against the
  **primary** sign, so the opposite arm's `directional_consistency: 0.0` can mislead
  downstream readers; it passes `multiplicity_result=None` and emits
  `unverified_pending_prospective_multiplicity_correction` on descriptive success.
  Recommendation: publish a machine-readable supersession map; separate "sites observed /
  sites perturbed / cases oracle-tested"; specify sign convention per arm; link the
  correction directly from each current entry point. **Disposition:**
  `accepted-corrected-in-012b` (docs/research-index.md and the 012B correction matrix
  state the sign convention and addressability) + `accepted-deferred-to-012c` (runner
  convention fix is research-tooling code; recorded in the 012C handoff as low priority).
- **N02 — "Live inspection & intervention on all 46,080" is addressability, not
  exhaustive testing.** KIND finding. `docs/research-index.md:15` (and development
  history/research docs) can be read as exhaustive intervention evidence; the module
  supports up to eight simultaneous edits; defensible as **addressability**.
  **Disposition:** `accepted-corrected-in-012b` (wording: "addressable…; intervention
  evidence covers the selected sites and the 760-row replay").
- **N03 — Demo C restoration scope.** KIND finding. `restored_bytes_differ=0` proves
  restoration of **this logit buffer**, not reversal of previously generated text or
  equality of all internal state; byte counts are not token counts or effect sizes.
  **Disposition:** `accepted-corrected-in-012b` (wording wherever restoration is
  described; folded into R18 surfaces).
- **N04 — "Not literally constant" / task-frame wording.** KIND finding. The primary
  shift ranges −0.891 to −0.434; "consistent label-margin shift within this task frame"
  is more exact than "unconditional". **Disposition:**
  `accepted-corrected-in-012b` (folded into R18/R55 wording actions).
- **N05 — Stale pre-public sentence in `docs/vision.md`.** KIND finding.
  `docs/vision.md:42–43` says FORTHBrain "has not been publicly released", stale relative
  to the public `v0.1.0-alpha.1` tag. **Disposition:** `accepted-corrected-in-012b`.
- **N06 — "Static site with zero tracking" is not a verified logging account.** KIND
  finding. The footer claim is not verified by this review (no server-log audit).
  **Disposition:** `accepted-corrected-in-012b` (soften to "no third-party analytics or
  tracking scripts are loaded" unless the owner can verify server logging).

## 4. Failed attacks preserved (with attached limitations)

Per the assignment, failed attacks are **not deleted**; each is preserved with the
limitations that remain attached to it.

1. **Missing optional discovery files** (`robots.txt`, `sitemap.xml` 404). Does not
   discredit the software; neither is a broken navigation link.
2. **The losing example is hidden.** False: the 0.8B loss and "Where llama.cpp Is Faster
   & Explicit Boundaries" are published, including the full memory/0.8B contrast figure.
3. **"No runtime or build dependency on llama.cpp/GGML exists" as a wrapper claim.**
   The narrow engine statement survives; the optional pinned reference toolchain is
   distinct and disclosed.
4. **Different model files or invented revision.** Refuted: identity verified (rev,
   31,457,991,680 bytes, SHA-256, HF LFS metadata; M2→`d672aee` mapping). Limitations:
   no independent rehash or per-process rehash; no binary-manifest attestation; neither
   pin proves the binary loaded.
5. **Skipped prompts, a hidden cache hit, or a free eighth step.** Refuted: token paths
   identical (55/55, 185/185); `gen=8 fwd_calls=7`; the eighth choice is never fed back;
   warmups suppressed. Limitations: matching logic is not a hard failure gate; 16 distinct
   prompt-position choices, not 1,024 independent confirmations; no end-of-generation
   stop; fragments are not a quality test.
6. **Cherry-picking ten threads creates the win.** Refuted: best-per-engine and pooled
   bounds preserve separation (R28). Limitations: descriptive extrema, not future bounds;
   the optimum is less stable than the ranking; warm internal timings.
7. **"Turning BLAS on would reverse decode."** Unsupported on this evidence. BLAS-off is
   a legitimate native comparison; no demonstrated reversal; whether tuning closes the
   gap is an open question.
8. **A wrapper around llama.cpp, BLAS, or a hidden C inference engine.** Refuted by the
   Forth implementation trace and census (R41). Limitations: census excludes runtime,
   tests, experiments, benchmarks, dynamic strings; says nothing about cycles; the server
   embeds real C for SIGTERM.
9. **Portable cannot infer.** Refuted: 009A.1 30-layer portable run, max_abs_error 0.0;
   011A isolation results. Limitations: not competitive at 27B; not validated outside
   Gforth/macOS; Gforth libcc/mmap/POSIX/socket dependencies and cold compilation remain.
10. **"Just a prompt shell."** Refuted: lifecycle API, `/forth`, XT swapping, sampler
    replacement, token hooks (R45). Limitations: dynamic ≠ unconstrained — busy guard,
    hook-identity fallback, opaque mutable state, restart for architecture changes
    (R47).
11. **"Their sentiment trick is literally an output bias pasted on afterward."**
    Refuted: the intervention is internal (FP32 SwiGLU intermediate before
    down-projection), not a post-hoc output edit. Limitations: a development constant
    closely predicts the binary decisions (63/64); specificity and normal-mediation claims
    remain unsupported (R09/R55).
12. **"They counted eight forwards while doing seven."** Refuted for 011A: both engines
    use seven timed forwards. Limitations: the historical numerator dispute (4.27 vs 3.74,
    14.29%) was real and is preserved as corrected by the convention erratum (R37).
13. **"All tests are circular or the 375 count is invented."** Refuted: first run 16
    failures + 1 error, final 375 OK; mixed-suite composition is documented (R70).
    Limitations: aggregate green counts cannot substitute for a per-claim matrix, isolated
    wrong controls, and missing-input tests.
14. **Hash changes / absent originals establish fabrication.** Refuted: privacy
    sanitization is disclosed; 011D reports 220 mapped pairs and 715 sanitized files of
    3,139. Limitations: public records cannot establish equivalence to a private original;
    some historical captures are unavailable.
15. **"The expenditure arithmetic is wrong."** Refuted: ledger arithmetic verified
    ($305.99 + $67.40 = $373.39 at review time; R72). Limitations: not an audited build
    price; $86.45 is reported metadata; several windows unknown; the 011E DeepSeek row is
    a **separate accepted completeness defect** ($307.04/$374.44 after correction).
16. **"FORTHBrain has nothing distinctive" / "alternatives are black boxes."** Both
    refuted (R77). Limitations: integrated-workflow usability superiority is an open
    question; competitor features are not measured parity.
17. **The `fabs < 1e300` finiteness predicate / softmax.** Refuted as a numerical attack:
    it rejects no finite F32 logit; softmax subtracts the maximum. Limitations: it is a
    magnitude policy, not exact binary64 finiteness — a low-priority naming/range issue,
    not evidence of incorrect normal inference.
18. **"Turn off repacking and all the advantages vanish."** Demonstrably false: most of
    the absolute RSS gap disappears (92.5888%) when the comparator changes, but FORTHBrain
    retains a substantial speed lead (F vs best L0: 2.304/2.122× prefill, 1.481/1.467×
    decode) and L0 decode is nearly unchanged. Limitations: L0 is the strongest existing
    memory counterexample; the speed comparison's generalization limits remain (R10).
19. **Blaming E-cores or a competing service for the F16 slowdown or the win.**
    Unsupported without affinity/placement evidence (R32). Limitations: the F16 screen
    drop (13.82/3.497 vs 21.28/4.025) is real; its cause is unattributed.
20. **"Verified 16K means 16K tokens ran through the 27B model."** Misleading — recorded
    as an accepted finding (R06), not a failed attack: "16K verified" belongs to 0.8B;
    the 27B 16K-capacity test began with 217 tokens.

## 5. Hostile-comment mapping (report §"Ten hostile comments")

The report's ten internal stress-test comments map onto registered findings as follows
(accuracy ratings are the reviewer's own):

| # | Comment (abridged) | Reviewer rating | Maps to |
|---:|---|---|---|
| 1 | Ten-thread memory number comes from a 10→12→16 process | Accurate | R01, R30 |
| 2 | Repack off erases all advantages | Demonstrably false | §4 item 18 |
| 3 | Counted eight forwards while doing seven | Demonstrably false | §4 item 12, R37 |
| 4 | Didn't test the usual Apple BLAS path | Accurate | R10, R34, R35 |
| 5 | C inference library in a Forth costume | Demonstrably false | §4 item 8, R41 |
| 6 | Right 404 but two cells deeper | Accurate | R02, R49 |
| 7 | "Verified 16K" = 16K tokens through the 27B | Misleading | R06 |
| 8 | Sentiment trick is an output bias pasted on | Demonstrably false | §4 item 11, R09, R55 |
| 9 | Code declared statistical success without correction | Accurate (historical) | R03, R62, R64 |
| 10 | AI built and checked it all for $373 | Misleading | R72, R70 |

## 6. Routing summary

- **012B (active public claims):** R01, R04, R05 (guide), R06, R08, R09 (wording),
  R11–R22 (site/docs wording), R29 (tables), R36 (wording), R39 (stale pair), R42
  (expf), R53 (guide), R71 (index), R72 (ledger +$1.05 → $307.04/$374.44), R74, R75,
  R76 (CONTRIBUTING), N01–N06. Full surface list in
  `experiments/012b-adversarial-claims-remediation/public-claims-correction-matrix.md`.
- **012C (runtime/source, via handoff):** R02/R49 (RH-1 guard stack), R07/R50 (RH-2
  progress callback), R51 (RH-3 allocation ownership), R52 (RH-4 interface consistency),
  R05/R55-policy (RH-5 seed generator policy), R54 (RH-6 stop-rescan/maintainability),
  N01 (runner sign convention, low priority). Handoff:
  `experiments/012b-adversarial-claims-remediation/runtime-remediation-handoff.md`.
- **Research backlog:** RB-1 isolated RSS, RB-2 intervention specificity experiments,
  RB-3 BF16/BLAS counterbenchmark, RB-4 build manifest, RB-5 host telemetry/blocks,
  RB-6 thread-pool A/B, RB-7 (within RB-3), RB-8 second-OS portability run, RB-9
  prospective preregistration, RB-10 toolchain matched comparison + outside replication,
  RB-11 clean-install CI/endurance, RB-12 roadmap gates. Backlog:
  `experiments/012b-adversarial-claims-remediation/research-backlog.md`.
- **Retained supported headlines:** ~66–89% higher prefill (1.66–1.89×) and ~47–48%
  higher committed-forward decode (1.47–1.48×), best-per-phase; plus single-config totals
  W3 4.436645 s vs 8.051439 s (~44.9% less) and CARD 11.369451 s vs 18.899655 s
  (~39.8% less), labeled warm internal timings (R28).