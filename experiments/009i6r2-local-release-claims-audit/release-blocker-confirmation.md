# 009I.6.R2 — Release Blocker Confirmation

**Reviewer:** Qwen4-35B-A3B (local). **Method:** independent inspection of logs, scripts,
source and repository state at HEAD `4dc2180`. No fixes implemented.

Summary: **all five MiniMax blockers (RB-1 … RB-5) are confirmed.** I add three further
material items (X1–X3) that should be resolved or explicitly accepted before publication,
though I do not rank them as hard blockers.

## RB-1 — No-build portable paths fail. CONFIRMED.

**Evidence.** Fresh-clone logs in
`experiments/009i6r-cpu-optimization-closure/logs/`:

- CLI default (auto), no build, cold libcc cache → `load failed: libtool link failed`
  (`ld: library 'forth_q4q8' not found`); no portable fallback occurs.
- Server `--backend portable`, no build, cold cache → `clang: error: linker command
  failed … libtool link failed`, rc=1.
- Only `FORTHBRAIN_PORTABLE_CORE=1 gforth-fast cli.fs` works with no build.

The README (lines 118–120) states the CLI "falls back to portable execution and prints a
warning" when native libraries are absent. That statement is contradicted by the archived
logs. The server's documented portable mode (README quick-start D) also fails without a
build.

**User impact.** The first thing a new developer does — clone, follow the portable quick
start — fails. Highest-visibility defect in the repository.

**Severity.** High (blocks first-run success).

**Recommended bounded correction.** Either (a) make the native backend loader skip
unlinkable libraries and fall back to portable with a warning (matches the README), or
(b) correct the README and make `--backend portable` genuinely not require native linking.
(a) is the better product decision; (b) is the smaller change. Either way the no-build
path must work end-to-end for SmolLM2.

**Must resolve before developer preview?** Yes — it is the front door.

## RB-2 — Gforth 1.0.2 acquisition undocumented. CONFIRMED.

**Evidence.** README names "Gforth 1.0.2 (`gforth`, `gforth-fast`)" as a requirement
(line 87) and again for the server (line 338); no install/download/build instructions
exist in README or `docs/` (searched). The tested installation is a developer-local build
at `/Users/<user>/local/gforth-1.0.2` (visible in probe logs and script
fallbacks). `THIRD_PARTY_NOTICES.md` links the Gforth homepage but is a notices document,
not installation guidance.

**User impact.** Nothing runs without Gforth; a newcomer has no documented path to it.

**Severity.** High (hard dependency, zero instructions).

**Recommended bounded correction.** An `docs/installation.md` (or README section): Gforth
1.0.2 source URL, build commands for Apple Silicon, verification (`gforth --version`),
note that `gforth-fast` is required for performance, and the GPL-3.0-or-later status with
the pointer already in THIRD_PARTY_NOTICES.

**Must resolve before developer preview?** Yes.

## RB-3 — Test suite bound to developer paths. CONFIRMED (counts independently re-derived).

**Evidence.** Tracked-file counts at HEAD:

- 66 `tests/test_*.py` files; **32** contain `/Users/<user>` paths.
- **63** tracked files under `tests/` contain developer paths (matches MiniMax's 63; my
  first unfiltered count of 138 included untracked cache files — corrected to tracked-only).
- Examples include hard-coded model paths with no override (`tests/elem-state-009i6.fs`,
  `tests/test_009i5a_acceptance.py`); some honor `FORTHBRAIN_GFORTH`, several do not.
- Repository-wide, tracked files containing developer paths grew from 651 (at `b986f56`,
  MiniMax's starting point — they reported 649, a ±2 counting-point difference) to **726
  at HEAD**, because every new evidence archive records paths inside it. This growth is
  expected and acceptable for archives; the fix targets `tests/`, `tools/`, `backends/`.

**User impact.** "Reproducible tests" cannot be claimed; a new developer's test run will
fail or silently skip.

**Severity.** Medium-high (credibility of the test story).

**Recommended bounded correction.** A `tests/config` module (or documented env vars) with
model/Gforth path overrides and graceful skips; parameterize the 32 Python files and the
`.fs` probes that hard-code paths. Leave `experiments/` untouched.

**Must resolve before developer preview?** Recommended yes — or the preview must state
tests are developer-environment-bound. I would not publish a "364/364 regression" claim
without a way for outsiders to run it.

## RB-4 — `examples/activation-research-demo.fs` broken at HEAD. CONFIRMED.

**Evidence.** Fresh-clone log: `examples/activation-research-demo.fs:28:18: error:
Undefined word cgen-fmt-buf` (removed engine internals; also references `GEN-FMT-CAP`,
`chat-format-smollm2`). The capability itself works through the current API — the 009I.6.R
feasibility probe (`probes/009i6r-activation-feasibility.fs`) passes and is archived.

**User impact.** Demonstration C has no working shipped example; a newcomer following
`examples/` hits an error.

**Severity.** Medium (demo-facing, not engine-facing).

**Recommended bounded correction.** Replace the example with a current-API script derived
from the feasibility probe (observe → intervene → restore, with printed logits delta).

**Must resolve before developer preview?** Yes if demonstration C is advertised; the
probe is a working basis, so the fix is small.

## RB-5 — Engine-only build sequence undocumented; one script fails without pinned GGML. CONFIRMED.

**Evidence.**

- `bench/build-opt-007a.sh` compiles `reference/ggml-opt-driver.c` against
  `build/pinned-ggml-source/ggml/include`; on a fresh clone that directory does not exist
  (gitignored; fetched by `bench/build-reference-llama.sh`). Fresh-clone log:
  `fatal error: 'ggml.h' file not found`, rc=1.
- `bench/build.sh` builds `libforthneon.dylib`, which the native binding chain requires
  (`src/arm64/bind.fs` loads `forthneon`); it is invoked by `bench/build-all.sh` but is
  not mentioned in the README build section, and a developer running the individual
  `bench/build-*.sh` scripts by hand can miss it.
- The README's only documented build is `sh bench/build-all.sh`, which additionally
  fetches and builds the pinned llama.cpp reference (needs network + CMake). There is no
  documented engine-only sequence.

**User impact.** A developer who builds what the README names but skips the reference
fetch, or builds scripts piecemeal, ends with a native library set that cannot load
(`ld: library 'forthneon' not found` observed in the fresh-clone partial-build case).

**Severity.** Medium-high (build fragility).

**Recommended bounded correction.** Document an engine-only sequence (the six scripts in
dependency order, excluding `build-opt-007a.sh` which is competitor-only, or making that
script skip gracefully when pinned headers are absent), and mention `bench/build.sh`
explicitly.

**Must resolve before developer preview?** Yes — build success is a prerequisite for
every demonstration.

## Additional material findings (not in MiniMax's blocker list)

### X1 — Stale README performance figures contradict current evidence. (Must-fix gate.)

README lines 252–257 still state 27B "native decode was measured at about 2.6 tokens/s …
with prefill about 0.87 tokens/s", and `supported-model-matrix.md` says "native decode
about 1 token/s". Every recent archive measures 3.6–4.1 tok/s decode and 13.9–18.9 tok/s
batched prefill. MiniMax classified this as documentation item RD-2/D1; I escalate it to
a **publication gate**: publishing the README as-is would put numbers on the landing page
that are contradicted by the project's own archives within minutes of reading. The roadmap
row "R002 hardware optimization next" is likewise stale (R002 concluded; 009I.6 closed
the CPU cycle).

### X2 — Decode-convention inconsistency between JSON and Markdown in the 009I.6.R archive.

`independent-performance-results.json` stores `decode_tok_per_s_median` computed as
`generated/decode_ms` (e.g. 4.27 for the 27B incumbent), while the report tables use the
llama.cpp-matched `(generated−1)/decode_ms` convention (3.74). Both are disclosed in
`qwen27b-qualification.md` §4, but the coexistence is a number-confusion hazard for 011A.
Recommend annotating the JSON fields or normalizing to the forward-call convention.

### X3 — Qwen model acquisition gap.

No download source exists for either Qwen GGUF (only name/size/digest). Demonstration B
(SillyTavern + Qwen3.5-0.8B) and reproduction of any Qwen benchmark are impossible for an
outsider without the file. Either document a source (if redistribution is license-clear)
or state "supplied separately; obtain from the model publisher" and adjust the demos to
SmolLM2 where possible. Related licensing question (weight redistribution) is already
flagged in THIRD_PARTY_NOTICES §"Unresolved" item 3.

## Agreement statement

I agree with MiniMax's five-blocker list, their severity ordering (none architectural),
and their recommendation that none require redesign — only bounded engineering and
documentation work. I add X1 as a must-fix publication gate and X2/X3 as 011A items.