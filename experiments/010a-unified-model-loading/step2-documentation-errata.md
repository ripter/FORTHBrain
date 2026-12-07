# 010A Step-2 documentation erratum (009I.5B / 009I.5B.R)

**Assignment:** 010A — Unified model loading and supported-model graduation.

**Purpose:** Additive, documentation-only correction of the five Step-2 findings
recorded by the independent review `experiments/009i5br-strict-parity-integration-review/REPORT.md`
(N-1, P-1, D-1, D-2, D-3). The review found **no numerical defect and no
production integration defect**; this erratum corrects the documentation record
only.

**Scope restriction (per assignment):** No numerical kernel change and no
additional performance campaign. Both historical archives
(`009i5b-strict-parity-kernel-integration` and `009i5br-strict-parity-integration-review`)
are preserved byte-for-byte; this document is the additive correction and does
not modify them.

**Repository context:** Verified at the start of 010A. Canonical HEAD
`5b1fc8960752167880c86c37d23ccff15cc4a590` (009I.5B.R completion); the R002
research worktree untouched and clean at
`0fc033800f7dcf74cbbf6a8e943dd3211779e384`.

---

## N-1 (material — evidence defect): the archived 27B long32 "decode" captures exercised zero decode steps

### What the archive claims

`experiments/009i5b-strict-parity-kernel-integration/complete-model-numerical-parity.json`
records, under `qwen38_27b`:

- `"decode_long32_8_committed_tokens"` with `"incumbent_vs_candidate_bytes_differ": 0`;
- the note: `"bounded representative workloads: production prefill plus eight
  actual committed decode steps per capture (the decode path is exercised on
  real layers)"`.

`experiments/009i5b-strict-parity-kernel-integration/REPORT.md` states "prefill
and decode (8 committed decode tokens on 27B)". The archive runner
`tools/run_27b_bounded.py` docstring states "at least one actual committed
decode step (8 generated tokens)".

### What is actually the case

The six archived `27b-long32-*` captures
(`27b-long32-inc-b8-prefill`, `-decode`, `27b-long32-cand-b8-prefill`, `-decode`,
`27b-long32-cand-b16-prefill`, `-decode`) are **byte-identical duplicates of the
prefill captures**: all six share SHA-256 `b7611136630bde5b46e549678efbb9113ad613e84bfdeca37b8120f1b69b9a9c`.
**Zero decode forward steps ran** in any of them.

Mechanism (confirmed independently by the review probe
`probes/009i5br-27b-decode-audit.fs`, reproduced in
`009i5br/evidence/logs/27b-decode-audit.out`):

- `src/generate-cached.fs` `(cgen-decode-loop)` is entered with
  `have-logits? = true`, so iteration 0 samples from the **prefill logits**
  without running `arch-step`.
- For the long32 fixture the first greedy token is `248046`, which satisfies
  `tok-eog?` (EOS). The loop therefore `leave`s before any decode forward pass,
  and the capture buffer still holds the prefill logits.
- Audit result on Qwen3.8-27B-UD-Q8_K_XL (nw=10, candidate selected):

  ```
  long32: generated_tokens=1  stop_reason=EOG  generated_ids=248046
           prefill_vs_post_decode_bytes_differ=0
           decode_forward_steps=0  (first sampled token was EOG; arch-step never ran)
  w2:     generated_tokens=8  stop_reason=MAX  generated_ids=9419 0 2500 628 353 1438 488 3242
           prefill_vs_post_decode_bytes_differ=918256
           decode_forward_steps>=1
  ```

### Corrected statements

1. `decode_long32_8_committed_tokens` is a **prefill-only** comparison: the
   long32 captures are prefill logit captures (byte-identical to each other);
   they do not exercise the decode path and contain no committed decode tokens.
   The `incumbent_vs_candidate` equality for those captures remains valid but
   covers prefill only.
2. The "eight actual committed decode steps per capture" claim applies to the
   **w2** captures only, and the wording in `REPORT.md` ("prefill and decode
   (8 committed decode tokens on 27B)") must be read with the w2 fixture in
   mind. There is exactly one committed-decode-token issue to note about w2 as
   well: with iteration 0 sampling from prefill logits, 8 committed tokens
   correspond to **at least one decode forward pass** (the review characterized
   it as ≥7 `arch-step` executions; the audit probe asserts `>=1`).
3. The `run_27b_bounded.py` docstring phrase "at least one actual committed
   decode step (8 generated tokens)" is satisfied **only by the w2 workload**,
   not by long32. (The runner's `I5B_PROMPT` loop includes both; the w2 portion
   carries the decode evidence.)

### The valid 27B decode evidence

The decode-path parity conclusion **survives** on the w2 fixture:

- model-level: `decode_w2_8_committed_tokens.incumbent_vs_candidate_bytes_differ
  = 0` (complete 993,280-byte logit vectors, incumbent vs candidate, after
  8 committed tokens and ≥1 decode forward pass);
- independent review reproduction: 27B w2 dumps byte-identical to the archived
  captures (`w2-prefill` = `863a1a72…`, `w2-postdecode` = `696f00b7…`), with
  `prefill_vs_post_decode_bytes_differ = 918256`;
- the 0.8B w2 and long32 fixtures also show decode captures differing from
  their prefill captures;
- the 27B complete-model timing used w2 and is unaffected.

## N-1 follow-up: exactly which vectors the reported 918,256 differing bytes compare

The figure `prefill_vs_post_decode_bytes_differ = 918256` compares **two
complete logit vectors of the same configuration**: the full prefill logit
vector (993,280 bytes = 248,320 vocab × 4 bytes) and the full logit vector
captured after the decode loop (same size), for the **same candidate/mod
configuration**. Both vectors belong to a single run; the byte-difference count
shows that the decode forward pass changed the logits — i.e., it distinguishes
**prefill from decode** within one configuration.

It is **not** a candidate-versus-incumbent numerical comparison. The
candidate-versus-incumbent comparison for the w2 decode capture is the separate
field `decode_w2_8_committed_tokens.incumbent_vs_candidate_bytes_differ`, which
is 0 (complete vectors byte-identical). Do not read the 918,256 bytes as any
numerical difference between engine variants or between FORTHBrain and any
reference implementation.

## P-1 (non-blocking — methodological): qualify the noise-sensitive minimum speed-ratio acceptance rule

The support rule used in the Step-2 kernel performance campaign is
**min per-round paired speedup &gt; 1.0** where the paired ratio is stored
per-round (`A_us*1000/B_us`) and the tool reports the min/median/max of the
per-round ratios.

Independent alternating A/B reproduction in 009I.5B.R showed that for the
~50 µs `08b_attn_q` shape (4096×1024) at low round counts the **paired minimum
is noise-dominated**: the independent c10 run reported FP16
`paired_speedup_min = 0.992` (median ~1.19) despite complete byte parity
(`bytes_differ = 0`) in every round. The archived c08 figure for the same shape
(min 1.166, 7 rounds) sits within that noise band.

Qualified reading of the rule:

1. The `min > 1.0` criterion is an adequacy check **for large, well-conditioned
   shapes at adequate round counts**, not a general per-shape support verdict.
2. For short-duration shapes (high tens of microseconds), the minimum of the
   per-round paired ratios is dominated by timer noise and scheduling; such
   minima near or slightly below 1.0 with a median comfortably above 1.0 and
   zero byte differences are **not** evidence of regression.
3. Support decisions should be taken from the median and the distribution, with
   the round count stated; minima close to 1.0 on short shapes should be
   reported as noise-dominated rather than as support failures.
4. The 27B production shapes (12288×5120, 32768×5120, nw=1/8/10) meet the rule
   with margins at 19-round and 11-round runs and are unaffected.

No measurement is withdrawn; the raw logs are preserved. All A/B rounds in both
the archive and the review reproduced `bytes_differ = 0` (byte parity),
including the noisy c10 rounds.

## D-1 (non-blocking — verification coverage): supplement the integration manifest with the seven added production/test files

`experiments/009i5b-strict-parity-kernel-integration/archive-integrity.json`
documents the **3 modified** production files only:

- `backends/apple-arm64/backend.fs`
- `backends/apple-arm64/build.sh`
- `docs/backends.md`

It omits the **7 files added** by the 009I.5B integration (the complete
non-experiment surface change of the integration is 3 modified + 7 added,
0 removed). Supplementing the manifest, the added files and their SHA-256 at
canonical HEAD `5b1fc8960752167880c86c37d23ccff15cc4a590` are:

| file | SHA-256 |
|---|---|
| `src/arm64/bind-r002-strict.fs` | `62ccb6d45aec06556e4a0e0f389b386cb8a04bce5ea5a2e63765409d245a29fb` |
| `src/arm64/emit-r002-strict-bf16.fs` | `0c280b58012a42fa61a8dd4e43173b652cb898c612dc8bab8401bf1b55562d99` |
| `src/arm64/emit-r002-strict-f16.fs` | `33d7b133796c2e1a4ed166f16a7d6a72884b27bfc86e6bb37a8045e289bb405f` |
| `src/arm64/generate-r002-strict.fs` | `99ccb42b0c6a2e0f60c9f0d66c70820bb16bbde03b8ee3dd051c027512789409` (byte-identical to the R002 research generator, 27,063 bytes) |
| `src/r002-strict-native.fs` | `d3e2f776ad3715af65aeb5a7400c998e89e04b1e4314467ea5be0c6c7f033f6b` |
| `tests/r002-strict-state-009i5b.fs` | `e69aa62b1eaab036c3d1c87863d85cf9f4295d5fd35c95a231c525229796f9aa` |
| `tests/test_009i5b_acceptance.py` | `baa5326454843a65695de97dde5782b1c878b549673cff4defd83e759cee95aa` |

The independent review archive already records this complete surface in its own
`archive-integrity.json` (`non_experiment_surface`); this erratum adds the same
information to the historical record adjacent to the original manifest.

## D-2 (non-blocking — documentation): emitted assembly and instruction identity versus whole-file dylib identity

The whole-file SHA-256 of the two production dylibs
(`libforth_r002_strict_{bf16,f16}.dylib`) is **not a stable reproducibility
handle**: each fresh link embeds a new linker `LC_UUID`, so the same emitted
code relinked at a different time produces a different whole-file hash.

The stable identity is at the code level:

- the emitted `.s` files are byte-identical across research and production
  builds;
- the `__TEXT,__text` section bytes are byte-identical;
- the instruction **encodings** are byte-identical: 253 (BF16) and 250 (FP16)
  instructions with identical encodings and mnemonics; only the *printed*
  absolute branch targets in disassembly differ, by the function base offset
  (research `0x850`, production `0x2a0` — the encodings carry the relative
  offsets and are equal).

When verifying that a rebuilt dylib is the qualified kernel, compare the
emitted assembly/`__TEXT,__text` section/instruction encodings (or the recorded
instruction-identity artifacts), not the whole-file SHA-256.

## D-3 (non-blocking — reproduction): required working directory and reproduction prerequisites

`probes/README.md` (009I.5B archive) does not state the required working
directory. All explicit commands are **repository-root-relative** and correct
from the repository root, and the tool sources use relative `require` paths
that invite invocation from `tools/` — which fails.

Documented reproduction prerequisites:

1. **Working directory:** the repository root, i.e.
   `/Users/<user>/dev/FORTHBrain` (canonical checkout), or any checkout
   with the same relative layout (`src/`, `tests/`, `backends/`,
   `architectures/`, `build/`). From this directory run every probe and tool
   command with the environment below. Do not run from `tools/` or
   `experiments/009i5b-strict-parity-kernel-integration/tools/`.
2. **Environment** (as the archived 009I.5A tooling):
   ```
   export FORTHBRAIN_LIBDIR=/Users/<user>/dev/FORTHBrain/build
   export XDG_CACHE_HOME=/Users/<user>/dev/FORTHBrain/build/gforth-cache-009
   export TERM=dumb            # probes; the broad regression uses xterm-256color
   export GFORTH_FAST=/Users/<user>/local/gforth-1.0.2/bin/gforth-fast
   ```
   (`GFORTH` is honoured by the python runner; the established Gforth 1.0.2
   environment is required.)
3. **Native dylib build** (byte-stable for the existing libraries):
   `sh backends/apple-arm64/build.sh` (and the full set from
   `bench/build-all.sh` where the complete native operation set is needed).
4. **Model files** for model-level probes/captures/benches:
   `Qwen3.5-0.8B-UD-Q8_K_XL.gguf` and `Qwen3.8-27B-UD-Q8_K_XL.gguf` present at
   the recorded paths (or via the recorded override variables), plus the
   SmolLM2 reference Brain for the SmolLM2 suites. The model-free probes
   (canary, adversarial, smoke) need no model.
5. **Isolated caches:** `XDG_CACHE_HOME` per above keeps libcc caches out of
   the user profile; rebuilds that must be byte-stable additionally use the
   assignment's isolated cache directory.

---

## Disposition of the five findings

| Finding | Severity | Disposition |
|---|---|---|
| N-1 | material — evidence defect | corrected here; archive text stands as historical record; no code change, no re-measurement |
| P-1 | non-blocking — methodological | qualified here; support rule retained with documented noise sensitivity |
| D-1 | non-blocking — coverage | manifest supplemented here (7 files + SHA-256s) |
| D-2 | non-blocking — documentation | identity guidance corrected here (assembly/encodings, not whole-file hashes) |
| D-3 | non-blocking — reproduction | prerequisites documented here; archive `probes/README.md` preserved unchanged |

Both historical archives remain byte-for-byte preserved; the R002 research
worktree remains untouched at `0fc0338`; the two untracked recovery drafts
(`tests/qwen27b-exec-009i2b.fs`, `tests/qwen27b-generate-009i2b.fs`) remain
byte-identical and untracked.
