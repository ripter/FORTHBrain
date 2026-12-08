# 010A.R — Unified model loading: per-claim verification

Independent verification of the 010A unified-loading claims. Every result below
was produced by this review using the public engine interface
(`fb-load`, `fb-load-check`, `fb-model-*`, `fb-support-class*`) and the public
CLI (`/load`). Nothing was taken from the 010A archive's own test output.

Scripts: `build/tmp/010ar/scripts/indep-a-010ar.fs` (engine, llama package),
`build/tmp/010ar/scripts/probe-*.fs`, `build/tmp/010ar/scripts/run_indep_a.py`,
`build/tmp/010ar/scripts/run_cli_010ar.py`.
Logs: `build/tmp/010ar/logs/`.

## 1. `/load` uses metadata-driven architecture selection

**Verified.** A SmolLM2-135M GGUF exposed under the name
`Qwen3.8-27B-UD-Q8_K_XL.gguf` (symlink) loads through `fb-load` and reports:

```text
config=smollm2-135m   arch=llama   class=supported
```

Selection therefore reads `general.architecture` and the package configuration
probe, not the file name. `general.parameter_count` is absent from all three
recorded model files (the loader reports `params=unknown`), yet classification
is correct for all three — so selection cannot depend on the parameter count.
The catalog lookup is `architectures/catalog.txt` → `arch-find-architecture`;
there is no name or size heuristic in `src/model-load.fs`.

## 2. Supported configurations are accurately classified

| Input | Classification | Diagnostic |
|---|---|---|
| SmolLM2-135M-Instruct-Q4_0 | `supported`, `smollm2-135m` | — |
| Qwen3.5-0.8B-UD-Q8_K_XL | `supported`, `qwen35-0.8b` | — |
| Qwen3.8-27B-UD-Q8_K_XL | `supported`, `qwen35-27b` | — |
| `llama` with SmolLM2 dims except `block_count=999` | refused | `model loading: unsupported configuration` |
| `llama` with SmolLM2 dims but `tokenizer.ggml.pre=qwen35` | refused | `model loading: tokenizer metadata does not match package smollm2` |
| `general.architecture=futurearch` | refused | `model loading: unsupported model architecture` + list of registered architectures |
| `qwen35` with `block_count=999` | refused | `model loading: no validated configuration for architecture qwen35` + list of supported configurations |

Each supported configuration carries its documented limitation string
(`fb-model-limitations$`, non-empty in all three cases). The classification is
keyed on the `(package-id, config-id)` pair from the package's own probe, so
`qwen35` identifies the implementation package and not a blanket support claim —
confirmed by the 0.8B and the 27B sharing package `qwen35-0.8b` while resolving
to different configuration ids.

## 3. Unsupported configurations fail with useful diagnostics

Seven failure classes were exercised through `fb-load-check`, each producing a
distinct, category-naming message:

| Class | Message fragment |
|---|---|
| non-GGUF magic | `invalid magic` |
| unknown architecture | `unsupported model architecture` |
| unvalidated configuration | `unsupported configuration` |
| tokenizer mismatch | `tokenizer metadata does not match` |
| missing file | `file not found or unreadable` |
| whitespace-only path | `empty model path` |
| `~user/x` form | `unsupported '~' form (only '~' and '~/path' expand; …)` |

Path handling was verified for absolute paths, repository-relative paths,
`~`-expansion (driver-provided `HOME`), and paths containing spaces.

## 4. Existing models are preserved when replacement pre-flight fails

**Verified with state invariants, not only with `fb-loaded?`.** With SmolLM2
loaded, the live GGUF state was snapshotted and re-compared after:

- 40 successful same-package pre-flight cycles;
- 40 refused cross-package pre-flight cycles (real Qwen3.5-0.8B file);
- all seven failure classes above.

`brain-map-addr`, `brain-map-size`, `brain-fd`, `g-kv-tab`, `g-t-tab`,
`g-nkv`, `g-ntensors`, `g-base` and `g-size` were **bit-identical** after every
stage (`same=yes`). `fb-loaded?` stayed true, `fb-model-config$` stayed
`smollm2-135m`, `fb-support-class$` stayed `supported`, and the post-failure
logit vector was byte-identical to the pre-failure baseline.

The preservation mechanism is correct by construction: `(fb-load-check)` maps
the candidate read-only into its own region, saves the live GGUF pointers with
`ml-save-live`, zeroes `g-kv-tab`/`g-t-tab` so the scratch parse owns exactly
its own allocations, and restores the live pointers with `ml-restore-live` on
every exit path (including both `catch` arms).

## 5. Failed initialization leaves a recoverable unloaded state

`fb-load` with `max-seq` 5000 (rejected by `cgen-alloc` after a passing
pre-flight):

```text
fb-loaded?    = 0
brain-open?   = 0
recovery fb-load 2048 -> success, model loaded, generation works
```

This is the *load-failure* case (nothing previously loaded) and it is clean.
The *replacement-failure* case (a model already loaded) is also recoverable at
the loading level, but the engine information surface is not — see finding F1
in `REPORT.md`.

## 6. Scratch mappings, temporary allocations and GGUF inspection resources are released

**Verified.** 140 inspection cycles in one process with a live model
(40 same-package, 40 cross-package, 60 zero-tensor) produced no state drift, no
heap corruption and no change in the live model's output:

- the live GGUF pointers were bit-identical throughout;
- a subsequent `fb-load` succeeded;
- the post-stress logit vector was byte-identical to the pre-stress baseline.

`ml-inspect-done` frees the scratch GGUF tables (`gguf-free-tables`), unmaps the
scratch mapping (`munmap`) and closes the scratch file descriptor on every exit
path, including both `catch` arms.

## 7. The corrected zero-tensor-file double-free is genuinely resolved

**Verified.** A synthetic GGUF with zero tensors (the exact reported class: the
parser leaves `g-t-tab` stale, so the cleanup would free already-freed memory)
was inspected **60 consecutive times** in one process with a live model loaded.
All 60 completed, the live state stayed bit-identical, and a following load and
generation produced byte-identical logits. The fix is present in
`src/model-load.fs`:

```forth
0 g-kv-tab !  0 g-t-tab !
maddr fsize ['] gguf-parse-mapped catch ?dup if …
```

The 010A archive's "verified to 25 cycles" claim is therefore exceeded here
(60 cycles plus 80 further cycles of other classes).

## 8. Model replacement correctly invalidates incompatible neural state

**Verified twice.**

*Same-package replacement with active generation state* (isolated process, no
prior failed loads):

```text
context-used after an 8-token generation on a 44-char prompt = 18
after in-process fb-load replacement                          = 0
fb-cache-valid?                                               = true
post-replacement logits vs fresh baseline                     = byte-identical (0 differing bytes)
```

*Cross-configuration replacement within the package:* the 27B suite replaces
Qwen3.8-27B with Qwen3.5-0.8B in one process and asserts
`config=qwen35-0.8b`, `class=supported` and the 27B identity flag cleared.
Independent run: pass.

## 9. The deprecated experimental loading command delegates to the unified mechanism

**Verified.** `/load-experimental-27b <path>` prints

```text
note: /load-experimental-27b is deprecated; /load loads Qwen3.8-27B directly
```

and then loads through the same mechanism (a SmolLM2 path yields
`config=smollm2-135m`). The CLI help entry reads
`deprecated alias; /load handles Qwen3.8-27B`. `fb-open-experimental-27b` and
`arch-select-experimental-27b` remain as deprecated engine aliases; the 27B
legacy capture in the independent run is byte-identical to the unified capture.

## 10. Tokenizer compatibility is checked

**Verified.** `arch-tokenizer-compatible?` compares `tokenizer.ggml.pre` against
the catalog's `tokenizer_pre` field and runs **before** the configuration probe,
so a mismatched file is refused with a tokenizer diagnostic rather than a
configuration diagnostic. Both a llama-family mismatch (SmolLM2 dims with
`qwen35` pre) and the qwen35 family were exercised.

## 11. Tensor and architecture requirements — partially verified (finding F2)

Architecture identity and metadata dimensions are validated at pre-flight for
all three configurations. Tensor requirements are validated at pre-flight
**only** for the 27B profile, whose probe (`q35m-target-27b-profile?`) checks
tensor shapes, byte sizes, tensor-name prefix counts and tokenizer array
lengths.

A minimal probe — a GGUF with the exact validated SmolLM2-135M metadata and
**zero tensors** — is **accepted** by `fb-load-check`
(`preflight=ACCEPTED_ZERO_TENSOR_FILE`, 60/60 cycles) and then fails during the
swap with `brain: metadata index out of range`. Through the CLI the same file
produces `load failed: brain: metadata index out of range`.

The load still fails closed and leaves a clean unloaded state, so this is a
pre-flight contract and diagnostic-quality defect, not a loading or resource
defect. See `REPORT.md` F2.

## 12. Cross-package limitation (documented, verified, not removed)

A `qwen35` file requested while `smollm2` is selected is refused 40/40 times:

```text
model loading: smollm2 is active; the requested file needs the qwen35-0.8b package
arch: one architecture per process; restart to load a different Brain
```

The loaded model survives with bit-identical state. A selection recorded by a
successful pre-flight is not treated as a loaded model (`ml-package-ok` clears
`arch-sel-set` when `brain-open?` is false), so switching remains possible until
something is actually loaded. The restriction was **not** removed, per scope.

## 13. Residual observation — engine information surface after a failed replacement

Recorded in full as finding F1 in `REPORT.md`. Summary: after a failed
in-process replacement the loading state is clean and recoverable, but
`fb-model-config$`, `fb-model-architecture$`, `fb-model-name$`,
`fb-model-quant$` and `fb-model-limitations$` still describe the previously
loaded model, and `fb-support-class$` aborts the process. Root cause is the
pre-existing `brain-close nip throw` in `(fb-open)` (`forthbrain.fs:319,324`),
introduced in `b50f1b1` (009I.3), combined with `fb-close` clearing only
`ml-class-v` and `ml-bytes-v`. The user-facing CLI is unaffected because
`/info` and `cli-model-info` guard on `fb-loaded?`.
