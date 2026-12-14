# 011D — Binary-Artifact Audit Coverage (011C Gap Closed)

**Purpose:** The 011C report disclosed that "96 large binary or compressed blobs" were excluded from
line-by-line text regex scanning. This document identifies, classifies and structurally inspects
**every** non-text blob in the sanitized public candidate, using safe, bounded, local inspection
only. No archived binary was executed, no archive was extracted to disk, and no scientific artifact
was altered.

---

## 1. Corrected Scope

| Measure | 011C statement | Independently verified |
|---|---|---|
| Blobs over 500 KB | 96 | **96** (agrees) |
| Of those, actually skipped by the text scanner | 96 (implied) | **92** — the other 4 are plain-text `raw-results.csv` files that *were* scanned |
| Total blobs skipped by the text scanner (any size) | not stated | **141** — all binary/compressed blobs in history |

So the true coverage gap was **141 blobs**, not 96. All 141 were inspected here.

---

## 2. Classification of All 141 Non-Text Blobs

| Kind | Count | Purpose | Inspection performed |
|---|---:|---|---|
| gzip (`.gz`, `.bin.gz`, `.csv.gz`, `.f32.gz`, `.hex.gz`, `.out.gz`) | 85 | Compressed numerical captures, logit dumps and benchmark CSVs | Header parse (flags, MTIME, member name, comment); full in-memory decompression; content-type analysis; pattern scan of decompressed bytes |
| PNG | 23 | Branding, favicons, social cards | Full chunk walk; IHDR dimensions; metadata-chunk check |
| Raw binary (`.bin`) | 18 | FP32 logit/state capture buffers | Magic-byte check; ASCII-string extraction; FP32 statistics |
| Raw binary (`.out`) | 13 | A/B run logs containing embedded binary buffers | NUL/printable ratio; ASCII-string extraction; FP32 statistics |
| ICO | 2 | Favicons | Directory parse; embedded image identification |

**No** ZIP, PDF, Office/OLE2, 7z, xz, bzip2, tar, ELF, Mach-O, PE, RIFF or JPEG content exists
anywhere in the repository history.

### 2.1 The 92 large (>500 KB) binary blobs

| Count | Experiment | Kind | Decompressed size | Content verified as |
|---:|---|---|---:|---|
| 48 | `009i5b-strict-parity-kernel-integration` | gzip | 993,280 B | FP32 capture buffers |
| 15 | `009i5a5-execution-policy-state-compatibility` | gzip | 2,017,600 B | FP32 logit dumps (504,400 values each) |
| 8 | `009i5a4-final-contract-verification` | gzip | 993,280 B | FP32 logit dumps |
| 7 | `009i5a3-contract-safety-completion` | gzip | 993,280 B | FP32 capture buffers |
| 7 | `009i5a` (pre-change evidence) | raw `.bin` | — (993,280 B) | FP32 state/logit buffers |
| 4 | `010a-unified-model-loading` | raw `.bin` | — (993,280 B) | FP32 prefill/post buffers |
| 1 | `001a-validation` | gzip | 147,263,669 B | CSV, 527,762 rows, numeric error columns + buffer SHA-256 column |
| 1 | `001a-validation` | gzip | 11,122,299 B | CSV, 40,598 rows, same schema |
| 1 | `002-quantized-dot-product` | gzip | 40,165,618 B | CSV, 314,173 rows, numeric validation columns |

### 2.2 The 4 large text blobs (scanned by 011C; re-verified here)

`experiments/001-dot-product/raw-results.csv`, `002-quantized-dot-product/raw-results.csv`,
`003-matrix-vector/raw-results.csv`, `003a-parallel-gemv/raw-results.csv` — all numeric benchmark
tables.

---

## 3. Inspection Results

### 3.1 Compressed archives

- **Member names:** 63 of 85 gzip blobs carry an original member name. **Every** member name is a
  bare base filename (for example a capture or CSV filename). **0** contain a path separator,
  **0** contain an account name, and **0** carry a gzip comment.
- **Timestamps:** gzip `MTIME` fields record capture times. These are consistent with the commit
  timestamps and file names already published; they add no personal information.
- **Decompression:** all 85 decompressed successfully in memory (largest 147 MB). Decompressed
  content was scanned for email addresses, developer paths, local hostnames, credentials, and the
  private-archive denylist — **0** matches.

### 3.2 Numerical captures

- `.bin` and decompressed `.bin.gz`/`.f32.gz` payloads are FP32 arrays: sizes are exact multiples of
  4 bytes and sampled values fall in plausible logit ranges (for example `min -15.0`, `max 22.9` for
  a 993,280-byte 0.8B capture), with **0** non-finite values in the sampled windows.
- The 13 `ab-*.out` A/B logs are mixed text/binary (15–33 % printable); their embedded ASCII is
  Gforth compiler warnings referencing **repository-relative** paths only.
- The three large CSVs contain the expected column schemas (error metrics, buffer SHA-256 digests)
  and numeric rows only.

### 3.3 Images

- All **23** PNGs contain only structural chunks (`IHDR`, `IDAT`, `IEND`, and standard colour
  chunks). **0** `tEXt`, `zTXt`, `iTXt`, `tIME`, `eXIf` or other metadata chunks were found —
  including the owner-supplied `assets/branding/concepts/forthbrain-colon-definition.png`, which the
  011C audit excluded from its PNG assertions.
- Both `.ico` files contain three embedded 32-bpp images (16/32/48 px) and no metadata.

### 3.4 Unexpected content

**None.** No personal documents, credentials, private conversations, unrelated archives, executables
or third-party media were found in any binary blob.

---

## 4. Provenance and Residual Uncertainty

- All 141 binary blobs are **byte-identical** to their private-archive originals (the sanitization
  pipeline modified zero binary blobs), so their provenance is the project's own experiment
  captures and generated branding assets.
- **Residual uncertainty:** opaque numeric payloads cannot be proven free of every conceivable
  encoding of personal information. What is established is that their structure, sizes, value
  ranges, embedded strings, and metadata are all consistent with the documented scientific
  captures, and that no known private literal or credential pattern occurs in them.
