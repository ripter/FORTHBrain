# R001.R — Focused independent verification

**Disposition B — Ready after specific bounded corrections.** The 48 representative block outputs and the complete 27B position-zero result hold. A fresh backend-disabled run matched all 64 layer outputs, final hidden and full vocabulary logits. Existing defaults matched the engineering baseline on a three-token 0.8B check in both portable and native modes, and the ordinary 27B guard still rejected the target. The opt-in profile needs a more precise numerical and buffer contract, and the integration summary needs to correct several findings that exceed or contradict the saved evidence.

## Repository and scope

- Worktree: `/Users/<user>/dev/FORTHBrain-r001`, branch `research/numerical-fidelity-r001`. Verification began with a clean Git status.
- Engineering baseline and merge base: `b5e57b5c5318a06d4f6043dc75f5ee3031042860`.
- Actual R001 HEAD and R001.R starting commit: `793675d0d15691ca2d85f837804c58fda901c9bb`. The supplied `793675d0d15691ca2d85f5837804c58fda901c9bb` does not resolve.
- Verification model: OpenAI GPT-6.2 Sol (`openai/gpt-6.2-sol`). Runtime: Apple arm64, Gforth 1.0.2, Python 3.14.8. No delegated work.
- Only this verification directory is added. The resulting commit hash is reported with the handoff. This review used committed scripts and results, local saved buffers and a small set of fresh executions; it did not repeat broad discovery or the full research matrix.

## Focused verification performed

| Check | Independent result |
|---|---|
| R001 operation contracts and the historical skipped regression | `python3 -m unittest -v tests.test_qwen_full_attention_009e.TestQwenFullAttention009E.test_11_q8_gemv_matches_pinned_ggml tests.test_r001_2_deltanet_contracts`: **5 passed**, no skips, 14.900 s. The contracts include reset/replay and hooks, DeltaNet at aligned/unaligned sizes (tolerances), exact RMSNorm/SwiGLU on a 256-element fixture, and 1,024 exact FP16 projection outputs on the 0.8B capture. |
| Public 27B guard | `tests.test_009hr1_remediation.Test009HR1Forth.test_04_27b_guard_remains_enabled` passed. The ordinary Forth guard fixture returned `GUARD_EXC=-2081 SELECTED=none` in portable and native-enabled processes. Explicit selection of the research profile before `arch-select` still returned `-2081`, with no selected architecture. |
| Default arithmetic and new stack contracts | Compared fresh engineering-baseline and R001 0.8B hidden/logit bytes at tokens `[760, 3841, 13477]` from position zero. Zero differing bytes in forced-portable and same-binding Apple ARM64 native runs. An initial native comparison used unequal bindings in a noncanonical temporary path; canonical paths and identical observed bindings fixed the comparison. A separate Gforth smoke check of both sets of deferred numerical words preserved data/FP stack depths, including aliased SwiGLU and the FP16 dot's one FP result. A disjoint-only replacement bound to `op-silu-mul` intentionally threw on the alias during a real 0.8B model step; model state became invalid. |
| Representative 27B blocks | Independently compared fixed-size saved byte slices in `build/r001_2/eval_D_full_reference_compatible_l*.f32` with the corresponding `l_out-*` tensors in the engineering capture `build/009i2a/cap/t0`–`t7`: **8/8 each** at layers 0, 3, 30, 31, 62, 63. All **24/24** saved recurrent convolution-SiLU outputs matched; state maxima were `0`, `1.49e-8`, `5.96e-8`. These are isolated blocks fed captured preceding-layer inputs. |
| Complete 27B, token `760`, position zero | R001's saved final hidden (5,120 FP32 values) and logits (248,320) matched both reference captures. The saved 64-layer diagnostic file matches only layers 0–10, consistent with the pre-sigmoid-fix trace. The **fresh** run used only `q35m-use-reference-compatible` and the explicitly validated internal target path, with `FORTHBRAIN_PORTABLE_CORE=1`, `FORTHBRAIN_LIBDIR` unset and no native overrides. **64/64 layer outputs, all hidden and all logits byte-identical** to `build/r001_5/ref64_t0/t0`; 52.475 s wall clock. Frozen Gate E's position-zero numerical limits and the prospective TV budget pass (zero error and TV). |
| F03, 0.8B | Independently rescored both saved 19×248,320 logit files. Pure R001.4 Forth: only position 0 byte-identical; max abs `0.510578`, row-relative `0.0222183`, min cosine `0.999240`, top-1 `19/19`, top-5 set `18/19`. Position 10 breaches absolute **and** cosine limits; position 12 fails top-5. The saved pure position-zero layer trace has **24/24** exact block outputs. The host diagnostic: positions 0–9 byte-identical, max abs `0.267338`, row-relative `0.0111076`, min cosine `0.999814`, top-1 and top-5 set `19/19`. Only the saved diagnostic passes all thresholds. |
| F03, final R001 HEAD | A fresh run of just the pure profile took 59.052 s and still failed: only position 0 byte-identical; max abs `0.537522`, row-relative `0.0228072`, min cosine `0.999216`, top-1 and top-5 set `19/19`. Absolute failures at 6, 9, 10 and cosine failures at 6, 10 give **16/19** positions passing jointly. This run used the final profile, which includes the later attention sigmoid-multiply selection, and does not reproduce the saved R001.4 pure output. |
| Local numerical probes | Recomputed both trigger scales with exact rational dot products and 90-digit Decimal, independently of the archived oracle implementation; recomputed both reported host `expf` discrepancies by distances to neighboring floats. Three microprobes against the saved CPU library found two FP32 FMA double-rounding counterexamples and a scalar SwiGLU tail mismatch. See [claim verification](claim-verification.md) for inputs and bit patterns. |
| Behavior | Rechecked all saved generated token arrays, objective checks, and the reference margins at the two first divergent generation steps. No generation rerun. |

## Regression accounting and archive integrity

`build/r001-broad-unittest-clean.log` contains **217 attempted: 216 passed, one skipped, zero failures/errors** in 1,435.775 s. The sole skip was `test_11_q8_gemv_matches_pinned_ggml` when the driver was missing. R001 subsequently reports it passing with the driver built; the independent targeted run used that existing driver and passed it again. Thus the full set has passing evidence across runs, and the single broad run did not pass 217 tests. A separate earlier saved discovery log records 139 attempted, with 125 passes, 4 failures, 18 errors, and 2 skips (including missing fixtures); it is not the final broad result.

Verified all **788** baseline experiment files against the working tree, with zero differences, and reproduced R001's SHA-256 of the path-sorted `sha256sum` manifest: `0199ef99e2d6ffc66620bb6354725c0acd94e3fb2fee12aec480ac04cb1944b0`. The verification adds files alongside the existing **821** experiment files at R001 HEAD without modifying them. Main was at the engineering baseline with no tracked changes and two pre-existing untracked files: `tests/qwen27b-exec-009i2b.fs` (`14538532d98d0bccbf5ddc957b3b8dfca0fce7b03936aecf410cb96117645005`) and `tests/qwen27b-generate-009i2b.fs` (`4f91d6a682983a5c56a026b1bdca9576d96b332677395470504cc6a1abe2fde1`). Main's historical status is supported by the R001 investigation log; this review brackets its own access with Git status and hashes of both drafts.

Raw numerical captures and the broad log are local build artifacts, not Git-tracked deliverables. Reference build scripts pin `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3`; the local source is an extracted tree, not a Git checkout. This review used the existing CPU build and recorded the checksums below; it did not rebuild that reference from upstream.

| Saved artifact | SHA-256 |
|---|---|
| `build/r001_5/ref64_t0/t0/result_norm.bin` | `d6aa798f126f870976cecc9e9aeb6d548e5753cd34becdd0910b40603ad97b31` |
| `build/r001_5/ref64_t0/t0/result_output.bin` | `4c9707b1bb7649300b02020d40644781b19ef4dd51930f7658aa169f4650a30e` |
| Engineering `build/scratch-009h/discrepancy/llama_cap19/result_output.bin` | `096d05327a18a41fa4ed6b8eef14748118fa24bda0088c6a01128671ec98636e` |
| `build/r001-broad-unittest-clean.log` | `809a5f7b4011a59e0072c98b233c9ace5a0bd6b85f175be04bbf5de5dc45a79c` |
| `build/pinned-llama-build/bin/libggml-cpu.1.0.0.dylib` | `d4a4d407b9e2e8c62378bb8899fad46eef6e0e115b6c9ea079876d1263a09006` |

See [claim verification](claim-verification.md) for qualifications and [integration readiness](integration-readiness.md) for the bounded corrections.
