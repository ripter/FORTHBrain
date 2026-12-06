# Kernel contract and dispatch review

## Bindings and registration

The portable scalar and pinned GGML selectors publish op actions that match the words they install. The incumbent native activation selects the advertised `fused2` GEMVs and native GEMMs for Q8_0, BF16, and FP16. With eight workers the active op actions are pool wrappers; their GEMV slots are `gemv-q8_0-q8_0-forth-fused2`, `gemv-bf16-f32-forth-fused2`, and `gemv-f16-f32-forth-fused2`. The corresponding GEMMs use `gemm-*-raw` for worker slices and `gemm-*-forth-neon` for inline calls. FP16 production uses `fused2` despite the selector in its independently loadable native module.

The positive path is real: a registered alternative Q8_0 op pair forwarding to the incumbent kernels retained B=8 and its replacement matmul ran 93 times. An unknown op, a mismatched independently bound op, and replacement BF16 preparation each fell back to B=1 with `custom-op`. Restoring the incumbent returned to B=8. The BF16 alternative also passed eligibility on 0.8B; the model did not call its BF16 matmul, so the actual-invocation claim rests on Q8_0 and the independent BF16 dispatch fixture.

### Where the gate fails open

- [`contract-pair-eligible?`](../../src/kernel-contract.fs#L176) compares top-level op tokens. Apple publication supplies pooled **wrappers** as GEMV tokens, and the wrappers take their actual numerical implementation from separate mutable `pool-*-kernel` cells ([BF16 example](../../src/bf16-native.fs#L21)). Replacing a pooled Q8_0 or BF16 incumbent slot with its rowloop sibling leaves B=8 and `none`. The previous gate inspected these slots. No registration call is necessary for this bypass.
- The gate accepts either `gemm-single-xt` or `op-mm-xt`, even when the record declares a pooled op. Independently installing the inline concrete BF16 token as the top-level op still admits batching and bypasses raw selection and wrapper checks. In contrast, replacing the registered op with a different wrapper does trigger fallback.
- `contract-publish-tokens` and the convenience publishers accept arbitrary token combinations plus a single caller-supplied tier. A known Q8_0 rowloop GEMV paired with incumbent fused2 GEMM passed at B=8 when published as `FUSED2`. R002.C measures those GEMV trees differing even though both accumulate in binary32. Matching a diagnostic name alone did not pass: the same tier set to `ALT-ROWLOOP` was refused without the explicit profile. The flaw is the unchecked assertion about the **pair**, independent of name spoofing.

### Lifecycle and portable isolation

One in-place record per family serves as both registration and active dispatch configuration. Publication can update tokens and properties separately, without a quiescence check or a validated activation boundary. Under the documented single-controller model, ordinary calls serialize, but there is no check against publication during generation or from a callback. The Apple GEMM module writes raw/single fields on load, before selection; the probe observed the active portable BF16 record temporarily describing a native single GEMM while the portable op actions remained active. Explicit native single, native pooled and portable selections were eligible, and reselecting portable restored the record. A fresh portable process exercised batching without any Apple GEMM words loaded.

The backend checks the old `pool-*-gemm-kernel` slots just after assigning them ([backend](../../backends/apple-arm64/backend.fs#L130)). GEMM dispatch now ignores these slots, so the assertion neither verifies the live raw binding nor catches later changes. The names publisher also aliases the second cell of the first string with `name-u`, and writes the second string length into `abi-class` (observed value 15 for `matmul-bf16-f32`). This affects metadata rather than gate results. The record's **inline** word takes six arguments and implies `ldy=M`; the raw word takes seven arguments. This executable convention differs from the introductory record sketch in R002.C; it must be explicit at validation time.

## Actual GEMM execution

[`pool.fs`](probes/pool.fs) exercises all three wrappers, B=2, K=32 and a live three-worker pool. At M=64 exactly one inline call wrote every output cell. At M=67 exactly three raw slices wrote distinct row/token sentinels, using the full `ldy=67`, a shared input base, and matching weight/output offsets for each slice. Canary words on both sides of the output stayed intact. Restoring both selected kernel tokens yielded exact outputs against serial portable for the exact-integer fixture in both regimes.

The wrapper validates dimensions and Q8_0's 32-element block geometry. With the pool active it acquires ownership before publishing worker job fields. Inline errors (`-9421`) and a worker-only exception (`-9422`) reached the caller with the same codes; the pool was released, error drained, prior slice action restored, and an exact retry completed. A nested GEMM call was rejected while an outer job owned the pool and did not overwrite the outer job fields. The dispatch-local raw cell retains the last job's token; every new acquired job overwrites it. It is not a selection slot. With no active pool, the wrapper uses the inline token for any M.

The archived BF16 A3/A4 sentinel does prove invocation by writing different bytes, but its raw sentinel fills a complete output extent **from each slice's offset**. Its oversized fixture hides writes past the logical output and workers write overlapping ranges. It would not catch broken `ldy` or a missing slice. The independent probe avoids overlapping writes and asserts the entire output and call count.

## Shape, worker and numerical restrictions

| Restriction | Observed enforcement and gap |
|---|---|
| M parity | Pooled B=2 refused M=7 before invoking a kernel and allowed M=8. At globally even M=68, `partition-uniform` sent two odd slices to the same restrictive raw token. At B=1, odd M executed through GEMV before the check. |
| W alignment | A base address offset by two bytes was refused and output remained untouched. An aligned Q8_0 base at M=67 produced one misaligned worker W pointer; checking only the base does not establish row/slice alignment. |
| K restriction | K below `min-k` was refused. K=288 (nine Q8 blocks) passed `min-k=256`; the required multiple of eight blocks cannot be expressed as a minimum. |
| B cap | The pooled wrapper refused B above the cap. It does not protect the independently replaceable direct op path that the gate accepts. |
| Pool safety and worker invariance | Either false flag makes model batching fall back. Direct pooled GEMM still invoked all three worker slices with both flags false. B=1 leaves for pooled GEMV before checks, and a wrapper-level fallback alone cannot ensure the selected GEMV is safe to pool. |
| Tier and profile | Experimental failed the production gate even with a profile active. The rowloop-labelled case was eligible only under a named profile. `ALT-BINARY64` eligibility does not itself implement the explicit production selection required for future candidates; equal accumulator width is not parity. |

There is also an incumbent compatibility bug in the checker: [`ma 0<> W ma mod … and`](../../src/kernel-contract.fs#L216) executes `mod` even when alignment is zero. The compiled probe returned `0` on the production `gforth-fast`, but threw `-10` (division by zero) on checked `gforth 1.0.2` on the same host. This is a defect even with every production record permissive. The old pooled wrappers did not perform that division.

See [production observations](production-path-verification.json), [full pool probe output](evidence/pool.log), and [lifecycle output](evidence/lifecycle.log).
