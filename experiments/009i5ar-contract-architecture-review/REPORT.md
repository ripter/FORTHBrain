# 009I.5A.R — Independent contract architecture verification

**C — Hold Step 2.** The incumbent output reproduced byte-for-byte, and the new pooled GEMM dispatcher invokes the selected kernels correctly. The architecture still admits incompatible execution bindings and can reuse neural state after a numerical kernel change.

| Finding | Independent result |
|---|---|
| Stale recurrent and attention state | Replacing only the selected raw Q8_0 GEMM left the cache valid, accepted the old pending token, and reused an eight-token prefix. The replacement ran 744 times in the suffix; its reused logits differed from a fresh replay under that same binding in **888,804 of 993,280 bytes**. Changing the numerical profile value also failed to invalidate. |
| Binding and contract bypasses | Changing the actual pooled GEMV behind unchanged wrappers still gave B=8. A known mixed Q8_0 rowloop/fused2 pair declared `FUSED2` also gave B=8. The gate accepts the inline GEMM word in place of its registered pooled wrapper. |
| Dispatch restrictions | Whole-matrix checks missed odd and misaligned worker slices, B=1 bypassed the restrictive record, and direct dispatch ran a record marked unsafe and worker-dependent. Permissive alignment throws `-10` on checked Gforth, although production `gforth-fast` passed. |
| Positive path | Incumbent and an equivalent registered Q8_0 pair both executed at B=8; the alternative matmul ran 93 times and yielded identical logits. Unknown operations, a mismatched top-level pair, and replaced activation preparation gave B=1/`custom-op`. Restoring the incumbent returned B=8/`none`. |
| GEMM worker/inline dispatch | Q8_0, BF16 and FP16 wrote complete, stride-sensitive sentinel outputs in both regimes without touching guards. Exception identity, ownership, nested rejection, worker drain and exact retry all passed. |

## Numerical and runtime results

- **Incumbent:** 0 differing bytes across all **7,946,240** newly reproduced and archived pre-change logit bytes. The eight vectors cover both models, both prompts, and prefill/final generation through `fb-generate-tokens`. All manifest and reported post digests matched. The reference archive lacks original per-run binding traces and post binaries; this review records live bindings and independently recaptured both starting 0.8B prompt cases. Both input model SHA-256 digests matched the original verifier's listed digests.
- **Decode coverage:** Greedy 27B long32 sampled EOG before a decode forward; its two 993,280-byte archived vectors are identical for that reason. The additional fixed-token trial at 27B long32 committed a real decode step at both revisions and matched byte-for-byte. 27B w2 committed seven decode steps and matched the archive.
- **Independent reference:** Fresh serial portable 0.8B (B=1, one worker) was compared over every logit. Portable B=8 matched it exactly and remained byte-identical before/after. Native and serial portable are different numerical modes: prefill/decode RMSE was 0.05671/0.05382 and maximum absolute difference 0.30622/0.30436 on the same token history. Those differences are descriptive; the architecture gate remains byte identity within the same mode. An active layer intervention remained sequential and matched the starting implementation byte-for-byte.
- **Performance:** Controlled warm ABBA, 0.8B w2, native, eight workers. Effective B=8 throughout. Paired prefill differences were −1.65% and −1.22%; decode was +0.13% and +0.33%. This bounded sample gives no evidence of material model overhead. The tiny BF16 inline benchmark added about 15 ns/call (~19%); M=96 worker timings varied from −0.43% to +7.75% across the pairs. These are sanity checks, not a hardware campaign.
- **Regression:** Archived final broad run is **276/276**, zero failures, errors or skips; the original first attempt's lone failure remains recorded. No broad rerun. The independent probes and five focused existing scripts completed; the intentional adverse cases above are architectural failures. The pool flake's pre-existing weight fixture writes beyond its allocation, and the same assertion from an older R002 run failed before this implementation. Four original and two allocation-corrected focused runs passed. The exact causal chain of the archived failure is unresolved; it is not an independent Step 2 blocker.
- **Acceptance:** The pinned spec has **33** enumerated tests rather than 31. All are classified: 19 passed, 8 failed, 6 deferred. See [all dispositions](acceptance-test-dispositions.md).

## Reproduction and evidence

From the canonical checkout with Gforth 1.0.2 arm64 and the existing local native libraries/models:

```sh
export PYTHONDONTWRITEBYTECODE=1
review=experiments/009i5ar-contract-architecture-review/probes
python3 "$review/run_model.py" timing
python3 "$review/run_model.py" capture
python3 "$review/run_model.py" force-step
python3 "$review/run_focused.py"
openssl dgst -sha256 \
  "$HOME/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" \
  "$HOME/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf" \
  > build/tmp/009i5ar/logs/model-sha256.log
python3 "$review/summarize.py"
python3 "$review/verify_archives.py"
```

The timing runner uses an isolated source snapshot of `b7306a1` and byte-identical copies of local Forth-authored libraries. It does not create a Git worktree. The evidence archive keeps the complete numeric observations, commands and probes, text logs (trailing spaces trimmed), initial probe-driver failures and corrected reruns, and SHA-256 hashes of each full independent output. Generated model vectors and temporary snapshot libraries can be regenerated and were not committed.

## Workspace and history

- Review started at `cb98303283b3ebd68d2effd89e035be385acdd53` on canonical `main`. Implementation start `b7306a1ed8b55ca5b3c46dd99f9ad08db29a638d`; reviewed implementation `79f5347` and evidence commit `cb98303`. The review commit contains this archive only.
- Model: OpenAI GPT-6.2 Sol (`openai/gpt-6.2-sol`). Eligible under `AGENTS.md`; no Claude/Anthropic model, subagent, or local advisor used. Host: Apple M3 Max (12P+4E, 128 GiB), macOS 27.2.1, Gforth 1.0.2 arm64.
- Review duration: approximately 16 minutes wall clock.
- [Integrity verification](archive-integrity.json): 1,363 historical files at review start (including all 1,341 from implementation start), production paths, and both byte-identical untracked recovery drafts verified. The read-only R002 checkout remains active and clean at `0fc033800f7dcf74cbbf6a8e943dd3211779e384`; 1,747 tracked files verified against Git bytes. No review worktree to retire. No push.

See [kernel and dispatch findings](kernel-contract-review.md), [persistent-state findings](persistent-state-review.md), and the [bounded corrections required before Step 2](r002-integration-readiness.md).
