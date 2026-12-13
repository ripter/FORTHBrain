# FORTHBrain — 009I.6: Native Elementwise, Normalization and CPU Prefill Optimization

**Repository:** `/Users/<user>/dev/FORTHBrain` (`main`)
**Starting HEAD:** `ebe086460fedbf6401bc7d0d5b8c637214652c99`
**Milestone commits:**
- Milestone 1 (GEMM validation correction + `AGENTS.md` evidence rule): `4d4fe646720cfee353bd898fd67c78955c2e10ce`
- Milestone 2 (Bounded prefill residual profiling + operation inventory): `61aa84858baff6be5a4438f90bba6293e34200e1`
- Milestone 3/4 (Native ARM64 elementwise kernels, opt-in selection, complete-logit & state validation): `6b75dfbe5e9b3b91a8fc4659c9965b7ef8ba5c35`
- Final commit (Clean-host benchmarks, CPU closure assessment, durable tests, 39/39 focused & 364/364 broad regression, archive integrity, and `REPORT.md`): recorded cleanly on `main` (see `git log -1`).

**Model used:** Gemini 4 Neon High
**Wall-clock duration:** `89,640 s` (`24h 54m 00s` total wall-clock span across `2026-12-12` to `2026-12-13`, including overnight pause while host contention cleared; active engineering/execution ~2h 17m across both sessions).

---

## 1. Executive Summary

Assignment 009I.6 resolved the remaining non-GEMM, non-SSM portable elementwise and normalization bottlenecks identified by bounded prefill residual profiling, preserved bit-exact numerical equivalence (`0` differing bytes across every tested kernel, complete-model logit buffer, and server output), and established an authoritative CPU optimization closure baseline ahead of R003 Apple Metal GPU research:

- **GEMM Validation Harness Corrected**: Audited `009i5c-numerical-probe.fs` (preserved byte-for-byte in its historical archive), corrected `tests/r002-gemm-contract-009i5c.fs`, and delivered `probes/009i6-gemm-validation-probe.fs` with **independent** 6-buffer (`W`/`X`/`Y` pre/post) guard tracking, stack-balance checks, and 7/7 negative fault-injection self-tests (`7,628` passing numerical cases; `0` guard/stack failures; `7/7` `TEST_INJECT=1..7` faults caught with `rc=1`).
- **Residual Prefill Accounted (`99.86–99.89%`)**: `probes/009i6-prefill-profile.fs` reconciled the previously unmeasured residual down to `<0.2%` unaccounted time. Contrary to guesses about thread-pool scheduling (`POOL_SYNC` = `0.695–0.855 us/call` clean), **portable elementwise + normalization consumed `33.51%` (`347.2 ms`) of Qwen3.5-0.8B prefill and `25.47%` (`129,904 us`) of the modeled Qwen3.8-27B `L=100, B=8` batch**, because earlier 009I.5C.R estimates omitted `silu_gdn`, `rmsnorm_ssm`, `rmsnorm_qk`, and `sigmoid_mul`.
- **Four Forth-Authored ARM64 NEON Kernels Integrated (Opt-In)**:
  1. `rms-norm-f32-forth-neon` (`op-rmsnorm`) — exact left-to-right Pass 1 binary64 accumulation + Pass 2 single-rounding; `5.57–5.81×` faster (`n=128..5120`).
  2. `silu-mul-f32-forth-neon` / `pool-silu-mul` (`op-silu-mul`, `ELEM-EXP-POOL-MIN = 2048`) + contiguous `B * ff` FFN batching — `2.48–16.63×` faster (`7.88×` at 27B `B*ff=139,264`).
  3. `sigmoid-mul-f32-forth-neon` / `pool-sigmoid-mul` (`op-sigmoid-mul`) — `3.38–4.99×` faster (`n=2048..6144`).
  4. `vec-add-f32-forth-neon` (`op-vec-add`, new `Defer` replacing hardcoded `vec-add-f32`) + contiguous `B * d` batching — `23.04–24.02×` faster (`92.4–96.4 GB/s` DRAM bandwidth).
- **Clean-Host End-to-End Prefill & Server Speedups (0-Byte Logit Parity)**:
  - **Qwen3.5-0.8B (`card_184`, `B=8, nw=8`)**: Elementwise+norm category dropped **`6.31×`** from `347.2 ms (33.51%)` to `55.0 ms (7.90%)`. Complete prefill improved **`1.469×`** (`1,029.1 -> 700.5 ms`, `179.8 -> 264.1 tok/s`) with `--elem native`, and **`1.553×`** (`662.5 ms`, `279.3 tok/s`) with `--gemm r002 --elem native`; decode improved **`1.118–1.158×`** (`71.4 -> 79.8–82.7 tok/s`).
  - **Qwen3.5-0.8B (`long_328`, `B=8, nw=8`)**: Prefill improved **`1.430×`** (`1,894.1 -> 1,324.9 ms`) and **`1.495×`** (`1,266.9 ms` w/ `--gemm r002`).
  - **Standalone HTTP Server (`qwen35-0.8b`, Sera Voss card, `B=8, nw=8`)**: Turn 1 initial prompt prefill improved **`1.483×`** (`985.2 -> 664.3 ms`) / **`1.564×`** (`630.0 ms` w/ `--gemm r002`); Turn 2 incremental reuse (`reused=193`, `new=31`, `replayed=False`) improved **`1.406×`** / **`1.476×`**.
  - **Modeled Qwen3.8-27B (`L=100, B=8, nw=10` measured kernels + baseline GEMM budget)**: Elementwise+norm drops **`10.57×`** (`129,904 us -> 12,288 us`, `25.47% -> 3.13%`), projecting **`1.30×`** (`elem_native`) to **`~1.36×`** (`r002+elem_native`) batch prefill improvement.
- **CPU Optimization Closure Recommendation**: **Close the CPU optimization cycle now and proceed to R003 Apple Metal.** With `~79%` of modeled 27B `L=100` prefill now in batched GEMM (`Q8_0` `63%` + `BF16` `~16–21%`) and attention scaling super-linearly with context (`~21%` at `L=500`), remaining portable scalar code (`q35r-l2`+split) is only `~1.8%` of 27B prefill (`<=1.02×` Amdahl bound).

---

## 2. Deliverable Inventory (`experiments/009i6-native-elementwise/`)

All 17 required artifacts are present and verified:
1. [REPORT.md](file:///Users/<user>/dev/FORTHBrain/experiments/009i6-native-elementwise/REPORT.md)
2. [gemm-validation-correction.md](file:///Users/<user>/dev/FORTHBrain/experiments/009i6-native-elementwise/gemm-validation-correction.md)
3. [corrected-gemm-validation-results.json](file:///Users/<user>/dev/FORTHBrain/experiments/009i6-native-elementwise/corrected-gemm-validation-results.json)
4. [prefill-residual-profile.json](file:///Users/<user>/dev/FORTHBrain/experiments/009i6-native-elementwise/prefill-residual-profile.json)
5. [operation-inventory.md](file:///Users/<user>/dev/FORTHBrain/experiments/009i6-native-elementwise/operation-inventory.md)
6. [candidate-dispositions.md](file:///Users/<user>/dev/FORTHBrain/experiments/009i6-native-elementwise/candidate-dispositions.md)
7. [numerical-contract-validation.json](file:///Users/<user>/dev/FORTHBrain/experiments/009i6-native-elementwise/numerical-contract-validation.json)
8. [production-dispatch-validation.json](file:///Users/<user>/dev/FORTHBrain/experiments/009i6-native-elementwise/production-dispatch-validation.json)
9. [operation-performance-results.json](file:///Users/<user>/dev/FORTHBrain/experiments/009i6-native-elementwise/operation-performance-results.json)
10. [complete-model-performance-results.json](file:///Users/<user>/dev/FORTHBrain/experiments/009i6-native-elementwise/complete-model-performance-results.json)
11. [server-performance-results.json](file:///Users/<user>/dev/FORTHBrain/experiments/009i6-native-elementwise/server-performance-results.json)
12. [persistent-state-validation.json](file:///Users/<user>/dev/FORTHBrain/experiments/009i6-native-elementwise/persistent-state-validation.json)
13. [execution-selection.md](file:///Users/<user>/dev/FORTHBrain/experiments/009i6-native-elementwise/execution-selection.md)
14. [cpu-optimization-closure.md](file:///Users/<user>/dev/FORTHBrain/experiments/009i6-native-elementwise/cpu-optimization-closure.md)
15. [focused-regression-results.json](file:///Users/<user>/dev/FORTHBrain/experiments/009i6-native-elementwise/focused-regression-results.json)
16. [broad-regression-results.json](file:///Users/<user>/dev/FORTHBrain/experiments/009i6-native-elementwise/broad-regression-results.json)
17. [archive-integrity.json](file:///Users/<user>/dev/FORTHBrain/experiments/009i6-native-elementwise/archive-integrity.json)

---

## 3. Numerical Equivalence & Production Validation

- **Operation-level numerical contracts** ([`numerical-contract-validation.json`](file:///Users/<user>/dev/FORTHBrain/experiments/009i6-native-elementwise/numerical-contract-validation.json)):
  - **598/598** Forth cases across `n in {-1..139264}`, unaligned `+4/+8/+12` offsets, in-place (`dst==a`, `dst==b`, `dst==a==b`), partial overlap (`dst=a+4`), `+-0.0`, subnormals, `+-88.7`, `+-100`, `+-709.78`, `+-1e20`, `+-1e38`, `+-Inf`, `qNaN`, `nw in {1,4,8,10}`: **`0` differing bytes**, `0` guard violations across 6 independent 64-byte `$A5` canaries, `0` stack leaks.
  - **Adversarial RMSNorm control**: `f32acc` negative control diverged on **512** bytes (`1e20^2` overflow) and `f32pass2` control diverged on **61** bytes; `rms-norm-f32-forth-neon` had **`0` differing bytes**.
  - **7/7** negative fault-injection runs (`TEST_INJECT=1..7`) exited `rc=1` catching every guard (`A_pre`, `A_post`, `B_pre`, `B_post`, `DST_pre`, `DST_post`) and 1-ULP output corruption.
  - **2,053/2,053** elements per op matched an independent Python IEEE-754 binary64/libm reference (`probes/009i6_independent_ref.py`) with `0` `uint32` bit mismatches.
- **Production invocation & complete-logit parity** ([`production-dispatch-validation.json`](file:///Users/<user>/dev/FORTHBrain/experiments/009i6-native-elementwise/production-dispatch-validation.json), [`persistent-state-validation.json`](file:///Users/<user>/dev/FORTHBrain/experiments/009i6-native-elementwise/persistent-state-validation.json)):
  - **Qwen3.5-0.8B** (`p16 + 2 decode steps`, `nw=8, B=8`): `DISPATCH_COUNTS rmsnorm=6734 silu_mul=378 sigmoid_mul=102 vec_add=144`. **33/33** complete-logit cases (`993,280` bytes each) had **`bytes_differ=0`** across `{elem_native, r002+elem, strict+r002+elem}`, `nw in {1, 8, 10}`, `B in {1, 2, 4, 8, 16}`, partial final batch (`44` tokens), `portable.p15` fallback, incremental reuse, committed continuation, edited-history replay, `inc<->elem` signature invalidation, custom-op fallback (`ARCH-BATCH-FB-CUSTOM-OP`), and 010C.2.R dynamic-context (`cap=4096`) dirty-slot reset (`15*24584` and `250*24584` bytes cleared with zero tail corruption).
  - **SmolLM2-135M** (`nw=1, 4`): `SMOLLM2_DISPATCH_COUNTS rmsnorm=782 silu_mul=390 vec_add=780`; **5/5** complete-logit cases `bytes_differ=0` + `kv-sig-matches?` invalidation verified on `forthbrain-elem-on`/`off` + `fb-use-portable` parity.
  - Also fixed a latent loader interaction in `tools/server/api.fs` (`api-apply-strict` now ensures `fb-use-native` is loaded before checking `forthbrain-elem-on` when `--backend auto` left SmolLM2 unbound).

---

## 4. Recommended Execution Settings & Startup Commands

`incumbent` remains the default for elementwise and normalization until explicitly opted into via `/elem native` (CLI), `--elem native` or `FORTHBRAIN_ELEM=native` (server), or `forthbrain-elem-on` (Forth).

**Copy-ready Qwen3.8-27B standalone server startup (recommended opt-in `--gemm r002 --elem native`):**
```sh
./tools/server/run-server.sh \
  --model /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf \
  --workers 10 \
  --batch 8 \
  --context 4096 \
  --gemm r002 \
  --elem native \
  --thinking off \
  --preserve on \
  --port 8081
```

**Copy-ready Qwen3.5-0.8B standalone server startup:**
```sh
./tools/server/run-server.sh \
  --model qwen35-0.8b \
  --workers 8 \
  --batch 8 \
  --context 4096 \
  --gemm r002 \
  --elem native \
  --thinking off \
  --preserve on \
  --port 8081
```

**Interactive CLI selection (`gforth-fast cli.fs`):**
```text
/load qwen35-0.8b
/workers 8
/batch 8
/gemm r002
/elem native
```

---

## 5. Regression Results & Host Integrity

- **Focused regression (`39/39 PASS`)** ([`focused-regression-results.json`](file:///Users/<user>/dev/FORTHBrain/experiments/009i6-native-elementwise/focused-regression-results.json)):
  `discovered=39`, `executed=39`, `passed=39`, `failed=0`, `errored=0`, `skipped=0` (`660.337 s`) across `test_009i6_native_elementwise.py` (6), `test_009i5c_batched_gemm.py` (4), `test_009i5b_acceptance.py` (4), `test_009i5a_acceptance.py` (9), `test_server_compat_010c1.py` (4), `test_dynamic_context_010c2.py` (5), `test_terminal_rendering_009i3a1.py` (7). *(Initial failed test-harness runs before fixing relative path/word issues in the new 009I.6 test files are preserved in `logs/test-009i6-first.log`.)*
- **Broad regression (`364/364 PASS`)** ([`broad-regression-results.json`](file:///Users/<user>/dev/FORTHBrain/experiments/009i6-native-elementwise/broad-regression-results.json)):
  `python3 -m unittest discover -s tests -v` (`gforth-fast` 1.0.2, `FORTHBRAIN_LIBDIR=build`, `OPENBLAS_NUM_THREADS=1`, `TERM=xterm-256color`): **`discovered=364, executed=364, passed=364, failed=0, errored=0, skipped=0`** (`2474.012 s`), expanding the verified `358/358` baseline by `+6` new 009I.6 tests.
- **Benchmark integrity & host observations**:
  - Owner-operated `llama-server` (PID 2062, ~`54.26 GB` RSS serving `Qwen4-35B-A3B`) was untouched throughout, so full `31.46 GB` 27B weights were not co-loaded (`AGENTS.md` host-memory rule); 27B timings come from exact synthetic tensor shapes + reconciled batch model.
  - On `2026-12-12`, owner-operated `MoonSweepers.app` (PID 29776, ~`96–140%` CPU) inflated `pool-dispatch-empty` to `258–728 us/call`; those contaminated logs (`logs/elem-bench.log`, `logs/complete-model-bench-contaminated.log`, `logs/post-elem-profile-contaminated.log`) are preserved cleanly and excluded from speedup claims.
  - On `2026-12-13`, clean-host gates (`logs/host-gate-clean-pre.txt`, `logs/host-gate-clean-post.txt`) verified `POOL_SYNC` at `1 us/call` (`nw=8`) / `1–3 us/call` (`nw=10`), `vm.swapusage = 0.00M`, AC power, and zero thermal warnings both before and after the entire clean benchmark suite.
- **Historical archive & worktree integrity** ([`archive-integrity.json`](file:///Users/<user>/dev/FORTHBrain/experiments/009i6-native-elementwise/archive-integrity.json)):
  - **2,355 / 2,355** tracked historical `experiments/` files verified SHA-256 identical (`0` mismatches, `0` missing).
  - **2 / 2** protected untracked drafts (`tests/qwen27b-exec-009i2b.fs`, `tests/qwen27b-generate-009i2b.fs`) verified SHA-256 identical and untracked.
  - R002 worktree (`/Users/<user>/dev/.worktrees/FORTHBrain/r002`) verified clean at `0fc033800f7dcf74cbbf6a8e943dd3211779e384`.
  - Owned process records verified empty (`tools/bench-pids.py verify_no_owned = True`) and disposable scratch `build/tmp/009i6/` removed.
