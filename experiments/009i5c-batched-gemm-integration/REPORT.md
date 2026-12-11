# FORTHBrain — 009I.5C: Contract-Aware Batched GEMM Production Integration (R002.C Step 3)

## 1. Executive Summary

Assignment `009I.5C` integrated the qualified R002.C BF16 and FP16 batched GEMM optimizations (`r002-{bf16,f16}-gemm-b4-pw` and `r002-{bf16,f16}-gemm-l1tile`) into the production FORTHBrain engine through `src/kernel-contract.fs` and `src/gemm-native.fs`, while keeping `incumbent` as the default execution policy and providing explicit opt-in selection across Forth, CLI (`/gemm [incumbent|r002]`), and the standalone OpenAI-compatible server (`--gemm incumbent|r002`, `FORTHBRAIN_GEMM`).

All numerical, worker, batch-size, persistent-state, dynamic-context, server, and broad-regression validations passed with **0 differing bytes** against incumbent `TIER-FUSED2` kernels.

- **Starting repository commit (`main`):** `48fb4e9043f7258ddccaa13712b90867e0438be8`
- **Read-only R002 research worktree:** `/Users/<user>/dev/.worktrees/FORTHBrain/r002` at `0fc033800f7dcf74cbbf6a8e943dd3211779e384` (unchanged)
- **Milestone commits on `main`:**
  - `b757fc8` — `AGENTS.md` host-resource discipline policy + pre-modification docs (`candidate-inventory.md`, `candidate-dispositions.md`, `integration-design.md`)
  - `9c65aa8` — R002 BF16/FP16 batched GEMM kernels, build system integration, `TIER-FUSED2` qualification, `backend.fs` selection words, plus numerical/worker/kernel validation archives
  - `8abd0a7` — `--gemm`/`FORTHBRAIN_GEMM` server option and `/gemm` CLI selector
  - `296edab` — Durable contract, state, CLI, and server batched GEMM tests (`tests/r002-gemm-contract-009i5c.fs`, `tests/r002-gemm-state-009i5c.fs`, `tests/test_009i5c_batched_gemm.py`)
  - `166699f` — Update `tests/test_terminal_rendering_009i3a1.py` slash-menu overflow footer count (`... 17 more` -> `... 18 more`) for `/gemm`
  - Final deliverables commit reported on completion (`REPORT.md` + remaining `experiments/009i5c-batched-gemm-integration/` archives)

---

## 2. Candidate Qualification and Disposition

Full inventory and dispositions are recorded in [candidate-inventory.md](candidate-inventory.md), [candidate-dispositions.md](candidate-dispositions.md), and [integration-design.md](integration-design.md).

| Candidate / Component | Disposition | Qualified Production Domain | Contract Tier |
|---|---|---|---|
| `r002-bf16-gemm-b4-pw-raw` (`_r002_bf16_gemm_b4_pw`) | **Qualified & integrated (bounded)** | `K <= 1024` (`2 <= B <= 8`) or (`2 <= B <= 3 && K <= 5120`) | `TIER-FUSED2` |
| `r002-f16-gemm-b4-pw-raw` (`_r002_f16_gemm_b4_pw`) | **Qualified & integrated (bounded)** | `K <= 1024` (`2 <= B <= 8`) or (`2 <= B <= 3 && K <= 5120`) | `TIER-FUSED2` |
| `r002-bf16-gemm-l1tile-raw` (`_r002_bf16_gemm_l1tile`) | **Qualified & integrated (bounded)** | `K > 1024 && 4 <= B <= 8` (`K <= 16384`; `M_STRIP=32, K_TILE=1024`, ~40.1 KiB stack scratch) | `TIER-FUSED2` |
| `r002-f16-gemm-l1tile-raw` (`_r002_f16_gemm_l1tile`) | **Qualified & integrated (bounded)** | `K > 1024 && 4 <= B <= 8` (`K <= 16384`; ~40.1 KiB stack scratch) | `TIER-FUSED2` |
| `_r002_{bf16,f16}_gemm_f64x` / `_r002_f32_to_f64` | **Not publicly exposed / omitted** | Internal callee from `b4_pw` only; standalone drivers rejected | Internal / Omitted |
| `gemm-{bf16,f16}-f32-raw` / `-forth-neon` | **Retained as production default & fallback** | Default (`forthbrain-use-native`, `forthbrain-parallel-on`), plus `K > 16384`, `B > 8`, and `B <= 3 && K > 5120` | `TIER-FUSED2` |
| `r002-{bf16,f16}-f2-pw-ldnp` (`009I.5B`) | **Preserved untouched** | `B = 1` strict GEMV (`*-r002-strict`, composable via `*-r002-strict-gemm`) | `TIER-FUSED2` |
| `Q8_0`, `row1_8acc`, `SMMLA`, elementwise/norm | **Out of scope — not integrated** | — | — |

### Contract Tier Reconciliation & Bounds Guards

Inspection of [generate-r002-gemm.fs](../../src/arm64/generate-r002-gemm.fs) and disassembly of `build/libforth_r002_gemm_{bf16,f16}.dylib` confirmed that `_r002_*_gemm_{b4_pw,l1tile}` execute the exact 4-accumulator IEEE `binary64` reduction tree (`176` `fmla.2d`, `0` narrow/F32 FMA instructions, `11` `fmadd d`, `11` `fcvt s, d` single-rounding boundaries; `0` mnemonic diffs vs the R002 research build, and `0` diffs across all `4,383` pre-existing lines of `build/disassembly-009h.txt`). Both dispatchers truthfully qualify as `TIER-FUSED2` without adding any new numerical profile.

Two safety guards are enforced in `r002-gemm-{bf16,f16}-raw` (`src/r002-gemm-native.fs`):
1. `B > 8` or `K > 16384` falls back to incumbent `gemm-{bf16,f16}-f32-raw` (avoiding the research `b4_pw` silent return on `K > 16384` and keeping unmeasured `B > 8` regimes on incumbent).
2. `K > 5120` with `B <= 3` falls back to incumbent `gemm-{bf16,f16}-f32-raw` (preventing the `-37%` regression discovered on `27b_attn_o` `5120x6144` `B=2`, `0.582x`–`0.601x`, where `b4_pw` falls into `_kbig`'s `B=1` loop).

---

## 3. Production Integration, Selection, and Invocation Verification

- **Production modules added/modified:**
  - [src/arm64/generate-r002-gemm.fs](../../src/arm64/generate-r002-gemm.fs), [emit-r002-gemm-bf16.fs](../../src/arm64/emit-r002-gemm-bf16.fs), [emit-r002-gemm-f16.fs](../../src/arm64/emit-r002-gemm-f16.fs), [bind-r002-gemm.fs](../../src/arm64/bind-r002-gemm.fs), [backends/apple-arm64/build.sh](../../backends/apple-arm64/build.sh)
  - [src/r002-gemm-native.fs](../../src/r002-gemm-native.fs) (`r002-gemm-{bf16,f16}-raw`, `r002-gemm-{bf16,f16}-forth-neon`, `TIER-FUSED2` qualification; `qual_count=33` of `MAX-CONTRACT-QUALIFICATIONS=48`)
  - [backends/apple-arm64/backend.fs](../../backends/apple-arm64/backend.fs): `forthbrain-use-r002-gemm`, `forthbrain-parallel-r002-gemm`, `forthbrain-use-r002-strict-gemm`, `forthbrain-parallel-r002-strict-gemm`
  - [tools/server/api.fs](../../tools/server/api.fs) (`--gemm incumbent|r002`, `FORTHBRAIN_GEMM`, `/health` `"gemm"` field, banner output, portable rejection) & [tools/cli/cli.fs](../../tools/cli/cli.fs) (`/gemm [incumbent|r002]`, composition with `/strict` and `/workers`)
- **Production invocation verified via qualified counting proxies:**
  - Model-free ([worker-and-shape-validation.json](worker-and-shape-validation.json)): `m64_inl=1`, `m256_raw_slices=8` (`status=PASS`), C4 `max-b=8` exceeded raises `-2081`.
  - `Qwen3.5-0.8B` ([production-dispatch-validation.json](production-dispatch-validation.json)): `eff=8`, `fb=none`, `f16_raw_calls=2736`, `f16_inline_calls=216`, `pre_diff=0`, `dec_diff=0` (`993,280` logit bytes). Replacing `pool-f16-gemm-kernel` with an unqualified dummy token fails closed with `"f16: inline GEMM tier does not match the record"` (`eff=1`, `fb=custom-op`, `pre_diff=0`).
  - `Qwen3.8-27B` ([complete-model-performance-results.json](complete-model-performance-results.json)): `eff=8`, `fb=none`, `bf16_raw_calls=1440` on 1 `B=8, nw=10` prefill pass.

---

## 4. Numerical, Batch-Size, Worker, Persistent-State, and Dynamic-Context Validation

- **Numerical equivalence ([numerical-contract-validation.json](numerical-contract-validation.json)):** `6093` cases, `fails=0`, `canary_bad=0`, `bytes_differ=0` (`status=PASS`), including adversarial `binary64` cancellation (`expected_u32=$40780000`, `0` mismatches vs `8` mismatches on wrong F32-accumulated control), guard-band canaries, `B=1` GEMV parity, exceptional inputs (`-0.0`, `+-inf`, `qNaN`, `sNaN`, subnormals), and domain fallbacks. Both negative self-tests (`TEST_INJECT=1,2`) failed as expected (`canary_bad=1` / `bytes_differ=1`, `rc=1`).
- **Worker partitions & shapes ([worker-and-shape-validation.json](worker-and-shape-validation.json)):** `26` cases, `fails=0` (`status=PASS`) across `nw in {1, 8, 10}`, `M=64`, `M=65`, `M=1025`, `08b_attn_q`, `27b_attn_q`, `B in {1,2,4,8,16}`, and visible binding checks in all selection modes.
- **Batch-size matrix on `Qwen3.5-0.8B` ([batch-size-validation.json](batch-size-validation.json)):** `57` cases, `fails=0` (`status=PASS`) across `B in {1, 2, 4, 8, 16}`, `nw in {1, 8, 10}`, full `16`-token and partial final batches (`15`, `22` tokens), with `0` differing bytes across all `993,280` prefill and post-decode logit bytes.
- **Persistent state compatibility ([persistent-state-validation.json](persistent-state-validation.json)):** `9` cases, `fails=0` (`status=PASS`), covering clean reuse (`reused=8, new=8, eff=8`), `fb-continue`, mid-conversation switches (`inc -> r002-gemm`, `r002-gemm -> inc`, `r002-gemm -> r002-strict-gemm`: `sig=0, cache=0`, pending continuation throws, `reason=state-invalidated` full replay), `B=8 -> B=4` & `B=8 -> B=1` batch-size changes preserving state reuse, and custom-op fallback — all `diff=0`.
- **Dynamic context & dirty-slot reset ([dynamic-context-validation.json](dynamic-context-validation.json)):** `3` cases, `fails=0` (`status=PASS`, `613s`):
  - Capacity independence (`512`, `4096`, `8192`, `16384`): `diff=0`.
  - Long-position execution (`cap=8192`, `4100` prompt + `3` decode -> `ctx_used=4102, dirty=4102` -> compatible `4120`-token continuation -> `reused=4102, new=18, replay=false` -> `fb-reset` clears `101,286,080` bytes matching exact `4120 * 24584`).
  - `0xA5` poison dirty-slot boundary after partial batch (`19` tokens -> `[19,512)` intact; reset `467,096` bytes), interrupted cancel at `8` tokens (`dirty=8`, `cache_valid=false`, clean recovery `rdiff=0`), and `250 -> 19` short-after-long replay (`sdiff=0`).

---

## 5. Performance Results & Explicit Production `B=8` Outcome

### Host Resource Observations

Earlier benchmarks ran while the host was on Battery Power (`55%`) with concurrent user desktop workloads (`Blender` ~85–92% CPU and `MoonSweepers` ~60–89% CPU; `llama-server` absent; `swap` `3566.69M–3582.69M / 5120.00M`). An isolated `f16 4096x1024 B=8 nw=8` kernel check measured `3,986 us` under concurrent desktop load versus `373 us` earlier in the session (~10.7x load slowdown). Complete-model benchmarks used matched alternating rounds on a single resident model; server benchmarks were run strictly sequentially on port `18741` with clean `SIGTERM` (`rc=0`) teardown between instances and a warm matched re-run after cold page-in shifted Turn 1 of the initial capture. Unrelated user processes were never touched.

### Isolated Kernel Benchmarks (`66` Paired Alternating A/B Comparisons, `kernel-performance-results.json`)

Every comparison recorded `bytes_differ=0`:
- **`Qwen3.5-0.8B` (`B=2,4,8`):** Clear non-overlapping speedups across all tested shapes: `08b_attn_q (4096x1024)` **`1.289x–1.489x`** (`B=8 nw=8`: `BF16` `371us -> 278us` **`1.335x`**, `F16` `373us -> 274us` **`1.361x`**), `08b_attn_o (1024x2048)` **`1.197x–1.279x`**, `08b_ffn_gate (3584x1024)` **`1.298x–1.351x`**, `08b_ffn_down (1024x3584)` **`1.238x–1.280x`**.
- **`Qwen3.8-27B` (`nw=10`, `B=4,8` via `l1tile`):**
  - `27b_attn_k (1024x5120)` at `B=8`: `BF16` `386us -> 307us` (**`1.257x`**), `F16` `379us -> 305us` (**`1.243x`**).
  - `27b_attn_o (5120x6144)` at `B=8`: `BF16` `2234us -> 1835us` (**`1.217x`**), `F16` `2195us -> 1815us` (**`1.209x`**); at `B=2`, unguarded `b4_pw` regresses (`0.601x` BF16 / `0.582x` F16), handled by our `K>5120 && B<=3` incumbent guard.
  - `27b_attn_q (12288x5120)` at `B=8`: DRAM-bandwidth-dominated (`l1tile` streams weights twice for two `B=4` groups), giving modest median speedups `BF16` `4396us -> 4067us` (**`1.081x`**) and `F16` `4298us -> 4254us` (**`1.010x`**) with overlapping min/max ranges (`0.931x–1.268x`).
  - `27b_output_slice (32768x5120)` at `B=8`: `BF16` **`1.030x`**, `F16` **`1.004x`**.

### Complete-Model Prefill & Decode Performance (`complete-model-performance-results.json`)

- **`Qwen3.5-0.8B` (`nw=8, ctx=4096, max_new=8`, `pre_diff=0`, `dec_diff=0`):**
  - `w2 (22 tok) B=8`: `incumbent` `2.458s` (`8.95 tok/s`) vs `r002-gemm` `1.671s` (`13.16 tok/s`, **`1.471x`**) vs `r002-strict-gemm` `2.419s` (**`1.016x`**).
  - `long32 (41 tok) B=8`: `incumbent` `4.015s` (`10.21 tok/s`) vs `r002-gemm` `3.338s` (`12.29 tok/s`, **`1.203x`**) vs `r002-strict-gemm` `4.005s` (**`1.003x`**).
  - `charcard (221 tok) B=8`: `incumbent` `20.427s` (`10.82 tok/s`) vs `r002-gemm` `18.397s` (`12.01 tok/s`, **`1.110x`**) vs `r002-strict-gemm` `19.294s` (`11.45 tok/s`, **`1.059x`**).
  - `B=4` medians: `charcard` `1.081x` (`r002-gemm`) / `1.078x` (`r002-strict-gemm`); `long32` `1.015x` / `0.893x`; `w2` `0.845x` / `1.062x` (small-prompt noisy load variance).
- **`Qwen3.8-27B` (`nw=10, ctx=4096, max_new=8`, `scratch=2,477,568 B`, `pre_diff=0`, `dec_diff=0`):**
  - `charcard (80 tok) B=8`: `incumbent` `100.000s` (`0.80 tok/s`) vs `r002-gemm` `92.747s` (`0.86 tok/s`, **`1.078x`**) vs `r002-strict-gemm` `96.865s` (`0.83 tok/s`, **`1.032x`**); decode medians `20.105s`, `19.118s`, `18.252s`.
  - `w2 (22 tok) B=8`: `incumbent` `27.568s` vs `r002-gemm` `27.111s` (**`1.017x`**) vs `r002-strict-gemm` `27.148s` (**`1.016x`**).
  - `w2 (22 tok) B=4`: `incumbent` `32.112s` vs `r002-gemm` `29.188s` (**`1.100x`**) vs `r002-strict-gemm` `33.218s` (**`0.967x`**).

### Standalone Server Comparison (`server-performance-results.json`, `nw=10, B=8, ctx=4096, thinking=off, preserve=on, port=18741`)

All 3 `Qwen3.8-27B` configs returned identical text (`Turn 1`: `"The frost on the mast is a warning, not a surprise. At this altitude"`, `Turn 2`: `"Verified readings from the 18:00 log:\n\n**Keros"`), `cached_tokens=184` (`replayed=false`) on Turn 2, and clean `exit_code=0`.
In the warm matched run (`server-bench-raw.json`):
- **Turn 1 (`169` prompt tokens, `batch_effective=8`):**
  - `incumbent`: `prefill_us=14,340,520` (`14.341s`, `11.7 tok/s`), client TTFT `14.3423s`
  - `--gemm r002`: `prefill_us=14,225,185` (`14.225s`, `11.8 tok/s`, **`1.0081x`**), client TTFT `14.2270s`
  - `--strict 10 --gemm r002`: `prefill_us=14,391,252` (`14.391s`, `11.7 tok/s`, **`0.9965x`**), client TTFT `14.3932s`
- **Turn 2 (`215` prompt tokens, `184` cached, `31` new, `batch_effective=8`):**
  - `incumbent`: `prefill_us=2,670,345` (`2.670s`, `11.6 tok/s`), client TTFT `2.6724s`, `gen_tps=3.5`
  - `--gemm r002`: `prefill_us=2,580,169` (`2.580s`, `12.0 tok/s`, **`1.0349x`**), client TTFT `2.5857s`, `gen_tps=3.5`
  - `--strict 10 --gemm r002`: `prefill_us=2,644,389` (`2.644s`, `11.7 tok/s`, **`1.0098x`**), client TTFT `2.6465s`, `gen_tps=3.6`
*(An initial capture where `incumbent` Turn 1 hit a `96.40s` cold-mmap/load spike while Turn 2 ran at `3.50s` is also preserved in [server-performance-results.json](server-performance-results.json).)*
`Qwen3.5-0.8B` non-regression verified `--backend portable --gemm r002` rejection (`rc=1`, `"server: r002 gemm kernels require native execution"`), `/health` `"gemm":"r002"`, SSE streaming + `include_usage`, mid-stream disconnect cancellation, and full conversation isolation recovery (`content="PINE"`, `replayed=true`, `exit_code=0`).

### Production `B=8` Interpretation

R002 `l1tile` delivers solid kernel-level `B=8` gains on BF16/FP16 layers (`+21%–26%` on `27b_attn_k`/`attn_o`, `+24%–36%` on `0.8B`), and improves end-to-end `0.8B` prefill (`+11%–47%`). On `Qwen3.8-27B-UD-Q8_K_XL`, however, BF16 is only `53` tensors (`attn_{q,k,v}` across 16 full-attention layers), while `Q8_0` (`453` tensors) and `F32`/SSM/norms account for the majority of prefill runtime—capping warm end-to-end 27B server TTFT gains at `+0.8%` to `+3.5%` (`+1.7%`–`+7.8%` in standalone character-card timings). Per Section 14, **`incumbent` stays the production default** ([execution-selection.md](execution-selection.md)), while `--gemm r002` / `/gemm r002` are cleanly integrated for explicit opt-in use.

---

## 6. Recommended Execution Settings & Copy-Ready Startup Commands

For the SillyTavern `Qwen3.8-27B` `B=8, nw=10` configuration with opt-in R002 batched GEMM:

```sh
./tools/server/run-server.sh \
  --model qwen38-27b \
  --workers 10 \
  --batch 8 \
  --context 4096 \
  --thinking off \
  --preserve on \
  --gemm r002 \
  --log-stats
```

Interactive CLI: `/workers 10`, `/batch 8`, `/gemm r002` (optionally `/strict 10` for 009I.5B GEMV + 009I.5C GEMM, or `/gemm incumbent` to revert).

---

## 7. Regression Results

- **Focused regression ([focused-regression-results.json](focused-regression-results.json)):** `26` discovered, `26` executed, `26` passed, `0` failed, `0` errored, `0` skipped (`689.371s` across `test_009i5c_batched_gemm`: 4, `test_009i5b_acceptance`: 4, `test_009i5a_acceptance`: 9, `test_server_compat_010c1`: 4, `test_dynamic_context_010c2`: 5).
- **Broad regression ([broad-regression-results.json](broad-regression-results.json)):**
  - **Final clean run (AC Power `100%`, commit `166699f`):** `358` discovered, `358` executed, `358` passed, `0` failed, `0` errored, `0` skipped (`2468.308s`), preserving the `354`-test baseline plus `4` new `009I.5C` tests.
  - **Preserved initial failed run (Battery Power + Blender/MoonSweepers/mediaanalysisd load, commit `296edab`):** `358` discovered, `353` executed, `349` passed, `2` failures (`test_terminal_rendering_009i3a1` `... 17 more` -> `... 18 more` after adding `/gemm`; `test_bench_pids_010a` short-lived child race under contention), `2` errors (`test_backend_modularity` `setUpClass` 300s timeout and `test_batched_prefill_009i4d` 600s timeout under load, skipping `5` modularity tests).

---

## 8. Archive Integrity, Remaining Limitations, and Metadata

- **Archive integrity ([archive-integrity.json](archive-integrity.json)):** `0` differing bytes across all historical tracked `experiments/` files vs `48fb4e9043f7258ddccaa13712b90867e0438be8`; read-only R002 worktree clean at `0fc033800f7dcf74cbbf6a8e943dd3211779e384`; protected drafts `tests/qwen27b-exec-009i2b.fs` (`8740` B) and `tests/qwen27b-generate-009i2b.fs` (`7345` B) untracked and byte-identical.
- **Remaining limitations:** Larger end-to-end 27B prefill acceleration requires native `Q8_0` GEMM / SSM / elementwise / normalization optimizations (outside `009I.5C` scope). Historical worker-mismatch and wider-module `SIGILL` limitations remain separate unresolved issues.
- **Model used:** Gemini (`Antigravity` execution/planning agents; zero Claude/Anthropic models or subagents used).
- **Duration:** Started `2026-12-10T21:31:11Z`; completed `2026-12-11T01:44:21Z`+ (~4h 14m wall-clock across all synthesis, kernel sweeps, long-context, 27B benchmarks, server comparisons, and two full broad regression runs).
