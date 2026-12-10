# 009I.5C — Candidate Dispositions (Pre-Modification Plan & Contract Reconciliation)

## 1. Candidate Dispositions

| Candidate / Family | Disposition | Qualified Domain | Contract Tier | Rationale |
|---|---|---|---|---|
| `r002-bf16-gemm-b4-pw` (`_r002_bf16_gemm_b4_pw`) | **Qualified & integrated (bounded)** | `K <= 1024` (with `B <= 8`) or (`2 <= B <= 3` and `K <= 5120`) | `TIER-FUSED2` (verified `bytes_differ=0` across 6,093 cases) | Stack-probed `X_f64` pre-widening, zero heap, exact 4-acc `binary64` tree. Guarded against `B >= 4 && K > 1024` L1D thrash (`0.908×`–`0.938×`) and against `B <= 3 && K > 5120` (`_kbig` `B=1` loop regressed `-37%` at `K=6144, B=2`). |
| `r002-f16-gemm-b4-pw` (`_r002_f16_gemm_b4_pw`) | **Qualified & integrated (bounded)** | `K <= 1024` (with `B <= 8`) or (`2 <= B <= 3` and `K <= 5120`) | `TIER-FUSED2` (verified `bytes_differ=0` across 6,093 cases) | Same architecture and numerical tree as BF16 variant. |
| `r002-bf16-gemm-l1tile` (`_r002_bf16_gemm_l1tile`) | **Qualified & integrated (bounded)** | `K > 1024` and `4 <= B <= 8` (`K <= 16384`) | `TIER-FUSED2` (verified `bytes_differ=0` across 6,093 cases) | `M_STRIP=32, K_TILE=1024`, ~40.1 KiB working set inside 48 KiB probed stack (< 128 KiB P-core L1D). Paired A/B verified at `B=4` (`1.13–1.28×`) and `B=8` (`1.22–1.31×` on `08b_attn_o`, `08b_ffn_down`, `27b_attn_k`, `27b_attn_o`; DRAM-limited `+1.2%` to `+11.2%` median with range overlap on `27b_attn_q` / `27b_output_slice`). |
| `r002-f16-gemm-l1tile` (`_r002_f16_gemm_l1tile`) | **Qualified & integrated (bounded)** | `K > 1024` and `4 <= B <= 8` (`K <= 16384`) | `TIER-FUSED2` (verified `bytes_differ=0` across 6,093 cases) | Same architecture and numerical tree as BF16 variant. |
| `_r002_{bf16,f16}_gemm_f64x` | **Internal callee only — not publicly exposed** | Called exclusively via `bl` from `b4_pw` | Internal | Non-drop-in `X_f64` ABI; standalone R002 wrappers used heap allocation (`rejected`). |
| `_r002_f32_to_f64` | **Do not emit / do not integrate** | — | — | Only needed by rejected heap-allocating `gemm_f64x` driver. |
| Incumbents `gemm-{bf16,f16}-f32-raw` / `gemm-{bf16,f16}-f32-forth-neon` | **Retained as production default & fallback** | Production default (`forthbrain-use-native`, `forthbrain-parallel-on`); also fallback for `K > 16384`, `B > 8`, and any excluded `B` regime | `TIER-FUSED2` | Required by contract preservation, rollback safety, and `K > 16384` / `B > 8` coverage. |
| 009I.5B Strict GEMV (`r002-{bf16,f16}-f2-pw-ldnp`) | **Preserved untouched** | `B = 1` GEMV (`forthbrain-*-r002-strict`, composable via `forthbrain-*-r002-strict-gemm`) | `TIER-FUSED2` | Preserves all Step 2 integrations and bindings. |
| Q8_0 candidates, `row1_8acc`, `row1_4acc`, `f4_acc4`, SMMLA | **Out of scope — not integrated** | — | — | Explicitly excluded by 009I.5C scope. |

---

## 2. Reconciliation of Contract Tier (`TIER-FUSED2` vs R002.C `ALT-BINARY64` Label)

R002.C `numerical-contract-matrix.md` §3 listed `r002-{bf16,f16}-gemm-{b4_pw,l1tile}`
with tier `ALT-BINARY64` in the table while simultaneously recording:
- `vs gemm.raw byte parity: 6/6 bytes_differ=0`
- `canary 60/60`, `adversarial exact`.

Under the production contract architecture (`src/kernel-contract.fs:388-395`):
- `contract-pair-eligible?` requires `CONTRACT-GEMV`, `CONTRACT-RAW`, and
  `CONTRACT-INLINE` within a family record to share **the exact same qualified
  tier** (`tier`).
- Production BF16 and FP16 GEMV incumbents (`gemv-{bf16,f16}-f32-forth-fused2`)
  and the 009I.5B strict GEMVs (`r002-{bf16,f16}-f2-pw-ldnp`) are qualified as
  `TIER-FUSED2`.

Direct inspection of `generate-r002-u16-gemm.fs` confirms that `gemm_b4_pw`
(via `gemm_f64x`) and `gemm_l1tile` use the **exact same 4-accumulator IEEE
`binary64` reduction tree**, the same `M_even`/`M_odd` `K_rem >= 8` reduction
order, the same `faddp` + scalar tail order, and the same single `fcvt s, d`
rounding boundary as `gemm-{bf16,f16}-f32-raw` (`TIER-FUSED2`).

Therefore:
1. If Milestone 3 exhaustive testing confirms `0` differing bytes against
   `gemm-{bf16,f16}-f32-raw` across all shapes, `M` parities, `K` tails,
   unaligned addresses, worker counts, and exceptional values (NaN/Inf/-0.0/subnormals),
   the bounded production dispatchers `r002-gemm-{bf16,f16}-raw` and
   `r002-gemm-{bf16,f16}-forth-neon` truthfully qualify as **`TIER-FUSED2`**
   (strict parity) and require **no** new numerical profile.
2. If any discrepancy against `gemm-{bf16,f16}-f32-raw` were discovered, we would
   stop and re-plan immediately rather than mislabeling a non-parity kernel as
   `TIER-FUSED2`.

---

## 3. Final Disposition Note

Final qualification of `B = 8` (`K > 1024`) and final CLI/server execution
selection recommendations will be updated in this record after Milestone 4
paired alternating kernel benchmarks and Milestone 5 complete-model/server
measurements complete.
