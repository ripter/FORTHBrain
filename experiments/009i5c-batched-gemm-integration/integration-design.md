# 009I.5C — Production Integration Design (R002.C Step 3)

## 1. Architecture Overview

Integration routes exclusively through the existing `kernel-contract.fs`
architecture and `gemm-native.fs` pooled/direct dispatchers, preserving:
- Custom-operation fallback (`ARCH-BATCH-FB-CUSTOM-OP`)
- Hook fallback (`ARCH-BATCH-FB-HOOK-ACTIVE`)
- Persistent-state compatibility signature (`q35m-sig` / F-1 closure)
- Worker pool partitioning (`partition-align4`) and `contract-check-dispatch`
- Production defaults (`forthbrain-use-native`, `forthbrain-parallel-on`)
- Existing 009I.5B strict GEMV selection (`forthbrain-use-r002-strict`, `forthbrain-parallel-r002-strict`)

## 2. Production Files Planned

1. **`src/arm64/generate-r002-gemm.fs`**
   - Byte-for-byte copy of `experiments/r002-m3-max-hardware-optimization/kernels/generate-r002-u16-gemm.fs`
     with only the trailing unconditional `emit-all-gemm bye` gated by
     `[defined] R002-GEMM-LIB-ONLY 0= [IF] emit-all-gemm bye [THEN]`.
   - Guarantees every emitted instruction in `_r002_{bf16,f16}_gemm_{f64x,b4_pw,l1tile}`
     is encoding-identical to the R002 research build.

2. **`src/arm64/emit-r002-gemm-bf16.fs` & `src/arm64/emit-r002-gemm-f16.fs`**
   - Per-format AOT emit drivers emitting `.text` and ONLY the three required
     functions per format (`_r002_<fmt>_gemm_f64x`, `_r002_<fmt>_gemm_b4_pw`,
     `_r002_<fmt>_gemm_l1tile`). Does not emit `_r002_f32_to_f64`.

3. **`backends/apple-arm64/build.sh`**
   - Builds `build/libforth_r002_gemm_bf16.dylib` and
     `build/libforth_r002_gemm_f16.dylib`, appending disassembly to
     `build/disassembly-009h.txt`. Existing dylibs remain byte-identical in
     instruction encodings.

4. **`src/arm64/bind-r002-gemm.fs`**
   - `c-library fb-r002-gemm` exposing ONLY the 4 drop-in ABI words:
     - `r002-bf16-gemm-b4-pw-raw` (`a a a u u u u -- void`)
     - `r002-bf16-gemm-l1tile-raw` (`a a a u u u u -- void`)
     - `r002-f16-gemm-b4-pw-raw` (`a a a u u u u -- void`)
     - `r002-f16-gemm-l1tile-raw` (`a a a u u u u -- void`)

5. **`src/r002-gemm-native.fs`**
   - Loads `kernel-contract.fs`, `gemm-native.fs`, `r002-strict-native.fs`,
     `arm64/bind-r002-gemm.fs`.
   - Prewarms all 4 libcc bindings on the main thread (`0 0 0 0 0 32 0`).
   - Defines bounded raw dispatchers `r002-gemm-bf16-raw` and
     `r002-gemm-f16-raw` `( W X Y B M K ldy -- )`:
     - Guard: `K > 16384` or `B > 8` → incumbent `gemm-{bf16,f16}-f32-raw`
       (protects against research `b4_pw` `K > 16384` silent return and keeps
       unmeasured `B > 8` strictly on incumbent).
     - `K > 1024 && B >= 4` → `r002-{bf16,f16}-gemm-l1tile-raw`.
     - `K > 5120` (with `B <= 3`) → incumbent `gemm-{bf16,f16}-f32-raw`
       (avoids `b4_pw`'s `_kbig` `B=1` fallback, which regressed `-37%` at `K=6144, B=2`).
     - Otherwise (`K <= 1024`, or `B <= 3 && K <= 5120`) → `r002-{bf16,f16}-gemm-b4-pw-raw`.
   - Defines single-call/inline wrappers `r002-gemm-bf16-forth-neon` and
     `r002-gemm-f16-forth-neon` `( W X Y B M K -- )`:
     - Enforces `?batch-bmk`, `contract-check-dispatch`, `B=1` → incumbent
       `gemv-*-f32-forth-fused2`, `B >= 2` → `M r002-gemm-*-raw`.
   - Qualifies `r002-gemm-{bf16,f16}-raw` (`CONTRACT-RAW`, `TIER-FUSED2`) and
     `r002-gemm-{bf16,f16}-forth-neon` (`CONTRACT-INLINE`, `TIER-FUSED2`), plus
     individual sub-kernels (`b4-pw-raw`, `l1tile-raw`) as `CONTRACT-RAW`,
     `TIER-FUSED2` without modifying any active bindings.

6. **`backends/apple-arm64/backend.fs`**
   - Includes `../../src/r002-gemm-native.fs`.
   - Adds explicit, reversible selection words leaving `forthbrain-use-native`,
     `forthbrain-parallel-on`, `forthbrain-use-r002-strict`, and
     `forthbrain-parallel-r002-strict` completely unchanged:
     - `forthbrain-use-r002-gemm ( -- )` — single-worker GEMM optimization (GEMV incumbent)
     - `forthbrain-parallel-r002-gemm ( nw -- )` — pooled GEMM optimization (GEMV incumbent)
     - `forthbrain-use-r002-strict-gemm ( -- )` — single-worker 009I.5B GEMV + 009I.5C GEMM
     - `forthbrain-parallel-r002-strict-gemm ( nw -- )` — pooled 009I.5B GEMV + 009I.5C GEMM
   - Every selection word calls `?matvec-quiescent`, updates `pool-{f16,bf16}-gemm-kernel`
     (and `op-matmul-{f16,bf16}` in single mode / `pool-gemm-{f16,bf16}` in pooled
     mode), and republishes the `TIER-FUSED2` family records with matching
     `gemm-raw-xt` and `gemm-single-xt` so `q35m-ops-batch-compatible?` passes
     without bypassing any gate and `q35m-sig` detects selection changes.

7. **CLI & Standalone Server (`tools/cli/cli.fs`, `tools/server/api.fs`)** (Milestone 5, conditional on positive qualification):
   - Server: `--gemm incumbent|r002` and `FORTHBRAIN_GEMM=incumbent|r002`, default `incumbent`;
     composes cleanly with `--strict` and `--workers`; exposed in `/health` and startup banner;
     rejects portable mode (`--backend portable --gemm r002`).
   - CLI: `/gemm [incumbent|r002]`, default `incumbent`; composes cleanly with `/strict` and `/workers`.
