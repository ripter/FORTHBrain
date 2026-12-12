# 009I.5C.R — Post-Reboot Environment Verification

## 1. Context

The host experienced a system crash and reboot after 009I.5C completed. A
read-only recovery inspection found the assignment had been committed
approximately 11 hours before the crash. This document records basic availability
and operation of the toolchain and inputs after the reboot.

**No causal claim is made.** Nothing in this verification suggests FORTHBrain
caused the crash, and no attempt was made to establish a cause.

## 2. Host state at verification time

| Item | Value |
|---|---|
| Uptime | `16:14` at first inspection (reboot ~16 h before) |
| Machine | Apple M3 Max, 12 P-cores + 4 E-cores |
| Power | AC Power, battery 98% charging |
| Swap | `total = 0.00M  used = 0.00M  free = 0.00M` |
| Memory | `1,455,482` pages free (~23.8 GB), `1,992,905` inactive (~32.6 GB), `3,321,434` wired (~54.4 GB) |
| Load average | `3.70 / 3.85 / 3.70` at first inspection, falling to `1.85 / 2.33 / 2.85` during measurement |
| Owner processes | `llama-server` PID 2062 (~54 GB RSS, `Qwen4-35B-A3B-UD-Q8_K_XL`, 14 h elapsed, idle); [redacted desktop monitor]; [redacted unrelated desktop apps] |

The owner's `llama-server` was **never touched**. It was identified before any
model load or timing work, and it remained idle throughout.

## 3. Availability checks

| Component | Status | Evidence |
|---|---|---|
| Gforth 1.0.2 | **Available** | `/Users/<user>/local/gforth-1.0.2/bin/gforth-fast`, reports `gforth 1.0.2 arm64` |
| libcc compilation | **Working** | The environment probe loaded the `apple-arm64` backend, which compiles the libcc ABI glue and links against the prebuilt dylibs. `ld` emitted benign warnings: `building for macOS-11.0, but linking with dylib 'build/libforth_*.dylib' which was built for newer version 27.2` |
| Prebuilt native GEMM libraries | **Available, not rebuilt** | `build/libforth_r002_gemm_{bf16,f16}.dylib`, `build/libforth_gemm.dylib`, `build/libforth_{bf16,f16}.dylib`, `build/libforth_q8_0.dylib`, `build/libforth_ssm.dylib` and others present; mtimes `2026-12-10 16:32`, **unchanged** by this assignment |
| R002 dispatcher words | **Defined** | `r002-gemm-{bf16,f16}-raw`, `r002-gemm-{bf16,f16}-forth-neon`, `r002-{bf16,f16}-gemm-{b4-pw,l1tile}-raw` all resolve after `backend-load` |
| Incumbent reference words | **Defined** | `gemm-{bf16,f16}-f32-raw`, `gemv-{bf16,f16}-f32-forth-fused2`, `gemm-q8_0-q8_0-raw` |
| libcc bindings resolve | **Yes** | All four R002 kernels and the incumbents prewarmed successfully with `B = 0 / M = 0` safe no-ops |
| Contract records | **Intact** | `bf16_tier=1 f16_tier=1 q8_tier=1` (portable scalar default after `backend-load`); `max_b=0`, `min_align=0`, `m_parity=0`, `pool_safe=1`, `worker_invariant=1` |
| Backend selection words | **Present** | `forthbrain-use-r002-gemm`, `forthbrain-parallel-r002-gemm`, `forthbrain-use-r002-strict-gemm`, `forthbrain-parallel-r002-strict-gemm` |
| Worker pool lifecycle | **Working** | `8 forthbrain-parallel-on` → `active=1 nw=8`; `8 forthbrain-parallel-r002-gemm` → `pool_bf16_mm=r002-gemm-bf16-forth-neon`, `pool_f16_mm=r002-gemm-f16-forth-neon`; `forthbrain-parallel-off` → `active=0` |
| Required local GGUF models | **Present** | `Qwen3.5-0.8B-UD-Q8_K_XL.gguf` (1.19 GB) and `Qwen3.8-27B-UD-Q8_K_XL.gguf` (31.46 GB) both present under `~/dev/localGGUF/` |
| Reference binaries / tooling | **Present** | `tools/bench-pids.py`, `tools/server/run-server.sh`, `tools/cli/cli.fs`, `build/disassembly-009h.txt` (301,388 B) |
| Process ownership tooling | **Working** | `tools/bench-pids.py` imported successfully by the regression suite; assignment-owned PIDs recorded under `build/tmp/009i5cr/pids/` |
| Regression test modules | **Present** | `tests/test_009i5c_batched_gemm.py`, `test_009i5b_acceptance.py`, `test_009i5a_acceptance.py`, `test_server_compat_010c1.py`, `test_dynamic_context_010c2.py` |

Evidence: `probes/env-probe.fs`, `logs/env-probe.log` (`ENV_RESULT status=PASS`).

## 4. What was NOT done

- **No rebuild.** The prebuilt dylibs were used as found. Their mtimes were
  checked before and after the environment probe and were unchanged.
- **No cache deletion.** Existing Gforth caches under `build/gforth-cache-*` were
  left untouched. This assignment used its own cache at
  `build/tmp/009i5cr/gforth-cache` (gitignored, assignment-local) per the AGENTS.md
  isolation rule.
- **No model duplication.** Models remain in `~/dev/localGGUF/`.
- **No 27B model load.** See §5.

## 5. Host-resource decision: the 27B model was not loaded

Per AGENTS.md host-resource discipline, existing inference processes and memory
pressure were identified before any model load:

- `llama-server` PID 2062 held ~54 GB resident (owner-operated, Qwen4-35B-A3B).
- Free memory was ~23.8 GB with ~32.6 GB inactive.
- The 27B model file is 31.46 GB and the archived `/health` output records
  ~28 GiB process RSS for it.

Loading it would have required roughly 28–31 GB against ~23.8 GB free plus
reclaimable inactive memory, while an owner-operated inference service was
resident. That risks material interference with the owner's workload, which
AGENTS.md forbids. The assignment's own scope permits this substitution:

> "If host resources make a new 27B profiling run inappropriate, use archived
> evidence and smaller-model experiments. Clearly identify resulting uncertainty."

Accordingly:

- The **0.8B model** (1.19 GB) was used for all independent correctness,
  state-lifecycle, production-comparison and regression work.
- The **27B tensor shapes** were exercised with synthetic buffers at the exact
  GGUF shapes (largest single allocation 2.54 GB for the BF16 LM head), giving
  measured per-operation costs without loading the model.
- The resulting uncertainty is recorded explicitly in
  `prefill-profile-results.json` and `prefill-bottleneck-assessment.md`.

## 6. Items that did not survive the reboot

| Item | Status | Impact |
|---|---|---|
| `build/tmp/009i5c/` (entire directory) | **Gone** | The raw measurement logs referenced by the 009I.5C archive JSON files no longer exist. Only the summarized JSON in `experiments/009i5c-batched-gemm-integration/` survives. Recorded as a minor evidence-durability finding in `archive-integrity.json`. |
| `build/tmp/009i5c/gforth-cache` | **Gone** | Recreated by this assignment under `build/tmp/009i5cr/gforth-cache`. |
| `build/tmp/009i5c/pids` | **Gone** | No live 009I.5C-owned process records remain to verify. |

Nothing under `experiments/` was lost; all tracked archives are byte-identical to
the pre-integration baseline (see `archive-integrity.json`).

## 7. Readiness

**The environment is ready for normal development and verification work.**

- Gforth 1.0.2, libcc, the prebuilt native libraries, the contract records, the
  backend selection words and the worker pool all operate correctly.
- The full focused regression suite runs to completion in this environment.
- The 0.8B model and all reference tooling are present and usable.
- The 27B model is present but should not be loaded while the owner's
  `llama-server` is resident with ~54 GB.
- The `ld` warnings about linking macOS-11.0 glue against dylibs built for
  macOS 27.2 are benign and were present before this assignment; they did not
  affect any measurement or correctness result.
