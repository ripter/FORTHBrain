# H002 — Retained Local Artifacts Inventory (`build/retained/`)

All items below live under the Git-ignored directory `~/dev/FORTHBrain-public/build/retained/`,
segregated from publishable Git history. Each subdirectory contains a `MANIFEST.json`
with original source path, retained path, size in bytes, SHA-256 digest, and copy verification.

| Subdirectory | Origin | Files | Size (bytes) | Reason Retained |
|---|---|---:|---:|---|
| `build/retained/legacy-r002-build/` | `~/dev/.worktrees/FORTHBrain/r002/build/r002/` | 78 | 36,225,943 | Unique non-archived R002 logs, baselines, gates, and logits from private historical worktree before retirement. Segregated from public Git history. |
| `build/retained/legacy-r002-test-reports/` | `~/dev/.worktrees/FORTHBrain/r002/build/test-reports/` | 14 | 254,902 | Unique non-archived JSON test reports from legacy R002 worktree before retirement. |
| `build/retained/legacy-r003-build-tmp/` | `~/dev/.worktrees/FORTHBrain/r003/build/tmp/` | 19 | 44,709 | Unique diagnostic logs from legacy R003 worktree before retirement. |
| `build/retained/tmp-011d/` | `build/tmp/011d/` | 23 | 735,648 | Unique local scripts/data from 011D not byte-identical in `experiments/`. |
| `build/retained/tmp-012c/` | `build/tmp/012c/` | 31 | 29,027,139 | Unique local logs/captures/scripts from 012C not byte-identical in `experiments/`. |
| `build/retained/tmp-012d/` | `build/tmp/012d/` | 7 | 4,766,887 | Unique local captures/scripts from 012D (`head-qwen08b-native.bin`, `head-smollm2-native.bin`, scripts). |
| `build/retained/tmp-012e/` | `build/tmp/012e/` | 14 | 11,934,270 | Unique local captures/scripts from 012E (`27b-*.bin`, `PROGRESS.md`, scripts). |

**Total retained:** 186 files, 82,989,498 bytes (~79.1 MiB logical; ~80 MiB on disk).

## Active Build Prerequisites Retained in `build/`

These are NOT disposable scratch; they are actively referenced by `tests/`, `tools/`, or runtime builds:

- `build/models/SmolLM2-135M-Instruct-Q4_0.gguf` (88 MiB) and symlink `Qwen3.5-0.8B-UD-Q8_K_XL.gguf` -> `~/dev/localGGUF/`
- `build/pinned-ggml-source/` (760 KiB), `build/pinned-llama-build/` (5.5 MiB), `build/llama-*`
- `build/scratch-009g3/` (required fixture `refstep/t0/l_out-0.bin` for `test_qwen27b_block_execution_009i2a.py` and `test_qwen27b_bf16_activation_009i2a1.py`)
- `build/009i1/` (7.3 MiB), `build/009i2a1/` (601 MiB), `build/009i2a2/` (333 MiB) — referenced by 27B compatibility/activation/recurrent tests
- `build/gforth-cache-009`, `build/gforth-cache-010`, `build/gforth-cache-010b`, `build/gforth-cache-r001` — explicitly referenced by test suites and `tools/server/run-server.sh`
- `build/*.dylib`, `build/*.o`, `build/*.s`, `build/autotune/`, `build/backends/`, `build/cache/`
