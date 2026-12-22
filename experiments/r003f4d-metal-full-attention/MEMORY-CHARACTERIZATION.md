# R003.F.4D — Memory Characterization

All numbers below are measured on Apple M3 Max (128 GB unified memory) with
bounded single-process runs from `tools/run_memory_characterization.py`
(raw logs `evidence/memory-{08b,27b}-g{3,4}-ctx4096.log`, structured data
`evidence/memory-characterization.json`). Runs were sequential, one model
process at a time; model files were read-only zero-copy mappings.

## 1. Metric definitions (exact scope)

| Metric | Definition | Scope |
|---|---|---|
| `peak_rss_mib` | observed whole-process maximum resident set size from `/usr/bin/time -l` | one model process, workers=8 (0.8B) / 10 (27B), one 17-token prompt + 4 generated tokens, context capacity 4096 |
| `kv_alloc_b` | `2 * n_full * capacity * (n_kv*hd) * 4` device KV buffers | per graph=4 context (one default context) |
| `kv_populated_b` | `populated_len * (n_kv*hd) * 4 * 2` bytes of K+V corresponding to committed positions | end of the 17+4 run (20 committed positions) |
| `kv_scratch_b` | probabilities F32 + exp F64 + max F32 + cached RoPE table buffers | per graph=4 context |
| `gx_arena_b` | `gx-ctx` transient activation arena bytes | per execution context after run |
| `gx_rec_b` | persistent Conv1D-history + DeltaNet state bytes | per execution context, independent of sequence length |
| `mapped_b` | zero-copy mapped host weight bytes reported by the Metal backend | model weight mapping; **not** resident RSS |
| `copied_b` | copied GPU weight bytes reported by the Metal backend | model weights; 0 means zero-copy |

Peak RSS is not a GPU device allocator stat: GPU buffers use Apple unified
memory and may not appear as process RSS until touched; zero-copy mapped
weights likewise are not equivalent to RSS.

## 2. Measured values

| Model / graph | Peak RSS (MiB) | Mapped weights (B) | Copied (B) | `kv_alloc_b` | `kv_populated_b` | `kv_scratch_b` | `gx_arena_b` | `gx_rec_b` | Attn blocks / batch / fallbacks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0.8B graph=3 | 860.33 | 1,186,447,360 | 0 | 0 | 0 | 0 | 3,974,656 | 20,201,472 | 0 / 0 / 0 |
| 0.8B graph=4 | 866.89 | 1,186,447,360 | 0 | 100,663,296 | 81,920 | 14,681,088 | 3,974,656 | 20,201,472 | 12 / 3 / 11 |
| 27B graph=3 | 2,604.53 | 31,458,000,896 | 0 | 0 | 0 | 0 | 10,408,192 | 156,893,184 | 0 / 0 / 0 |
| 27B graph=4 | 374.97 | 31,458,000,896 | 0 | 536,870,912 | 163,840 | 39,848,960 | 10,408,192 | 156,893,184 | 64 / 16 / 0 |

Run metadata: prompt 17 tokens, generated 4 tokens, `gen_n=4`, `prompt_n=17`,
context capacity 4096, graph=3/4, workers 8/10; KV writes 60 (0.8B g4) and
320 (27B g4); KV RoPE table build 4.0–4.1 ms per context allocation. Live
buffer counts after run were 30 (graph=3) / 36 (graph=4, +6 attention/KV
buffers) and returned to `0` buffers / `0` groups on `fb-close`.

Notable observations:

- Graph=4 adds the exact KV allocation: **96 MiB** on 0.8B and **512 MiB**
  on 27B at context 4096, plus ~14.0/38.0 MiB attention scratch (exact totals
  above). Accounted graph=4 device-side bytes (KV + scratch + rec arena + gx
  arena) are **139,520,512 B (~133 MiB)** on 0.8B and **744,021,248 B
  (~710 MiB)** on 27B per context.
- Persistent recurrent state is unchanged from graph=3 (graph=4 builds on
  graph=3): 20,201,472 B on 0.8B (Conv1D 1,327,104 B + DeltaNet 18,874,368 B)
  and 156,893,184 B on 27B (5,898,240 B + 150,994,944 B).
- The 27B graph=4 observed RSS is much lower than graph=3 in this probe
  (375 MiB vs 2,605 MiB) because moving full attention to GPU changes which
  zero-copy mapped weight pages the CPU faults in during this short run; this
  is reported as observed whole-process RSS, not as a general RAM-requirement
  claim. Final quality qualification and steady-state memory should be measured
  separately for deployments with different prompt/context lengths.
- Mapped weights are identical across graph modes and remain zero-copy
  (`copied_b=0`, `weight_bufs=0`); the raw 27B mapping is ~29.3 GiB and 0.8B
  ~1.1 GiB.

## 3. Reproduction

```sh
TMPDIR=build/tmp/r003f4d XDG_CACHE_HOME=build/cache FORTHBRAIN_LIBDIR=build \
  python3 experiments/r003f4d-metal-full-attention/tools/run_memory_characterization.py
```
