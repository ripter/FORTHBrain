# R003.F.4D — Profile and Performance Analysis

All numbers below are rendered from `evidence/performance-summary.json`, which is recalculated independently from raw `evidence/bench-*.log` and incremental reuse logs by `tools/recalc_summary.py`. Metric definitions/scopes are in [`BENCHMARK-METHODOLOGY.md`](BENCHMARK-METHODOLOGY.md); medians are over 3 rotated sequential reps unless noted. All runs executed sequentially on Apple M3 Max under observed host background load (recorded per-run host snapshots in `bench-*-raw.json`; see §8).

## 1. Synchronization and command-buffer topology

Graph=2/graph=3 historical cadence was established in R003.F.4C.3 (27B: graph=2 65, graph=3 17 waits/forward; 0.8B: graph=2 27, graph=3 61). R003.F.4D raw logs verify every graph=3 and graph=4 run against the cadence formula `forward_calls = ceil(prompt_n/eff_b) + decode_steps`.

| Model | Workload | Tokens | g3 cmds | g3 waits | g3 waits/fwd | g4 cmds | g4 waits | g4 waits/fwd | Wait change g3→g4 | g4 attn blocks | g4 attn fallbacks | g4 kv writes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 08B | w3_short | 55 | 2989 | 2989 | 61.00 | 2842 | 2842 | 58.00 | -4.9% | 147 | 147 | 306 |
| 08B | card185 | 166 | 3233 | 3233 | 61.00 | 3074 | 3074 | 58.00 | -4.9% | 159 | 159 | 639 |
| 08B | long512 | 547 | 3965 | 3965 | 61.00 | 3770 | 3770 | 58.00 | -4.9% | 195 | 195 | 1782 |
| 27B | w3_short | 55 | 833 | 833 | 17.00 | 49 | 49 | 1.00 | -94.1% | 784 | 0 | 1632 |
| 27B | card185 | 166 | 901 | 901 | 17.00 | 53 | 53 | 1.00 | -94.1% | 848 | 0 | 3408 |
| 27B | long512 | 547 | 1105 | 1105 | 17.00 | 65 | 65 | 1.00 | -94.1% | 1040 | 0 | 9504 |
| 27B | long1200 | 1352 | 1530 | 1530 | 17.00 | 90 | 90 | 1.00 | -94.1% | 1440 | 0 | 22384 |

On 27B, graph=4 removes the 16 full-attention CPU boundaries and reduces blocking waits from **17 to 1 per forward** (**−94.1%** vs graph=3; 65→1 is −98.5% vs graph=2). Every forward is one open command buffer ending at the final logits/host boundary. On 0.8B, graph=4 reduces waits only from **61 to 58 per forward** because three F16 Q/K full-attention blocks are not graph=4-eligible and execute the exact CPU fallback; those three CPU blocks per forward are reported as `attn_fallbacks` and 3 GPU-eligible full blocks execute on GPU (`attn_blocks=3×forward_calls`).

## 2. Whole-model throughput, GPU execution and host cost

### Qwen3.8-27B — engine-internal medians

| Workload | CPU prefill / decode tok/s | g3 prefill / decode tok/s | g3 total ms | g4 prefill / decode tok/s | g4 total ms | g4 vs g3 total | g4 vs CPU total | g3 GPU exec/wait ms | g4 GPU exec/wait ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| w3_short | 18.16 / 3.52 | 24.41 / 4.81 | 12010.1 | 24.75 / 4.47 | 12759.6 | +6.2% | -22.1% | 10132.8 / 10341.7 | 12633.2 / 12646.3 |
| card185 | 6.88 / 2.17 | 20.67 / 3.51 | 21296.0 | 21.01 / 2.83 | 24520.0 | +15.1% | -46.4% | 17676.1 / 18131.4 | 24382.2 / 24400.3 |
| long512 | 9.07 / 2.94 | 20.65 / 3.87 | 37151.8 | 23.80 / 2.99 | 38680.9 | +4.1% | -50.6% | 28775.6 / 29461.6 | 38513.4 / 38541.6 |
| long1200 | 8.39 / 3.39 | 15.83 / 2.98 | 101168.8 | 19.77 / 1.65 | 96929.8 | -4.2% | -44.6% | 65167.6 / 65566.4 | 96670.2 / 96747.7 |

| Workload | CPU process real/user/sys s | g3 process real/user/sys s | g4 process real/user/sys s | CPU peak RSS MiB | g3 peak RSS MiB | g4 peak RSS MiB |
|---|---:|---:|---:|---:|---:|---:|
| w3_short | 30.0/153.0/10.4 | 19.2/11.8/4.5 | 27.9/0.2/4.3 | 28381.7 | 2608.0 | 374.7 |
| card185 | 56.6/330.5/15.7 | 31.6/19.8/6.3 | 36.3/0.3/5.3 | 28397.0 | 2606.5 | 375.1 |
| long512 | 79.8/495.1/15.1 | 51.7/29.4/6.4 | 51.2/0.3/4.3 | 28421.0 | 2650.2 | 377.1 |
| long1200 | 178.3/1350.6/13.4 | 109.3/80.6/7.4 | 103.6/0.3/4.2 | 28552.0 | 2749.4 | 377.3 |

### Qwen3.5-0.8B — engine-internal medians

| Workload | CPU prefill / decode tok/s | g3 prefill / decode tok/s | g3 total ms | g4 prefill / decode tok/s | g4 total ms | g4 vs g3 total | g4 vs CPU total | g3 GPU exec/wait ms | g4 GPU exec/wait ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| w3_short | 245.13 / 61.55 | 175.27 / 15.09 | 3424.3 | 174.80 / 14.09 | 3653.1 | +6.7% | +272.3% | 1841.2 / 2508.5 | 2079.7 / 2734.6 |
| card185 | 222.57 / 63.42 | 171.38 / 14.84 | 4138.8 | 160.01 / 12.71 | 4808.8 | +16.2% | +223.4% | 2114.8 / 2880.7 | 2687.3 / 3547.2 |
| long512 | 192.66 / 55.94 | 162.56 / 17.20 | 6585.7 | 187.03 / 10.05 | 7601.1 | +15.4% | +106.6% | 3099.8 / 3995.5 | 4542.4 / 5634.6 |

| Workload | CPU process real/user/sys s | g3 process real/user/sys s | g4 process real/user/sys s | CPU peak RSS MiB | g3 peak RSS MiB | g4 peak RSS MiB |
|---|---:|---:|---:|---:|---:|---:|
| w3_short | 1.2/7.5/0.2 | 3.9/6.2/0.6 | 4.2/6.2/0.6 | 1191.9 | 868.1 | 874.0 |
| card185 | 1.6/10.5/0.3 | 4.6/8.0/0.7 | 5.3/8.7/0.7 | 1195.2 | 870.8 | 875.6 |
| long512 | 3.8/23.6/0.6 | 7.1/14.6/1.0 | 8.1/11.8/0.8 | 1203.7 | 880.3 | 881.4 |

Peak RSS is observed whole-process maximum RSS from `/usr/bin/time -l`; it is not a device-memory counter, and GPU-only zero-copy mapped weight pages may not be resident RSS. Engine `total_ms` excludes process start/model load; process `/usr/bin/time` includes both. Graph=4 `gpu_exec_ms` includes strict attention and linear/recurrent GPU execution; `gpu_wait_ms` includes host waiting on the single final group per forward.

## 3. Graph=4 KV allocation, scratch, recurrent state and zero-copy

| Model | Engine | rec_arena B | arena B | total_gpu_b | g4 kv_alloc B | g4 kv_scratch B | g4 kv_populated B at workload | rec uploads | rec downloads | mapped B | copied B | nocopy hits | copy hits | cpu_q8_calls | arith probe |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 27B | cpu_r002 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | — |
| 27B | metal_g3 | 156893184 | 18597888 | 175491072 | 0 | 0 | 0 | 1 | 0 | 31458000896 | 0 | 71428 | 0 | 0 | yes |
| 27B | metal_g4 | 156893184 | 18597888 | 175491072 | 536870912 | 39848960 | 11460608 | 1 | 0 | 31458000896 | 0 | 78116 | 0 | 0 | yes |
| 08B | cpu_r002 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | — |
| 08B | metal_g3 | 20201472 | 6521856 | 26723328 | 0 | 0 | 0 | 1 | 0 | 1186447360 | 0 | 12864 | 0 | 0 | yes |
| 08B | metal_g4 | 20201472 | 6521856 | 26723328 | 100663296 | 14681088 | 2433024 | 1 | 0 | 1186447360 | 0 | 13266 | 0 | 0 | yes |

Graph=4 adds persistent KV buffers: **100,663,296 B (96 MiB)** for 0.8B and **536,870,912 B (512 MiB)** for 27B at context 4096, plus **14,681,088 B** / **39,848,960 B** attention scratch. These are accounted in addition to graph=3 persistent recurrent state (`gx_rec_b=20,201,472` / `156,893,184`) and `gx_arena_b`. Pure graph=4 generation keeps KV on GPU (`kv_uploads=0`, `kv_downloads=0` in benchmark logs; upload counts above note only initial state/reset accounting). Historical R003.F.4C.3 graph=2 values (65 waits/forward on 27B, 27 on 0.8B; `rec_arena_b=0`) remain unchanged; graph=2/CPU allocate no graph=4 KV.

## 4. Fast-path acceptance and fallback behavior

| Model | Engine | rec_core_gpu_layers | rec_cpu_fallbacks | g4 attn_blocks | g4 attn_fallbacks | g4 KV alloc/populated checks | waits verified | zero-copy all | arith all | live buffers/groups closed |
|---|---|---:|---:|---:|---:|---|---|---|---|---|
| 08b | cpu_r002 | 0 | 0 | 0 | 0 | n/a | yes | None | None | yes |
| 08b | metal_g3 | 990 | 990 | 0 | 0 | n/a | yes | True | True | yes |
| 08b | metal_g4 | 990 | 990 | 159 | 159 | yes | yes | True | True | yes |
| 27b | cpu_r002 | 0 | 0 | 0 | 0 | n/a | yes | None | None | yes |
| 27b | metal_g3 | 2640 | 0 | 0 | 0 | n/a | yes | True | True | yes |
| 27b | metal_g4 | 2640 | 0 | 848 | 0 | yes | yes | True | True | yes |

Representative `card185` row shown; `tools/recalc_summary.py` requires the same checks for every workload/rep. 27B graph=4 has zero full-attention CPU fallbacks (`attn_fallbacks=0`). 0.8B graph=4 reports expected CPU fallbacks for the 3 F16 Q/K full blocks per forward and is not claimed as full GPU full-attention coverage; its 3 eligible blocks execute on GPU and all logits remain exact. Graph=3 coverage (`rec_core_gpu_layers` / `rec_cpu_fallbacks`) remains unchanged from R003.F.4C.3.

## 5. Performance disposition: graph=2 default retained

The graph=4 gate is correctness/lifecycle-driven; it was not made the default. Compare the measured medians above: graph=4 eliminates almost all synchronization on 27B and improves prefill throughput relative to graph=3 on some workloads, but strict exact attention/softmax/gate kernels add GPU execution cost and 0.8B still has F16 CPU fallbacks. Inspect the `g4 vs g3 total` and `g4 vs CPU total` columns and `gpu_exec_ms`/`gpu_wait_ms`; no claim is made that graph=4 wins every workload. Graph=2 remains the Metal default and ordinary CPU remains the non-Metal default; graph=4 stays explicit opt-in.

## 6. Multi-turn reuse vs reuse-disabled contrast (27B graph=4)

| Mode | Turn | Prompt tokens | Reused | New | Full replay | Prefill ms | Total ms | Sync waits |
|---|---|---:|---:|---:|---|---:|---:|---:|
| reuse on | T1 | 166 | 0 | 166 | 1 | 6434.9 | 10.01 | 21 |
| reuse on | T2 | 194 | 181 | 13 | 0 | 676.2 | 1.17 | 3 |
| reuse on | T3 | 209 | 196 | 13 | 0 | 676.0 | 4.38 | 16 |
| reuse off | T1 | 166 | 0 | 166 | 1 | 6435.5 | 10.03 | 21 |
| reuse off | T2 | 194 | 0 | 194 | 1 | 7543.0 | 8.03 | 9 |
| reuse off | T3 | 209 | 0 | 209 | 1 | 8045.3 | 11.76 | 22 |

Checks: `turn1_tokens_equal=True`, `turn2_tokens_equal=True`, `turn3_tokens_equal=True`, `reuse_on_t2_incremental=True`, `reuse_on_t3_incremental=True`, `reuse_off_all_full=True`, `reuse_on_t2_prefill_faster=True`, `reuse_on_t3_prefill_faster=True`.
T2/T3 reuse-on prefill speedups vs reuse-off: T2 11.155× (total 6.880×), T3 11.901× (total 2.686×). Tokens match across reuse modes; reuse-on reports incremental continuation while reuse-off replays fully.

## 7. Attention scaling with prompt length

| Model | Workload | Prompt tokens | g3 prefill ms | g3 prefill tok/s | g4 prefill ms | g4 prefill tok/s | g4/g3 prefill time | g4 attn blocks |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 08B | w3_short | 55 | 313.8 | 175.27 | 314.7 | 174.80 | 1.00× | 147 |
| 08B | card185 | 166 | 968.6 | 171.38 | 1037.4 | 160.01 | 1.07× | 159 |
| 08B | long512 | 547 | 3365.0 | 162.56 | 2924.7 | 187.03 | 0.87× | 195 |
| 27B | w3_short | 55 | 2252.9 | 24.41 | 2222.5 | 24.75 | 0.99× | 784 |
| 27B | card185 | 166 | 8030.6 | 20.67 | 7902.1 | 21.01 | 0.98× | 848 |
| 27B | long512 | 547 | 26490.4 | 20.65 | 22982.2 | 23.80 | 0.87× | 1040 |
| 27B | long1200 | 1352 | 85407.5 | 15.83 | 68403.7 | 19.77 | 0.80× | 1440 |

Graph=4 attention work scales with sequence length squared for the strict score/V-accumulation loops while linear/recurrent projections scale linearly; the prefill tok/s across 55/166/547/1352 tokens shows the combined effect. The 27B graph=4 also pays strict binary64 exp/softmax normalization per attention element. No approximate attention mode was added.

## 8. Host conditions, warmup and cold first-use

Every benchmark process recorded host snapshots (`bench-{08b,27b}-raw.json`): observed system load average, swap, memory-pressure summary and busy processes are preserved rather than hidden. Some owner-operated background services (for example an idle `llama-server` mapping and an audio API process) were present on the shared host; runs were sequential and no owner process was touched. Timing medians are reported with raw min/max; outliers from memory/swap pressure are preserved in raw logs.

Graph=4 has a one-time Metal pipeline/shader first-use cost in a fresh process (27B cold CLI first request took ~18–21 s in early runs; a subsequent request in the same process showed normal warmed prefill). The benchmark driver runs a 2-token warmup followed by `fb-reset` before every measured request; cold first-use is therefore excluded from steady-state medians and documented separately. No separate `B4D_WARMUP=0` cold/vs/warm sweep was run in R003.F.4D (unlike R4C3).

## 9. Historical llama.cpp context (not a same-configuration comparator)

**HISTORICAL ONLY — R003.F.3B llama.cpp Metal baseline, not re-run in R003.F.4D** — source: `experiments/r003f3b-metal-bf16-projections/evidence/llamacpp-comparison-summary.json`; source SHA-256 `59136ff052f3b9052867c67fdb6726e871a3738c1be4f8a720041549293e6209`; cross-checked against archived R4C3 copy: `True`.

| Model | Workload | Historical llama.cpp prefill tok/s | Historical llama.cpp decode tok/s | Token match vs FB | First divergence |
|---|---|---:|---:|---:|---|
| 27b | w3_short | 124.46 | 12.29 | 48 | None |
| 27b | card185 | 170.8 | 12.3 | 48 | None |
| 27b | long512 | 201.84 | 12.27 | 26 | 21 |
| 27b | long1200 | 198.28 | 12.22 | 48 | None |
| 08b | w3_short | 1793.05 | 188.64 | 11 | 7 |
| 08b | card185 | 4411.02 | 189.0 | 48 | None |
| 08b | long512 | 5987.5 | 187.52 | 48 | None |

The historical engine used full GPU attention/DeltaNet/KV with relaxed GPU arithmetic and a client/SSE timing class; it is not re-run here and is not merged into FORTHBrain same-configuration claims. See the performance and sync-history charts (`evidence/performance-chart.svg/png`, `evidence/sync-history-chart.svg/png`).

