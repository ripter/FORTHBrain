# R003.G.1 — Baseline Comparison (Fresh Controlled Measurements)

Rendered by `tools/recalc_summary.py` from raw `evidence/bench-*.log`, `evidence/bench-*-raw.json`, and `evidence/llamacpp-current-raw.json`.

**Scope:** Apple M3 Max 128 GiB, macOS 27.3, Gforth 1.0.2; same GGUF/prompt token IDs for all engines. Engine-internal timings are warm (2-token warmup + reset before measured request), greedy, max_new=48 (47 committed decode steps), context 4096, batch 32. Host was shared/contended during parts of the campaign (owner `llama-server` and background services present; see raw host snapshots); labels and raw min/max are preserved.

**Historical comparison is not used in this table:** llama.cpp numbers below are freshly measured with the current installed binary and the same token-ID prompts.

## Qwen3.8-27B

| Workload | Prompt | Engine | Reps | Prefill tok/s (median [min–max]) | Decode tok/s (median [min–max]) | TTFT ms | Total ms | GPU exec ms | GPU wait ms | Waits |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| w3_short | 55 | cpu_r002 | 3 | 12.10 [9.18–17.40] | 3.93 [3.63–4.01] | 4547.0 | 17510.1 | 0.0 | 0.0 | 0 |
| w3_short | 55 | metal_g2 | 3 | 24.90 [23.46–24.97] | 6.05 [4.40–6.13] | 2210.2 | 9967.6 | 6710.0 | 7762.7 | 3185 |
| w3_short | 55 | metal_g3 | 3 | 24.26 [12.87–24.26] | 4.63 [3.50–4.64] | 2268.5 | 12418.8 | 10103.4 | 10693.6 | 833 |
| w3_short | 55 | metal_g4 | 3 | 25.07 [21.94–25.08] | 4.49 [3.43–4.49] | 2194.8 | 12664.5 | 12511.7 | 12552.5 | 49 |
| card185 | 166 | cpu_r002 | 3 | 15.66 [10.36–15.68] | 3.85 [3.02–3.88] | 10599.9 | 22785.0 | 0.0 | 0.0 | 0 |
| card185 | 166 | metal_g2 | 3 | 24.72 [21.01–25.02] | 5.98 [4.94–6.05] | 6716.9 | 14500.5 | 10110.8 | 11056.9 | 3445 |
| card185 | 166 | metal_g3 | 3 | 24.25 [22.56–24.31] | 3.81 [2.55–4.75] | 6845.2 | 19684.9 | 16469.7 | 16797.1 | 901 |
| card185 | 166 | metal_g4 | 3 | 22.70 [19.56–25.52] | 3.39 [3.32–3.84] | 7312.6 | 20736.1 | 20547.0 | 20587.9 | 53 |
| long512 | 547 | cpu_r002 | 3 | 14.89 [11.39–15.17] | 3.80 [3.30–3.80] | 36740.6 | 49094.1 | 0.0 | 0.0 | 0 |
| long512 | 547 | metal_g2 | 3 | 22.66 [22.64–22.83] | 5.08 [4.69–5.51] | 24143.4 | 33398.0 | 21234.0 | 22999.3 | 4225 |
| long512 | 547 | metal_g3 | 3 | 21.29 [20.83–22.42] | 4.37 [4.22–4.54] | 25693.5 | 36453.4 | 28100.4 | 28804.8 | 1105 |
| long512 | 547 | metal_g4 | 3 | 24.43 [23.77–24.89] | 3.13 [2.70–3.15] | 22394.0 | 37421.4 | 37249.1 | 37279.1 | 65 |
| long1200 | 1352 | metal_g3 | 2 | 16.88 [15.75–18.02] | 3.20 [2.84–3.56] | 80445.2 | 95318.8 | 61553.6 | 62300.0 | 1530 |
| long1200 | 1352 | metal_g4 | 2 | 22.43 [22.43–22.44] | 1.76 [1.43–2.09] | 60267.2 | 87988.7 | 87710.7 | 87803.7 | 90 |
| w3_short | 55 | llama.cpp Metal (current) | 3 | 96.20 [90.99–99.50] | 9.34 [8.89–9.37] (internal 9.34) | 597.7 | 5626.9 | n/a | n/a | n/a |
| card185 | 166 | llama.cpp Metal (current) | 3 | 135.47 [128.84–138.14] | 8.97 [8.94–9.31] (internal 8.97) | 1244.5 | 6486.4 | n/a | n/a | n/a |
| long512 | 547 | llama.cpp Metal (current) | 3 | 171.17 [165.95–174.16] | 9.07 [8.80–9.34] (internal 9.07) | 3228.5 | 8409.7 | n/a | n/a | n/a |
| long1200 | 1352 | llama.cpp Metal (current) | 3 | 184.05 [176.75–185.36] | 9.21 [8.95–9.22] (internal 9.21) | 7385.1 | 12489.2 | n/a | n/a | n/a |

Token agreement across FORTHBrain engines: w3_short=True (1 unique/12), card185=True (1 unique/12), long512=True (1 unique/12), long1200=True (1 unique/4).

llama.cpp metadata: version `version: 1.2.0 (build 13368, commit 7b923e60a)`; git ``; flags `-ngl 999 -c 4096 -np 1 -t 10 -fa on -ctk f16 -ctv f16 --no-warmup`; prompt/generated token match: w3_short=48/48, card185=48/48, long512=26/48, long1200=48/48.

## Qwen3.5-0.8B

| Workload | Prompt | Engine | Reps | Prefill tok/s (median [min–max]) | Decode tok/s (median [min–max]) | TTFT ms | Total ms | GPU exec ms | GPU wait ms | Waits |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| w3_short | 55 | cpu_r002 | 3 | 272.26 [270.36–273.00] | 77.32 [77.05–77.85] | 203.0 | 809.9 | 0.0 | 0.0 | 0 |
| w3_short | 55 | metal_g2 | 3 | 238.24 [237.35–239.38] | 47.66 [47.22–48.25] | 231.8 | 1216.0 | 209.0 | 548.6 | 1323 |
| w3_short | 55 | metal_g3 | 3 | 199.58 [196.98–199.64] | 19.55 [19.45–19.75] | 276.5 | 2679.0 | 1276.8 | 1978.8 | 2989 |
| w3_short | 55 | metal_g4 | 3 | 199.46 [198.87–201.27] | 18.31 [18.30–18.47] | 276.7 | 2840.5 | 1468.3 | 2149.0 | 2842 |
| card185 | 166 | cpu_r002 | 3 | 262.85 [261.45–262.87] | 75.12 [74.65–75.15] | 632.5 | 1260.3 | 0.0 | 0.0 | 0 |
| card185 | 166 | metal_g2 | 3 | 226.92 [225.96–228.78] | 46.75 [46.38–47.07] | 732.4 | 1730.9 | 276.1 | 677.9 | 1431 |
| card185 | 166 | metal_g3 | 3 | 196.17 [195.38–196.31] | 19.43 [19.38–19.57] | 847.1 | 3264.9 | 1501.1 | 2287.7 | 3233 |
| card185 | 166 | metal_g4 | 3 | 199.87 [199.60–200.36] | 16.99 [16.87–17.01] | 831.4 | 3597.6 | 1906.7 | 2664.5 | 3074 |
| long512 | 547 | cpu_r002 | 3 | 226.60 [226.57–226.66] | 68.66 [68.15–68.81] | 2414.9 | 3097.8 | 0.0 | 0.0 | 0 |
| long512 | 547 | metal_g2 | 3 | 198.53 [198.28–199.31] | 44.01 [43.73–44.04] | 2756.1 | 3823.1 | 542.1 | 1167.7 | 1755 |
| long512 | 547 | metal_g3 | 3 | 178.27 [178.21–178.59] | 18.97 [18.95–19.02] | 3069.3 | 5547.5 | 2268.6 | 3305.9 | 3965 |
| long512 | 547 | metal_g4 | 3 | 184.74 [184.43–184.77] | 13.62 [13.56–13.62] | 2961.8 | 6415.9 | 3536.5 | 4513.9 | 3770 |
| w3_short | 55 | llama.cpp Metal (current) | 3 | 1380.14 [1296.47–1389.06] | 105.14 [102.98–107.03] (internal 105.12) | 43.6 | 494.4 | n/a | n/a | n/a |
| card185 | 166 | llama.cpp Metal (current) | 3 | 2823.61 [2758.16–2899.31] | 103.43 [103.15–104.75] (internal 103.41) | 62.5 | 516.4 | n/a | n/a | n/a |
| long512 | 547 | llama.cpp Metal (current) | 3 | 3699.10 [3498.16–3876.02] | 98.04 [97.41–98.37] (internal 98.03) | 151.6 | 634.2 | n/a | n/a | n/a |

Token agreement across FORTHBrain engines: w3_short=True (1 unique/12), card185=True (1 unique/12), long512=True (1 unique/12).

llama.cpp metadata: version `version: 1.2.0 (build 13368, commit 7b923e60a)`; git ``; flags `-ngl 999 -c 4096 -np 1 -t 8 -fa on -ctk f16 -ctv f16 --no-warmup`; prompt/generated token match: w3_short=11/48, card185=48/48, long512=48/48.


## Execution settings recorded for every engine

| Engine | Backend / graph | Q8_0 selector / kernel | BF16 / F16 selector | Workers | Batch | Context | Sampling | Warmup | Other |
|---|---|---|---|---:|---:|---:|---|---|---|
| `cpu_r002` | native CPU R002 (`fb-use-native`) | `forthbrain-parallel-r002-gemm` + `forthbrain-elem-on` | BF16 auto (native CPU path) | 10 (27B), 8 (0.8B) | 32 | 4096 | greedy | 2-token + `fb-reset` | reuse=0 |
| `metal_g2` | Metal `grouped`, `nocopy`, `layer-conn` | `metal-use-graph-layer`, `mt-overlay-q8` (`opt`: fused2 `s32_r1` B=1, `t8_r4_b4` B>=4, `t8_r2_b8` B<4) | `auto`, BF16 group=1 (certified a6/a6b4 for eligible M/B) | 10 (27B), 8 (0.8B) | 32 | 4096 | greedy | 2-token + `fb-reset` | reuse=0 |
| `metal_g3` | Metal `grouped`, `nocopy`, `rec-deltanet` | same `opt` Q8_0 selector | `auto`, group=1 | 10 (27B), 8 (0.8B) | 32 | 4096 | greedy | 2-token + `fb-reset` | reuse=0 |
| `metal_g4` | Metal `grouped`, `nocopy`, `attn-full` | same `opt` Q8_0 selector; strict exact attention kernels | `auto`, group=1; 27B BF16 Q/K/V + output GPU | 10 (27B), 8 (0.8B) | 32 | 4096 | greedy | 2-token + `fb-reset` | reuse=0 |
| `llama.cpp Metal (current)` | installed Homebrew `llama-server` 1.2.0 (build 13368, commit `7b923e60a`) | `-ngl 999 -c 4096 -np 1 -fa on -ctk f16 -ctv f16 --no-warmup -lv 4` | n_batch=2048, n_ubatch=512, flash_attn enabled, KV f16, GPU offload 66/66 (27B) / 25/25 (0.8B) | 10 (27B), 8 (0.8B) | 2048 / 512 ubatch | 4096 | temperature 0, top_k 1, cache_prompt false | 2-token + 55-token/8-new warmup request | fresh server per model; exact token-ID prompt array; SSE `/completion` |

## Accounting and timing boundaries

- FORTHBrain prefill/decode/TTFT/total are engine-internal wall times (`prefill_us`, `decode_us`, `ttft_us`, `total_us`) after the 2-token warmup and reset; `decode_steps = 47` for `max_new=48` (first emitted token ends prefill).
- FORTHBrain GPU execution time is the sum of Metal command-buffer `GPUStart/GPUEnd` active durations; host wait includes GPU execution and is reported separately, never added to GPU exec.
- llama.cpp `internal_prefill_tps` and `internal_predicted_tps` are llama-server `timings.prompt_per_second` / `predicted_per_second`; the table decode column shows the matched 47-step SSE committed interval (`client_committed_decode_tps`) which agrees closely with internal predicted throughput. `client_ttft_ms` is first SSE token arrival and `client_total_ms` is the complete HTTP/SSE request wall time. llama-server does not expose comparable GPU execution timestamps or blocking-sync counts (recorded as n/a).
- Prompt token IDs are the preserved arrays used by FORTHBrain and sent as an integer array to llama-server; `prompt_n` in llama timings matches the array length for every request. Generated tokens are compared per position to FORTHBrain; token divergence is recorded (27B `long512` first divergence position 21; 0.8B `w3_short` first divergence position 7) and does not imply bitwise equality between engines.
- No cross-engine claim of numerical identity is made.

## Host conditions and variability

Host snapshots were recorded before and after every run (`evidence/bench-*-raw.json`, `evidence/llamacpp-current-raw.json`, `evidence/host-campaign-summary.json`). The host was shared and at times heavily contended during the 27B campaign (owner `llama-server` ~40–44 GB RSS, OrbStack, desktop services; observed available memory 11–100 GB, memory-pressure free 17–93%, swap used 21–59 GB, load average up to 17). The 0.8B campaign saw less extreme host load (available memory 65–99 GB, load 2.3–5.5, swap ~54 GB). All CPU-bound rows are therefore labelled contended and show wide ranges (for example 27B CPU `w3_short` prefill 9.18–17.40 tok/s; CPU `long512` 11.39–15.17 tok/s). Metal GPU execution and llama.cpp GPU timings are more stable, but CPU-side attention (graph=3) and CPU R002 are exposed to this contention. The current installed llama.cpp measurements are below the archived historical R003.F.3B numbers under these conditions; historical numbers are kept separate and are not substituted for current measurements.

