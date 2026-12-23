# R003.G.1 — Whole-Engine Performance Profile (Qwen3.8-27B Metal graph=4)

All figures below are recalculated from raw profile logs in `evidence/profile/` and
isolated production-kernel timings in `evidence/isolated-kernels.json` by
`tools/build_whole_engine_profile.py`; structured output is
`evidence/whole-engine-profile.json`. Charts B and C visualize these results.

## 1. Instrumentation and invariance

The reusable profiling interface consists of:

- existing non-wrapping C-side command-buffer timeline profiler
  (`GPUStartTime/GPUEndTime`, encode/commit/wait/queue-delay/idle-gap, transfers);
- existing host-side `q35`/`q35r` stage timers;
- a diagnostic copy of the archived production bridge built by
  `tools/build_profile_bridge.py`, adding **host-only per-kernel dispatch
  counters** (pipeline-name tagging via associated object + a disabled-by-default
  counter on `fbm_group_encode` / dispatch). The archived `bridge.m` is never
  modified; the diagnostic library lives under gitignored `build/tmp/r003g1/lib/`.

Profiling invariance (`tools/run_profiling_invariance.py`,
`evidence/profiling-invariance.json`) on both models and graphs 4/2:

| Case | Logit diffs (248,320 complete) | Token diffs | cmd/dispatches/barriers equal? | Effective batch | Wall OFF → ON |
|---|---:|---:|---|---:|---|
| 27B graph=4 | 0 | 0 | 3 / 4,852 / 3,601 (identical) | 32 | 1.8607 s → 1.8620 s (+0.07%) |
| 27B graph=2 | 0 | 0 | 195 / 3,044 / identical | 32 | 1.7699 s → 1.7784 s (+0.48%) |
| 0.8B graph=4 | 0 | 0 | 290 / 1,935 / identical | 32 | 0.3713 s → 0.3748 s (+0.95%) |
| 0.8B graph=2 | 0 | 0 | 135 / 1,290 / identical | 32 | 0.2358 s → 0.2295 s (−2.7% noise) |

`exec-id`, reuse-qualified signature, effective batch (32), command buffers,
dispatches, barriers and graph chains were identical OFF vs ON in all cases;
disabled profiler produced zero records; live buffers/groups closed cleanly.
Thus the instrumentation preserves numerical output, graph topology, batching
and kernel selection. The profile bridge adds one branch + host counter update
per dispatch only when enabled; no GPU synchronization/topology change.

**CPU-profile caveat:** enabling the existing host stage timers inside the
native CPU R002 path imposed very large overhead on decode (47-step decode
wall 249 s vs normal ~12 s in this shared-host run, because `utime` is called
around many inner operations). Those CPU timer values are preserved in
`evidence/profile/27b-cpu-card185-full.log` but are **not used** for production
category attribution; CPU endpoint comparisons use uninstrumented baseline
logs. Metal profiles did not show this distortion.

## 2. Reconciliation to complete request time (27B graph=4)

Measured Metal GPU active time from command-buffer timestamps (prefill chunks
and decode forwards) and category-model sum (isolated kernel medians × measured
per-forward dispatch counts × batch/context interpolation):

| Workload | Phase | Measured GPU active ms | Modeled sum ms | Unaccounted ms | Unaccounted % |
|---|---|---:|---:|---:|---:|
| w3_short (55t) | prefill | 2,230.1 | 2,206.1 | 24.0 | +1.1% |
| w3_short | decode (7 steps) | 1,546.0 | 1,444.9 | 101.1 | +6.5% |
| card185 (166t) | prefill | 6,417.9 | 6,873.0 | −455.1 | −7.1% |
| card185 | decode (47 steps) | 11,250.8 | 10,892.4 | 358.3 | +3.2% |
| long512 (547t) | prefill | 21,943.7 | 23,344.3 | −1,400.6 | −6.4% |
| long512 | decode (7 steps) | 2,328.5 | 2,126.9 | 201.7 | +8.7% |

Positive unaccounted time is intra-command-buffer dispatch/barrier gaps,
cache/layout effects and interpolation error; negative values reflect the
synthetic-fixture isolated kernels over-estimating data-dependent strict
fallbacks (notably RMSNorm) relative to real model activations. Reconciliation
is within roughly ±9%, so the category shares are meaningful while not
pretending to be hardware counters.

Decode KPROF per-forward counts were independently verified against the
expected kernel counts on all 22 kernel families (`decode_counts_match=True`):
448 Q8_0 projections, 49 BF16 projections (48 Q/K/V + output), 129 RMSNorm,
240 quantization, 128 residual adds, 112 SwiGLU, 48 each recurrent kernels,
32 Q/K head norms, 32 RoPE, 16 each KV write/score/softmax stages/vsum/gate.

## 3. Category breakdown — 27B graph=4 (percentage of measured GPU active)

### Prefill (batched B=32 chunks; last partial chunk included)

| Category | w3_short 55t | card185 166t | long512 547t |
|---|---:|---:|---:|
| Projection: Q8_0 GEMM | 43.4% (967 ms) | 45.2% (2,901 ms) | 43.1% (9,462 ms) |
| Projection: BF16 Q/K/V | 19.8% (441 ms) | 22.9% (1,468 ms) | 20.3% (4,452 ms) |
| Shared: RMSNorm | 11.1% (246 ms) | 11.6% (744 ms) | 11.2% (2,454 ms) |
| Recurrent: DeltaNet state update | 8.9% (199 ms) | 9.3% (600 ms) | 8.9% (1,959 ms) |
| Recurrent: Conv1D + commit | 5.2% (117 ms) | 5.5% (352 ms) | 5.2% (1,140 ms) |
| Recurrent: gating/decay/sigmoid | 4.0% (89 ms) | 4.2% (268 ms) | 3.8% (824 ms) |
| Recurrent: DeltaNet output proj | 3.1% (68 ms) | 3.2% (205 ms) | 3.0% (670 ms) |
| Full attention: value accumulation | 0.7% (15 ms) | 2.2% (139 ms) | 6.8% (1,498 ms) |
| Projection: activation quantization | 0.7% | 0.8% | 0.7% |
| Full attention: softmax (max/exp/norm) | 0.1% | 0.3% | 0.9% |
| Full attention: scores | 0.1% | 0.3% | 0.9% |
| Other (recurrent norm, SwiGLU, residual, BF16 output, attention qk norm/rope/gate/kv) | ~1.5% | ~1.7% | ~1.6% |
| Shared: embedding/final-logit host handling | host residual (not GPU kernel; BF16 output projection counted above) | | |

### Decode (per-token GPU work summed over the measured request)

| Category | w3_short (55t) | card185 (166t) | long512 (547t) |
|---|---:|---:|---:|
| Projection: Q8_0 GEMV | 33.6% (519 ms) | 31.0% (3,485 ms) | 22.3% (519 ms) |
| Recurrent: gating/decay/sigmoid | 15.5% (239 ms) | 14.3% (1,608 ms) | 10.3% (239 ms) |
| Full attention: value accumulation | 4.8% (73 ms) | 13.5% (1,521 ms) | 27.9% (649 ms) |
| Projection: BF16 Q/K/V | 14.0% (216 ms) | 12.9% (1,453 ms) | 9.3% (216 ms) |
| Recurrent: DeltaNet state update | 6.1% (94 ms) | 5.6% (633 ms) | 4.0% (94 ms) |
| Recurrent: Conv1D + commit | 5.8% (89 ms) | 5.3% (600 ms) | 3.8% (89 ms) |
| Projection: BF16 output | 4.0% (62 ms) | 3.7% (413 ms) | 2.6% (62 ms) |
| Full attention: softmax | 1.1% (17 ms) | 2.5% (281 ms) | 5.3% (124 ms) |
| Full attention: scores | 0.5% (8 ms) | 0.5% (53 ms) | 0.4% (8 ms) |
| Other (recurrent output proj/norm, RMSNorm, quant, SwiGLU, residual, qk norm/rope/gate) | ~11% | remaining ~9% | remaining ~11% |

Exact per-workload per-category rows are in `evidence/whole-engine-profile.json`.
At card185 decode the complete ordered list is: Q8 GEMV 31.0%, recurrent
gating 14.3%, attention value accumulation 13.5%, BF16 Q/K/V 12.9%, DeltaNet
update 5.6%, Conv1D 5.3%, BF16 output 3.7%, softmax 2.5%, DeltaNet output
projection 2.2%, RMSNorm 1.3%, quantization 1.1%, SwiGLU 1.1%, recurrent norm
0.9%, scores 0.5%, gate 0.3%, residual 0.2%, Q/K norm 0.2%, RoPE 0.2%, KV
write 0.0%. At long512 (547t) decode, attention value accumulation is the
single largest modeled category (27.9% of measured GPU active), followed by
Q8 GEMV, recurrent gating, BF16 Q/K/V, and softmax (5.3%).

## 4. Runtime overhead and command-buffer timeline

27B graph=4 card185 full request (profile log; 53 forwards = 6 prefill + 47 decode,
one command buffer and one wait per forward):

| Field | Value |
|---|---:|
| Engine wall time | 17.855 s |
| GPU active time (`GPUStart/End`) | 17.669 s (98.9% of wall) |
| Host wait | 17.707 s (overlaps GPU; **not additive**) |
| Encode (`c_enc_us`) | 81.4 ms |
| Commit (`c_com_us`) | 0.3 ms |
| Queue delay (`c_qdelay_us`) | 31.9 ms |
| GPU idle gaps (`c_idle_gap_us`) | 173.6 ms |
| True sync overhead (encode+commit+wait-only) | 120.4 ms (0.67% of wall) |
| Command buffers / waits | 53 / 53 |
| Dispatches / explicit barriers | 85,744 / 63,643 |
| Uploads / downloads | 4.36 MB / 51.94 MB (final logits per forward) |

Blocking waits are almost entirely overlapped by useful GPU work; the dominant
time is GPU execution, not synchronization or command submission. The 53
waits are the final-logits host boundary per forward (one per forward).

## 5. Graph=3 vs graph=4 profile contrast (27B card185)

| Metric | graph=4 (attn-full) | graph=3 (rec-deltanet) |
|---|---:|---:|
| Decode wall ms | 11,408.6 | 10,241.6 |
| Prefill wall ms | 6,437.9 | 6,775.5 |
| GPU active total ms | 17,668.7 | 13,960.1 |
| GPU active decode ms | 11,250.8 | 7,973.8 |
| Host waits | 53 | 901 |
| True sync overhead ms | 120.4 | 675.6 |
| Queue delay / idle gap ms | 31.9 / 173.6 | 413.2 / 3,054.2 |
| CPU full-attention time (`q35_attn_us`, profiled) | 0 | 770.0 ms |
| Host uploads / downloads MB | 4.36 / 51.94 | 88.12 / 247.56 |

Graph=3 removes host waits (901→53) and avoids GPU attention by running full
attention on CPU, but still has higher total wall time in this fresh profile
because CPU full-attention (`q35_attn` 770 ms) and command-buffer/sync/transfer
overhead offset the lower GPU active time. Graph=4 trades host synchronization
for substantially higher strict GPU attention cost (value accumulation,
softmax, scores) — the subject of `GRAPH4-DECODE-ROOT-CAUSE.md`. Note the
profile run and baseline campaign are separate shared-host sessions; profile
absolute wall times differ modestly from the rotated baseline medians.

## 6. Qwen3.5-0.8B graph=4 profile overview

Profile pair (`08b-g4-card185-full` / prefill): card185 full wall 1.653 s
(prefill 0.809 s, decode 0.843 s), GPU active 878 ms, host wait 1.118 s,
1,218 command buffers/waits (58 per forward across 21 forwards), 8,127
dispatches, 5,124 barriers, `attn_blocks=69`, `attn_fallbacks=68`,
`rec_cpu_fallbacks=414`, uploads 135.8 MB, downloads 153.1 MB. The 58 waits
per forward (vs 27 for graph=2) come from the F16 CPU full-attention/linear
fallback boundaries; this explains why 0.8B graph=4 is slower than CPU R002
(75 tok/s decode) and graph=2 (47 tok/s). Stage timer values in the raw log
are diagnostic only; CPU fallback overhead dominates the 0.8B Metal gap.

## 7. Limitations

- Category times are estimates from isolated real-shape kernels multiplied by
  measured dispatch counts; they are not per-dispatch hardware timestamps.
- Isolated kernel medians came from a shared host with GPU state/scheduling
  variation; control probes (`q8_attn_qkv_control_start/end`) confirmed the
  final isolated run began and ended in the fast state (177.9/177.8 µs).
  Contended first-run and intermediate-state evidence is preserved in
  `evidence/isolated-kernels-contended-first-run.json` and raw logs.
- Host CPU stage-timer profiling is not representative on native CPU due
  timer overhead; CPU endpoints come from the uninstrumented baseline campaign.
- No privileged GPU clock/power/occupancy counters were used.

## 8. Reproduction

```sh
python3 experiments/r003g1-metal-performance-characterization/tools/run_profiling_invariance.py
python3 experiments/r003g1-metal-performance-characterization/tools/run_isolated_kernel_bench.py \
  --out experiments/r003g1-metal-performance-characterization/evidence/isolated-kernels.json --reps 7
python3 experiments/r003g1-metal-performance-characterization/tools/run_whole_engine_profiles.py
python3 experiments/r003g1-metal-performance-characterization/tools/build_whole_engine_profile.py
```
