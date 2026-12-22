# R003.F.4C.3 — Graph=3 Production Integration Design

## 1. Mode selection and effective coverage

`FORTHBRAIN_METAL_GRAPH` (and `METAL_GRAPH` in the Makefile) selects:

| Value | Mode | Description |
|---:|---|---|
| 0 / off | `off` | R003.F.3B grouped/sync non-graph baseline |
| 1 / ffn | `ffn-chain` | R003.F.4A Q8_0 FFN chain only |
| 2 / layer / on | `layer-conn` (default) | R003.F.4B residuals + RMSNorm + layer connections |
| 3 / rec / rec-deltanet / linear-core | `rec-deltanet` | graph=2 connections + GPU-resident Conv1D/Gated DeltaNet linear core |

The ordinary CPU backend remains the default outside `FORTHBRAIN_CONFIG=metal`.
Graph=3 is explicit/opt-in; graph=2 stays the Metal default. The runtime
prints the effective mode (`metal-graph-mode$`, chat banner, `metal-stats`) and
`metal-stats` reports `rec_core_gpu_layers`, `rec_cpu_fallbacks`,
`rec_host_pre_uploads`, state transfer bytes, `rec_state_uploads/downloads`,
`rec_owner`, `rec_arena_bytes`, and `arith_probe ok/MISMATCH`; fallback does
not claim GPU coverage.

## 2. Forth ownership

- `src/batch-config.fs` already exposes portable no-op defers:
  `op-layer-pre`, `op-layer-post`, `op-final-norm`, `op-final-logits`,
  `op-graph-flush`, `op-layer-linear-core`, `op-rec-state-reset`,
  `op-rec-state-sync`, `op-rec-state-invalidate`.
- `metal-backend.fs` (Forth) owns operation binding/selection, eligibility,
  command-buffer scheduling, per-layer offsets, dependency hooks, tap
  splitting, fallback, and state ownership. `bridge.m` remains thin Objective-C
  interop (no graph logic).
- `src/qwen35-recurrent.fs` adds an unconditional portable
  `op-rec-state-sync` before the single-token CPU Conv1D/DeltaNet path (a
  no-op on CPU) so a Metal graph=3 → CPU fallback never consumes stale host
  recurrent state.
- The `op-layer-linear-core` hook is installed only in graph=3 and only
  returns true for supported model/operation bindings; a user replacement of
  `op-ssm-delta`, `op-ssm-conv`, `op-ssm-sigmoid`, `op-ssm-gate`, `op-ssm-l2`,
  `q35r-conv-hook`, `op-rmsnorm`, `op-silu-mul`, quant/vec-add or Q8
  projections declines the GPU core and executes the incumbent path.

## 3. Connected recurrent chain

When a linear layer's four pre-projections all execute on GPU (Qwen3.8-27B),
`mt-layer-pre` leaves the command buffer open with PRE0..3 (attn_qkv, z,
beta, alpha) and the residual X slot GPU-resident. `mt-layer-linear-core`
encodes on the same command buffer:

1. `ssm_sigmoid_f32_exact` (PRE2 → BETA)
2. `ssm_gate_decay_f32_exact` (PRE3 + zero-copy F32 `ssm_dt.bias`/`ssm_a` →
   G, DECAY)
3. `ssm_conv1d_silu_f32_exact` (PRE0 + persistent history at per-layer offset
   → CONV, staged CONV-NH)
4. `ssm_conv1d_commit_hist` (staged history → persistent history)
5. `ssm_l2_norm_f32_exact` (CONV → QK)
6. `ssm_delta_f32_exact` (persistent state at per-layer offset + QK + V slice
   of CONV + DECAY + BETA → SSM-ATTN)
7. `rmsnorm_head_f32_exact` (SSM-ATTN → SSM-NORM, shared `ssm_norm.weight`)
8. `silu_mul_f32_exact` (PRE1 z × SSM-NORM → GATED)

GATED remains GPU-resident. `mt-layer-post` reuses it without host upload,
encodes `ssm_out` + residual + post_attention_norm + FFN + residual on the
same open command buffer and keeps the residual stream deferred across blocks.
A 4-layer group (3 linear + 1 full-attention block) thus uses one command
buffer, syncing only at the full-attention pre-projection boundary (needed for
CPU attention) and once at the final logits.

For Qwen3.5-0.8B, gate/beta/alpha and `ssm_out` are F16 CPU-resident per scope:
`mt-layer-pre` runs its existing CPU pre-projection path, `mt-layer-linear-core`
uploads the four host pre-projection buffers and runs the GPU recurrent chain,
and `mt-layer-post` materializes GATED and the residual input back to host for
the incumbent CPU post-attention path. This is slower than graph=2 on 0.8B
(extra host boundaries) and is why graph=3 remains opt-in.

## 4. Batched / partial execution

`B` is passed from Forge caller (single token B=1, batched prefill/partial
final batches B up to 32). All slot shapes and recorder dispatches use B; the
Conv1D kernel updates history after the last token of the chunk, the DeltaNet
kernel loops `t=0..B-1` with row state in registers, and RMSNorm head rows =
`B*n_v`. Host-pre uploads and post materialization use the same B.

## 5. Taps and interventions

All ten new linear taps are wired through the existing Forth tap machinery
(`GX-TAP-PRE-CONV`, `POST-CONV`, `SSM-BETA`, `SSM-G`, `SSM-QK`, `SSM-ATTN`,
`SSM-NORM`, `SSM-GATED`): observation/intervention calls
`mt-tap-maybe-split`, which syncs only when the tap targets the current
block/position, captures the intermediate slot to host, applies SET/ADD/MUL,
re-uploads it, and reopens the command buffer. A G-tap intervention additionally
encodes `ssm_decay_from_g_exact` so decay follows the edited g. A tap on the
final GATED export may leave an empty reopened group; `mt-drop-empty-group`
releases it without submitting an empty command buffer. Legacy
`q35r-conv-hook`, `q35-ffn-act-hook` and `q35m-layer-hook` are never bypassed
(conv hook declines core eligibility; FFN/layer hooks use existing split path).

## 6. Device arithmetic capability gate

At Metal open, `probe_ftz_f32` runs the 16-case arithmetic probe (DAZ/FTZ,
contraction, reassociation, NaN canonicalization, Inf/zero, signed zero). Its
160 output words are hashed with FNV-1a and compared against the archived M3
Max signature `0x25de2457`. Mismatch sets `mt-device-arith-ok = 0` and
`mt-layer-graph-eligible?` / `mt-rec-core-eligible?` decline the certified
graph=2/3 fast paths with a diagnostic. No qualification claim is made for
untested Apple GPU generations.

## 7. User-facing selection and diagnostics

Graph=3 is explicit and opt-in on every interface:

- Environment/Makefile: `FORTHBRAIN_METAL_GRAPH=3` (or `METAL_GRAPH=3` with
  `make metal-chat ...`); graph=2 stays the Metal default, ordinary CPU stays
  the non-Metal default.
- CLI: `/graph` reports the effective mode; `/graph 3` (or `rec`,
  `rec-deltanet`) selects graph=3 with a state reset; `/graph 2|1|0` selects
  the earlier reference modes.
- Server: `--graph 3` (or `FORTHBRAIN_METAL_GRAPH=3`) canonicalizes
  `0|1|2|3|off|ffn|layer|rec|rec-deltanet|linear-core`; the startup banner
  prints `effective graph: <mode>`, weights mode, and coverage description.
- The banner, CLI stats and `metal-stats` report the effective mode rather than
  only a request; graph=3 coverage is reported by `rec_core_gpu_layers`,
  `rec_cpu_fallbacks` (nonzero for 0.8B F16 CPU boundaries), state
  uploads/downloads, `rec_arena_bytes`, zero-copy bytes and the device probe
  result. Request-stats examples in `CLI-SERVER-DEMO.md` show zero Q8 CPU
  fallbacks and exact 17-wait cadence on 27B.

## 8. Performance disposition

Measured graph=3 reduces 27B blocking waits 65→17/forward, but the GPU
Conv1D/DeltaNet compute is slower than the incumbent CPU path on the tested
workloads; graph=2 therefore remains the Metal default and graph=3 remains an
explicit qualified experimental configuration. See `PROFILE-ANALYSIS.md` and
`REPORT.md` for measured numbers, context/state memory, and tradeoffs.
