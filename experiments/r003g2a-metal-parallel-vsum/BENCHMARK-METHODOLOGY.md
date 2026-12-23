# R003.G.2A — Benchmark and Measurement Methodology

## 1. Environment and host-resource discipline

- Host: Apple M3 Max (40-core GPU, 128 GiB unified memory), macOS/Metal 4,
  Gforth 1.0.2, repository `/Users/chrisrichards/dev/FORTHBrain-public`.
- Models read-only in `~/dev/localGGUF/`:
  - Qwen3.8-27B-UD-Q8_K_XL.gguf (31,457,991,680 bytes;
    SHA-256 `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`),
  - Qwen3.5-0.8B-UD-Q8_K_XL.gguf (1,186,443,520 bytes;
    SHA-256 `167183aecc0735359970e977c21a88c7d69112be06aa5d2df27c0d2a23662805`).
- Shared host: an owner-operated `llama-server` (Qwen4-35B-A3B) was running
  throughout; it was not stopped or restarted. Host snapshots (load average,
  swap, memory-pressure free percentage, power/thermal, GPU activity,
  top CPU processes) are recorded before/after runs in the raw evidence JSON
  and logs. All timing results are shared-host measurements, not quiet-host
  guarantees.
- Large-model runs are sequential (no two FORTHBrain large-model processes
  overlap). All assignment-owned processes are recorded under
  `build/tmp/r003g2a/pids/` via `tools/bench-pids.py` and verified absent at
  completion. Temporary artifacts live under `build/tmp/r003g2a/`; shared
  cache artifacts live under `build/cache/`.
- No extra synchronization was added for profiling. The existing
  non-wrapping R003.G.1 profile bridge/timeline instrumentation was used only
  in dedicated profile runs.

## 2. Isolated kernel benchmark (Milestone 5.1)

Script: `tools/run_isolated_vsum_bench.py` →
`evidence/isolated-vsum-bench.json`, `evidence/isolated-vsum-bench.log`.

- Production shader (`metal/kernels.metal`): both
  `r4d_attn_vsum_f32_exact` (incumbent) and
  `r4d_attn_vsum_f32_exact_perdim` (optimized) compiled with
  `compile_flags = 0` (fast math off).
- Identical buffers, parameter struct, output dimensions, warmup (2) and
  repetitions (5) for both kernels; one dispatch each.
- Primary timing: synchronous single-dispatch through the production Metal
  bridge (`fbm_dispatch_offsets`), GPU time from command `GPUStartTime` /
  `GPUEndTime`; client-visible time = `command_ms` (encode+commit+wait). This
  is the same boundary for both kernels.
- Secondary timing: repeated group-encoded command buffer with a memory
  barrier between repeated kernel dispatches, adaptive repeat count targeting
  ~60 ms incumbent command GPU time (same repeat count for both kernels, 5
  samples). Reported as grouped GPU ms per dispatch.
- Shapes: 27B (`nh=24,nkv=4,hd=256`) and 0.8B (`nh=8,nkv=2,hd=256`) decode
  `B=1` at populated contexts `L ∈ {55,166,547,1352,2048}`; batched prefill
  `B=32` first chunk (`slot0=0`), `B=32` later chunk (`slot0=512`), and
  partial final batch `B=7 slot0=540` (L_max=547); production capacity stride
  4096 with poisoned tail positions and poison probability padding.
- Workgroup geometry sweep: optimized kernel dispatched with threadgroup
  shapes 32×1×1, 64×1×1, 128×1×1 (exactness checked bitwise).
- Logical bandwidth: computed from the contract's access pattern (V reads
  counted per query head per position including `nh/nkv` GQA amplification;
  probability reads and output writes counted per contract). This is
  **logical** traffic, not hardware-measured physical memory traffic (no
  privileged GPU counters used).
- Numerical agreement: full output words compared bitwise on every timed
  fixture; all cases require 0 diffs (also qualified exhaustively in
  Milestone 2).

## 3. Whole-engine benchmark (Milestone 5.2)

Script: `tools/run_whole_engine_bench.py` with
`forth/bench-driver-parallel.fs` (derived from archived R003.G.1
`bench-driver.fs`, adding vsum effective-kernel/selector/call counters) →
raw logs `evidence/bench-whole/` and structured
`evidence/whole-engine-bench.json`.

Common settings: `METAL_GRAPH=4` for graph=4 variants, `batch=32`,
`context=4096`, `greedy` sampling, `bf16=auto`, `reuse=off` (fresh replay per
measurement), 2-token warmup + `fb-reset` before the measured request,
`max_new=48` → `gen_n=48`, exact committed `decode_steps=47`
(`gen_n - 1`); 27B workers=10, 0.8B workers=8; same prompt token IDs as
R003.G.1 (`w3_short=55`, `card185=166`, `long512=547`, `long1200=1352`
tokens). CPU R002 uses native parallel r002 GEMM + native elementwise;
`r002`; Metal uses Q8 optimised `opt` + BF16 auto + native elementwise.

Configurations compared:
- `metal_g4_inc`: graph=4, `FORTHBRAIN_METAL_VSUM=incumbent`;
- `metal_g4_opt`: graph=4, `FORTHBRAIN_METAL_VSUM=optimized`;
- `cpu_r002`: native CPU R002 (graph n/a);
- `metal_g2`: Metal graph=2 (layer-conn);
- `metal_g3`: Metal graph=3 (rec-deltanet).

27B plan:
- Primary controlled comparison `metal_g4_inc` vs `metal_g4_opt`:
  3 rotated repetitions per workload (order alternates each repetition) for
  all four workloads 55/166/547/1352 prompt tokens.
- Fresh comparison points: `cpu_r002`, `metal_g2`, `metal_g3` one repetition
  on 55/166/547 prompt workloads (enough to establish graph=4 relative
  position without needlessly rerunning every configuration on every
  workload).

0.8B plan (bounded): all five configurations on 55/166/547 prompt workloads;
`metal_g4_inc`/`metal_g4_opt` two rotated repetitions, others one.

Per-run records: prefill tokens/s = `new_prompt_tokens / prefill_s` (fresh
replay => prompt tokens), committed decode tokens/s =
`decode_steps / decode_s`, TTFT (`ttft_us`), end-to-end latency (`total_us`),
prefill/decode/total ms, GPU active time (`gpu_exec_us` = sum of
command-buffer `GPUEnd-GPUStart`), blocking `sync_waits`, forward count
(`ceil(prompt/eff_b)+decode_steps`), waits per forward, KV upload/download
bytes, attention `attn_blocks`/`attn_fallbacks`, recurrent CPU fallbacks,
effective graph and vsum kernel/selector, vsum call counters, token IDs,
process wall/user/sys, peak RSS, host snapshots before/after.

Graph=4 per-run acceptance checks:
- close `live_bufs=0 live_grps=0`;
- effective graph `attn-full`;
- one vsum dispatch per GPU full-attention block (`attn_blocks`), all on the
  selected kernel, zero `vsum_fallbacks`; for 27B `attn_fallbacks=0`,
  `kv_upload_b=0`, `kv_download_b=0`, `cpu_q8_calls=0`;
- 27B `sync_waits == forward_calls` (exactly one blocking wait per ordinary
  forward).

Timing variation: per-config/workload median, min, max and all raw samples
are preserved; raw logs include WARMUP and MEASURED lines. Cross-engine
comparisons state timing class (warm engine-internal prefill/decode/total
timings; GPU active from command timeline) and configuration.

## 4. Total vsum execution time model (Milestone 5.2)

Script: `tools/model_vsum_schedule.py` → `evidence/vsum-time-model.json`.

For each workload, the graph=4 vsum dispatch schedule is derived from the
production path: prefill chunks of batch ≤32 starting at `slot0=0`, followed
by 47 committed decode steps `B=1` at `slot0=P..P+46`; one vsum per GPU
full-attention block per forward (`16` blocks for 27B; `3` GPU-eligible full
blocks for 0.8B; fallback blocks execute CPU attention and are not GPU vsum
dispatches). Every distinct `(B, slot0)` shape is timed on the production
shader for both incumbent and optimized kernels (sync GPU median, warmup 1,
reps 3), bit-compared, and weighted by its call multiplicities × layers to
obtain prefill/decode/total modeled vsum GPU times. Shares divide by the
measured whole-engine `gpu_exec_ms` from the benchmark runs. This is an
isolated-kernel schedule model, clearly distinguished from per-dispatch
hardware timestamps.

## 5. Whole-engine profile (Milestone 5.4)

Script: `tools/run_graph4_profiles_g2a.py` using the adapted R003.G.1
diagnostic bridge builder (`tools/build_profile_bridge_g2a.py`, archived
`bridge.m` read-only) and the archived `profile-driver.fs` (read-only) with
`FORTHBRAIN_METAL_VSUM` selecting incumbent/optimized. Raw logs and timeline
CSVs are under `evidence/profile/`. Categories are modeled from isolated
production-kernel times and measured KPROF dispatch counts, reconciled
against measured GPU active time; blocking waits are reported separately and
never added to GPU active. The vsum category uses the new production
schedule timings (incumbent/optimized).

## 6. Limitations

- Shared host with an active owner model service; GPU clock/thermal state and
  host contention vary. Comparisons use rotated sequential rep ordering and
  same-session controls where available; absolute values are shared-host
  ranges.
- Isolated kernel timings (sync single dispatch and grouped repeated) use
  the production bridge; client-visible time includes dispatch overhead and
  is not the metric used for whole-engine GPU-active predictions.
- Model-state and token equality are exact within the tested strict domain;
  no numerical guarantee is claimed beyond the qualified fixture/whole-model
  coverage and disclosed device limits.
- Logical bandwidth is not hardware-measured physical memory traffic.
