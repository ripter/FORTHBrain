# R003.G.2A — Production Integration (Graph=4)

## 1. Integration structure and archive preservation

Historical experiment archives remain byte-for-byte unchanged. The integrated
production sources are additive in the new archive directory, with minimal
top-level wiring:

| Path | Role |
|---|---|
| `metal/r003g2a-vsum-kernels.metal` | New production kernel source `r4d_attn_vsum_f32_exact_perdim` |
| `metal/kernels.metal` | Assembled production shader (archived R003.F.4D shader read-only + new kernel) via `tools/assemble_kernels.py` |
| `forth/metal-full-attention-parallel.fs` | Generated graph=4 module derived from archived R003.F.4D module via `tools/assemble_production.py` (selector, dispatch geometry, pipeline teardown, stats, state-signature participation) |
| `forthbrain.fs` | Loads the new graph=4 module instead of the archived R003.F.4D module; adds `fb-gpu-vsum$`, `fb-gpu-vsum-selector$`, vsum stat accessors |
| `tools/cli/cli.fs` | `/vsum [incumbent\|optimized\|auto]` command; stats report effective vsum kernel/selector/counters |
| `tools/server/api.fs` | `--vsum` option + `FORTHBRAIN_METAL_VSUM` config; banner, request stats log, `/health`, `x_fb` JSON report `metal_vsum`/selector/counter fields |
| `Makefile` | `METAL_VSUM` passed through to `metal-chat` (`FORTHBRAIN_METAL_VSUM`) |

`bridge.m` is unchanged: no attention arithmetic, graph policy, or kernel
selection moved into Objective-C interoperability.

## 2. Kernel selection contract

Selector: `FORTHBRAIN_METAL_VSUM` (environment) / `--vsum` (server) /
`/vsum` (CLI) / Forth words `metal-use-vsum-optimized`,
`metal-use-vsum-incumbent`, `metal-use-vsum-auto` / `METAL_VSUM` (make).

Accepted values (case-sensitive, existing selector conventions):
- `optimized` / `opt` / `parallel` / `perdim` / `1` → output-parallel strict
  kernel `r4d_attn_vsum_f32_exact_perdim`, grid `(hd, B*nh, 1)`, threads
  `(32,1,1)`.
- `incumbent` / `inc` / `original` / `orig` / `exact` / `0` → original strict
  kernel `r4d_attn_vsum_f32_exact`, grid `(ceil(hd/64), B*nh, 1)`, threads
  `(32,1,1)`.
- unset / `auto` / `default` → compile-time default mode
  `MT4-VSUM-DEFAULT-MODE`. After all mandatory Milestone 4/5 correctness and
  performance gates passed, the default is **optimized** (1); the original
  remains explicitly selectable with `incumbent`/`opt`/etc. Both kernels are
  always built into the production shader; the original is retained for
  selection, regression and fallback.

Fallback rules in `g4-rec-vsum`:
- Selector incumbent always uses the original pipeline/geometry.
- Selector optimized requires:
  `B > 0`, `nh > 0`, `nkv > 0`, `nh % nkv == 0`, `0 < hd <= 65535`, and
  `mt4-pipe-vsum-opt != 0`. If any condition fails, dispatch falls back to the
  incumbent pipeline/geometry and increments `mt4-vsum-fallbacks`.
- Optimized pipeline creation is guarded (`g4-try-make-pipeline`); failure
  leaves the incumbent pipeline fully functional and selector optimized falls
  back per dispatch.
- Graph=4 eligibility remains unchanged (`hd=256`, Q8/BF16 projections,
  default operation bindings, arithmetic probe, grouped mode, no active
  custom hooks). The default Metal graph remains **graph=2**; no graph
  selection default changed.

Dispatch count is unchanged (one vsum dispatch per full-attention block);
hazards, op logging (`G4-OP-VSUM`), params struct, buffer offsets and taps are
unchanged. Only pipeline handle and grid.x differ.

## 3. Persistent state and selector switching

- Per-context GPU KV buffers, `G4-OFF-OWNER*` ownership states, recurrent
  GPU state, incremental reuse, graph/backend hooks and activation taps are
  all unchanged; no new context/global mutable state was introduced.
- `mt4-exec-id` now hashes `mt4-vsum-selector @` in addition to the prior
  execution identity. Changing the selector changes `op-backend-exec-id`,
  which participates in `q35m-sig`, `q35-sig`, `q35r-sig` and
  `arch-cache-valid?`. Thus selector changes never silently reuse cached
  state under a changed execution identity: the next incremental request
  sees invalid state and performs an explicit full replay/reset.
- `metal-set-vsum-selector` aborts any open group (`mt-group-abort`) and calls
  `fb-invalidate` (when loaded) before updating selector/effective mode. CLI
  `/vsum <value>` additionally calls `fb-reset` like `/graph`. The two
  kernels are bit-identical in the qualified strict contract, but this
  assignment deliberately treats selector changes as state-invalidating
  rather than retaining cached state across the switch; this is validated by
  the integration tests.
- Runtime operation replacement: custom `op-attn-cached`, `op-sigmoid-mul`,
  `op-rmsnorm`, `q35-attn-gate-hook` etc. continue to decline graph=4
  eligibility and execute the incumbent CPU/qualified path (`attn_fallbacks`).
- Failure recovery: mid-attention fault, KV alloc/upload/download faults,
  cancellation and exceptions still abort `gx`, invalidate KV/recurrent
  state, and recover via full replay; the new pipeline is released with the
  other pipelines in `g4-release-pipelines` before the shared library is
  released.

## 4. Runtime diagnostics

- CLI `/vsum` prints effective kernel and selector; CLI stats (`/stats`)
  prints `vsum=<effective>`, and under graph=4 also `vsum_selector`,
  `vsum_opt_calls`, `vsum_inc_calls`, `vsum_fallbacks`.
- Server banner prints `vsum: <effective> (<selector>)`; `--log-stats`
  request lines include `metal_vsum=` and `metal_vsum_selector=`; `/health`
  and `x_fb` JSON include `metal_vsum`, `metal_vsum_selector`,
  `g4_vsum_opt_calls`, `g4_vsum_inc_calls`, `g4_vsum_fallbacks`.
- Forth accessors: `metal-vsum-mode$`, `metal-vsum-selector$`,
  `fb-gpu-vsum$`, `fb-gpu-vsum-selector$`, `fb-g4-vsum-*`.
- Effective mode is updated on each `g4-rec-vsum` dispatch and on pipeline
  setup, so diagnostics reflect fallback to incumbent when it actually occurs.

## 5. Compatibility validation scope

Milestone 3 wiring is validated by:
- generated module assembly `--check`;
- CPU-only startup (no Metal load);
- synthetic graph=4 state-unit suite (`qualify-graph4-state-units.fs`,
  58/58 pass, `live_bufs=0 live_grps=0 depth=0 fdepth=0`);
- 0.8B CLI graph=4 runs with explicit incumbent and optimized selectors,
  `/vsum` reporting and counters (`vsum_opt_calls`/`inc_calls` nonzero for the
  selected mode, fallbacks 0, `attn_fallbacks` unchanged for F16 blocks);
- Milestone 4 whole-model qualification on 0.8B/27B (all logits/state/
  incremental/intervention/custom-op/failure cases) and Milestone 5
  performance measurements are recorded in their respective evidence files.
