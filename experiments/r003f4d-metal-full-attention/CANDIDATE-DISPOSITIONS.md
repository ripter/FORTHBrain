# R003.F.4D — Candidate Dispositions

| Candidate | Disposition | Evidence / reason |
|---|---|---|
| Strict integer exact f32 add/mul/fma + exact binary64 add/mul/fma | **Accepted production** | `f32-{fma,add,mul}` 0/44,000 diffs; `b64-{badd,bmul,bfma}` 0/28,000 diffs; subnormals/NaN payloads/signed zero covered |
| Guarded hardware fma fast path (finite normal inputs & normal result only, exact fallback otherwise) | **Accepted production** | Full f32-fma 0/20,000 diffs; normal-domain 0 diffs; unguarded hardware fma negative control 2,548/20,000 diffs shows the guard is required |
| Archived `sd_exp_exact_hi` polynomial helper | **Rejected for production; kept as negative-control probe** | 7/5,000 mismatches vs macOS libm/Gforth on near-boundary inputs (`exp(-228.1379336486798)`); exact port `r4d_libm_exp_bits` 0/5,000 |
| Raw C `attn_ref.c` NaN ordering/payload semantics | **Rejected as contract authority** | differs from actual ARM/native dylib and Gforth on NaN cases; qualification compares against native symbols/Gforth, production matches 0 diffs |
| Naive f32 softmax accumulation | **Rejected; negative control only** | 70 diffs on 384-element fixture vs exact binary64 accumulation |
| Reduced/split KV precision or approximate attention tier | **Rejected** | violates exact arithmetic contract and storage must be exact binary32 bit copies; no approximate production tier |
| CPU-only graph=4 (no GPU-resident attention) | **Rejected** | fails goal of moving full attention/KV off CPU; graph=3 already provides that reference path |
| Graph=4 default on Metal | **Not changed** | graph=2 remains the Metal default; graph=4 is explicit opt-in via env/flag/CLI/server. See `PROFILE-ANALYSIS.md` for measured tradeoffs; ordinary CPU stays the non-Metal default |
| 27B full attention GPU-resident across 16/16 full blocks | **Accepted, qualified** | whole-model 17/17 cases 0 diffs; `attn_blocks=160`, `attn_fallbacks=0` for 65t CLI run; waits 17→1 per forward |
| 0.8B F16 Q/K full-attention blocks on GPU | **Deferred; explicit CPU fallback** | existing F16 Q/K large projections are not in the graph=4 eligible Q8/BF16 weight types; 3/6 full blocks execute incumbent strict CPU attention, counted as `attn_fallbacks`; whole-model logits still 0 diffs |
| Custom `op-attn-cached`/`op-sigmoid-mul`/`op-rmsnorm` or legacy gate hook silently kept on GPU | **Rejected** | eligibility declines graph=4 when bindings/hooks are non-default; wrappers execute and logits match baseline (hits 16/16/2881/gate 16 on 27B; 6/6/397/6 on 0.8B) |
| Fixed-size global KV context shared across conversations | **Rejected** | per-`g4-ctx` buffers and owner state; independent-context unit suite 58/58 passes with canaries/reset/destroy isolation |
| Cross-layer combined buffer with implicit offsets | **Accepted** | per-layer byte offsets + bounded reset; canary tests show layer and slot isolation (`58/58`) |
| Host-side KV upload/download in the hot steady-state path | **Rejected** | steady-state graph=4 owns KV on GPU (`kv_uploads=0`, `kv_downloads=0` during pure graph=4 generation); CPU sync only at real ownership transitions/fallbacks |
| Bridge-level graph policy | **Rejected** | `bridge.m` remains thin interop; all selection/scheduling/taps/ownership live in Forth |
| Historical R003.F.3B llama.cpp Metal numbers as current comparator | **Rejected as same-configuration claim; retained as labelled historical context** | different engine, relaxed arithmetic and client/SSE timing class; chart labels it historical only |
| Fresh llama.cpp comparison in this assignment | **Not run** | not required to block graph=4 integration; archived historical numbers are verified against their raw source and left clearly labelled |
