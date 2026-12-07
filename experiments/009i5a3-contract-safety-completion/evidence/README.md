# Evidence map

| Files | Observation |
|---|---|
| `before-gate.log`, `before-pool.log`, `after-pool.log` | The previous independent probes, run from the starting/fixed source snapshots. Their C5 and B2 findings and the parity/alignment/stack effects are reproduced. |
| `production-final-08b.log`, `production-final-27b.log` | Actual public prefill calls, effective batching/fallback, concrete token names, call counts and asserted complete-logit comparisons. |
| `state-*.log` | Independent-process state and byte-comparison inputs. The persistent-state record identifies the exact fresh and incremental digests. |
| `baseline-*.log`, `current-*.log`, `final-models/*.log` | Public model captures, including both prompts, the forced 27B decode, hooks, and one-worker portable controls. `final-models/` contains the captures on final source; the other `current-*` logs precede the D6 load-order fix. |
| `logits/*.bin.gz` | Distinct full little-endian FP32 vectors referenced by the parity and state records. Digests are for the decompressed 993,280 bytes; byte-identical vectors share one archive file, including existing incumbent archive vectors. |
| `lifecycle.log`, `lifecycle-token-diagnostic.log`, `lifecycle-fixed-smoke.log`, `live-lifecycle-*.log` | Component-load and public-engine load-order cases. The component probe initially revealed duplicate Q8 DEFER definitions from different include paths; the public engine's ordinary order was already working. |
| `focused.log`, `final-focused.log`, `pre-stabilization-broad*`, `broad*` | Focused controls and broad discovery. The launch before the load-order hardening was deliberately stopped (143); only the completed final discovery is used for F6. |
| `pinned-tools*.log`, `r002-*` | Pinned tooling. The initial copied dylibs still identified the pre-H001 absolute install paths and failed during libcc load. Only the scratch copies' Mach-O install IDs/signatures were relocated; text hashes are unchanged. The injected process/report mismatches intentionally report FAIL. |
| `runtime-provenance.json`, `*-native-build.json`, `*-build.log` | Exact runtime and native/reference builds. |

Raw console logs retain whitespace and error output. Selected source snapshots
and caches were temporary. No compiled binaries are part of this archive.
