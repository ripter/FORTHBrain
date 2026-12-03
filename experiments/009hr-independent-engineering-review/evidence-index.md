# Evidence index and incomplete investigations

## Saved evidence

The top-level logs and JSON files are the saved observations. The files in `evidence/` are the preexisting review probes or re-scoring scripts, retained for provenance. Several rely on local inputs outside this archive, as noted below.

| Saved artifact | Provenance and dependencies |
| --- | --- |
| [`state.log`](state.log) | [`evidence/state.fs`](evidence/state.fs) uses the local 0.8B GGUF through `FORTHBRAIN_QWEN35_08B` and injects faults into output projection and a convolution hook. |
| [`registry.log`](registry.log) | [`evidence/registry.fs`](evidence/registry.fs) records selection metadata before and after an unknown package lookup in the fixture registry. |
| [`delta.log`](delta.log) | [`evidence/delta-tail.py`](evidence/delta-tail.py) calls the generated native entry point with an analytically known update. The probe requires a separately built native library. |
| [`history.log`](history.log) | [`evidence/layer-history.py`](evidence/layer-history.py) uses the existing recurrent driver and the first three layer-3 outputs from the local saved 009H capture. The compared state slots are for layer 4. |
| [`captures.log`](captures.log) | [`evidence/check-captures.py`](evidence/check-captures.py) re-scores local `build/scratch-009h/discrepancy/` captures, packed bytes and logits. It reads a normalization weight from the local model and records hashes of three reference capture inputs. The raw tensors and capture buffers are not attached. |
| [`perf.log`](perf.log) | [`evidence/perf.py`](evidence/perf.py) recomputes summaries from the existing [009H.1 complete-model log](../009h1-native-recurrent/evidence/complete-model-benchmark.log) and [reference log](../009h1-native-recurrent/evidence/llama-bench-009h1.log). No new timing samples are represented. |
| [`target.json`](target.json) | [`evidence/inspect-target.py`](evidence/inspect-target.py) reads the local 27B file’s GGUF directory and metadata and compares its chat template with the repository template. The artifact contains a selected inventory and a template hash. |
| [`focused.log`](focused.log), [`backend.log`](backend.log) | Saved output from selected existing tests, including the assertion failure. |
| [`archive-check.json`](archive-check.json) | [`evidence/archive-check.py`](evidence/archive-check.py) compares tracked experiment bytes to Git at the recorded start commit and cross-checks the stored 009H.1 archive hashes. |

The generated `ssm.s` and `ssm.dylib` were excluded from the review archive. Model weights, native build output, test implementations and historical archive contents are external to this review commit.

## Incomplete investigations

| Area | Unresolved question or limit |
| --- | --- |
| Failure recovery | No coverage of other fault sites, repeated failures, concurrent callers, or recovery across all hybrid model state. No fix or acceptance run was performed. |
| Cache and registration contracts | Public reachability of direct component reset and low-level model reallocation was not established. Arbitrary hook policy tracking, SiLU interception across other paths, and post-failure architecture dispatch were not traced. |
| Native DeltaNet | The width sensitivity is demonstrated; the exact instruction-level cause, dispatcher reachability for other shapes, and broader input or hardware coverage remain open. |
| Numerical drift | No end-to-end attribution of later logit error to the identified rounding and packing differences. No broader prompt, long-context, or alternate-model parity study was completed. |
| 27B deployment | The inventory does not establish whole-file identity, complete-model reference parity, runtime memory capacity, long-context behavior, or end-to-end latency for this target. |
| Benchmark comparability | No independently controlled rerun of reference versus candidate with matched numerical mode, inputs, cache state, timing boundaries and worker configuration. The saved configurations also do not establish performance on other hardware or workloads. |
| Review coverage | Full source audit, exhaustive regressions, race analysis and independent external replication were outside this closeout. The one recorded legacy archive assertion was retained as failed; it was not modified or rerun. |
