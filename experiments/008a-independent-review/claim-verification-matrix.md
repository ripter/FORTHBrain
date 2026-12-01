# Claim-verification matrix

Status meanings: **Supported** = supported for the stated, bounded conditions; **Partially supported** = genuine narrower evidence with an important qualification; **Unsupported** = the specific claim is contradicted or not established. “Replayed” denotes new measurements on the same model/implementation, not a new model or independent research group.

| Claim | Status | Evidence and qualification |
|---|---|---|
| Neural execution/orchestration originates in Forth | **Supported** | Inspected Forth model, tokenizer, kernels and Forth-generated AArch64; C/OS/Gforth ABI and threading facilities remain necessary infrastructure. Limited call-graph review. |
| Portable/reference and optimized quantized kernels are correct for tested inputs | **Supported** | Representative Python, C and pinned-GGML tests passed with their stated modes and tolerances; not universal correctness. |
| Q8 quantization is equivalent and yields usable results for arbitrary finite/NaN inputs | **Unsupported** | Finite Q8_1 block 2048 overflows `s` and causes NaN in a demonstrated dot; native/portable differ on NaN. See [quant-edge.log](quant-edge.log). |
| Transformer block and cached attention implement the tested SmolLM2 computation | **Supported** | Mathematical inspection plus primitive, Python, stage and full-model reference tests; one model and bounded fixtures only. |
| Legacy 007C all-portable cache test passes unchanged | **Unsupported** | Failed on current default native attention; explicit portable attention restores bit-exact agreement, without relaxing assertion. |
| Every current native attention candidate is bit-exact against portable for seq 1–3 | **Unsupported** | 007D Candidate B is exact for these fixtures, but Candidate C at seq3 differs by max `0.262371` in the archived and replayed model regression. |
| Cache validity detects all possible interactive mutations | **Unsupported** | Tracks selected XTs/Brain generation, not mutable state inside an unchanged user XT; explicit invalidation is documented. |
| Numerical replacement, activation observation, intervention and restoration work interactively | **Supported** | Existing single-session examples and tests passed; full-logit identity tested for the specified fixtures and modes. |
| Model baseline comprehends generosity broadly | **Unsupported** | The small option-order diagnostic shows format-specific bias; it does not establish general comprehension or its absence. |
| Sentiment baseline is accurate for the archived prompt set | **Supported** | Replayed 36/40, 22/24, 28/32 correct both pairwise and full-vocabulary top-1; not a broad capability guarantee. |
| Discovery/dev/held-out family names are disjoint | **Supported** | Parsed dataset; 10/6/8 valenced families and four order/valence cells each. |
| Protocol was independently preregistered and held-out never inspected | **Unsupported** | Protocol, dataset and outcomes first appear in one commit; code intent is not time-stamped independent proof. |
| Frozen e75 intervention causes held-out output-token logit changes | **Supported** | Replayed 32 paired prompts, both orders, opposite and identity controls; scope is this model/task/prompt set. |
| The claimed e696/e662 runner-up effects | **Unsupported** | They belong to e524/e801 with different operations; direct replay of reported arms contradicts the labels and values. |
| All five predeclared 008 criteria were satisfied | **Unsupported** | Required Holm–Bonferroni adjustment is absent; the coded criterion differs from protocol. |
| Effects dominate the 12 archived random-control means | **Supported** | Recalculated `40.66×` mean and `14.88×` maximum; descriptive selected-versus-unselected comparison, not a multiplicity-adjusted superiority test. |
| Family bootstrap quantifies population-wide reproducibility | **Partially supported** | Correct resampling unit and exact rerun, but only eight convenience families; percentile CI excludes selection/model/dataset uncertainty. |
| Intervention is semantically specific or preserves unrelated behavior | **Unsupported** | Neutral prompts shift comparably, synonyms and unrelated tasks are untested; valid-answer mass alone is not coherence or capability. |
| 007D reported historical medians agree with archived raw timings | **Supported** | Recomputed 118 groups from 1,630 rows; this is arithmetic verification, not fresh timing. |
| 007D C-versus-Forth microbenchmarks are matched-buffer, matched-boundary comparisons | **Unsupported** | Different Q/K/V sources, calling loops, cache and timers; timed-Forth buffer validation absent from the cited artifact. |
| 4T Forth decode is near-equivalent to an equally threaded llama engine | **Unsupported** | Headline compares 4T LM-head-only Forth with 1T llama; 4T llama and total-time results are substantially different, with distinct boundaries. |
| Full clean rebuild is documented and hermetic | **Unsupported** | Successful isolated project build required pre-existing model, Gforth/toolchain and local pinned llama source; scripts overwrite archive evidence and capture-tool commands are missing. |
| Project/model/reference licensing and provenance are completely documented | **Partially supported** | MIT/GPL/model license recognized, but exact quantizer/model URL and distribution-specific third-party notices need documentation. |
