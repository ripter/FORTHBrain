# 012B — Research Backlog

**Assignment:** 012B · **Recorded:** 2026-12-15
**Source:** research-backlog routings in [`experiments/012a-adversarial-public-review/finding-disposition.md`](../012a-adversarial-public-review/finding-disposition.md).
**Status:** queued, unassigned. None of these is a commitment; each requires its own bounded assignment, host-resource check per `AGENTS.md`, and preserved raw evidence under `experiments/<new-id>/`.

| ID | Item | Source findings | Sketch |
|---|---|---|---|
| RB-1 | Isolated fresh-process RSS per engine × threads × prompt | R01, R30, R40 | Replace stage-process maxima with one fresh process per configuration; report per-cell peaks with identical thread/prompt scopes; distinguish RSS from minimum RAM / private footprint / steady-state. |
| RB-2 | Intervention specificity experiments | R09, R45, R55 family, N04 | Cross sentiment content with randomized label codes and reversed mappings, synonyms, non-sentiment uses, blind free responses; test content × intervention interaction beyond a fixed offset; state-swap/ablation/rescue; prompt-only vs final-only doses; off-task accuracy/perplexity. Larger independently-authored corpus. |
| RB-3 | BF16/BLAS counterbenchmark protocol | R10, R34, R36, R40 | Defined counterbenchmark against the unmeasured alternatives at the pin: Apple BLAS on, attached thread pool, vectorized BF16 dot path; fidelity-before-ranking (frozen tolerances, teacher-forced identical tokens, all 248,320 logits, top-k, TV/KL, perplexity; natural inputs around 8/32 boundaries, 512, 2K, near-4K, 128–512 generated steps; intervention runs separate). A tuned, quality-qualified reversal would defeat broader deployment inferences without rewriting the archived 011A observation. |
| RB-4 | Clean build manifest & attestation | R24 family | Recoverable build manifest, CMake cache, full library checksums, loaded-library paths, exact custom-C probe compile/link command (currently an unrecovered inference). |
| RB-5 | Host telemetry & balanced blocks | R32 family | Continuous load/thermal/compressor telemetry with balanced run blocks; placement evidence before attributing variance to E-cores or competing services. |
| RB-6 | Thread-pool A/B | R33 | Attached persistent pool vs disposable per-graph GGML pool vs OpenMP worker reuse; measure elapsed cost and actual core use, not source-level differences alone. |
| RB-7 | (within RB-3) | R34 | Precision-mode/dispatch measurement: actual BLAS eligibility, conversion overhead, arithmetic, and thread use for the BF16 path (~4.89 GB BF16 work/step estimate). |
| RB-8 | Second-OS/ISA portability run | R41 | Clean Linux/x86_64 (or other) run with loaded symbols, resolved words, emitted hashes, and a common full-logit oracle, to strengthen portability evidence beyond the single validated host. |
| RB-9 | Prospective preregistration | R57, R63, R45 | Pre-registered hypotheses, multiplicity correction plan, and held-out cohort before any new activation-research claim; distinct nulls (0.09375 eight-family floor vs nine unperformed held-out tests) kept separate. |
| RB-10 | Matched toolchain comparison & outside replication | R60, R77 | Matched-toolchain selection-menu comparison; independent external replication of the precise e75 result; usability/reliability comparison of the integrated workflow (open question). |
| RB-11 | Clean-install CI & endurance | R76 family | Clean-install CI, executable contributor instructions, client matrices, endurance evidence. |
| RB-12 | Roadmap gate definitions | R78 | Assessments-as-gates (not forecasts): CPU optimization/concurrency (held-out end-to-end wins including the 20.5% autotuner tuning cost), Metal/hybrid (one resident block, then parity/memory/latency with probes on/off), Qwen4/MoE, Linux Pi/embedded (Pico 2 hard capacity limit), Brainware/persistence profiles, modification/training/coordination tests. |

## Notes

- RB-3 informs 012C scoping (per R40) but does not block it.
- RB-1 supersedes nothing: the corrected observed-peak RSS wording stands until RB-1 produces isolated measurements.
- Any backlog item that touches production source follows the same 012C ground rules (clean start, committed milestones, executable probes).