# F-1 disposition: corrected

The 009I.5A.4 review identified a mismatch between the batch gate and the
cached-state signature. The gate correctly reacted to active capability,
qualification, or forwarding changes; the signature only saw the unchanged
outer execution tokens. On `e9aaaf82`, all three independent reproductions
accepted the pending token and reused nine of 16 tokens across the change.

| 0.8B mutation | Baseline → corrected reuse | Corrected gate | Corrected batch | Full logits vs fresh |
|---|---:|---|---:|---:|
| Clear Q8_0 batch capability | 9 → 0 | Not batch-capable | 1 | 0 differing bytes |
| Qualify the already-published Q8_0 raw implementation | 9 → 0 | Eligible | 8 | 0 differing bytes |
| Retarget the selected raw forwarder to an unqualified implementation | 9 → 0 | Raw tier mismatch | 1 | 0 differing bytes |
| Retarget the selected GEMV forwarder from FUSED2 to rowloop | 9 → 0 | GEMV tier mismatch | 1 | 0 differing bytes |
| Publish an incompatible raw token (existing control) | 0 → 0 | Raw tier mismatch | 1 | 0 differing bytes |
| Qualify a dormant token (unchanged active configuration) | 9 → 9 | Eligible | 7 for the 7-token suffix | 0 differing bytes |

For each changed case on the corrected source, the signature mismatched,
cached validity was false, pending continuation threw, and incremental
generation replayed all 16 tokens with reason `state-invalidated`. The fresh
process installed the same final policy before computing any prefix,
including the actual retargeted forwarder body. The unchanged case accepted
the pending token; the nine reused tokens include the eight-token seed and
the subsequently committed token.

The first three cases reproduce the original gate transitions. For the
incumbent-equivalent kernels they do not change the logits. The additional
forwarded GEMV case demonstrates the numerical failure: stale baseline
continuation differed from its own fresh rowloop run in **704,965 of
993,280 logit bytes**. The corrected replay and its independent fresh
process were byte-identical. Fresh baseline and corrected logits under the
same final configuration also agreed in all six cases.

The correction is limited to Qwen's existing state signature. It records
capabilities and binding fields, the selected targets, and the resolved
qualification of each published ABI role. It leaves eligibility rules,
dispatch, accumulator semantics, and replay control flow intact.

See [before-after-reproductions.json](before-after-reproductions.json) and
[persistent-state-validation.json](persistent-state-validation.json).
