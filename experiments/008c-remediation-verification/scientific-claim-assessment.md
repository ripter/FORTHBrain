# Scientific claim assessment

## Exact interventions and outcomes

The archived dev sweep is sorted by the original code's individual absolute arm mean after its sign and valid-mass filters, then deduplicated by `(layer, element)`. `EXACT` applies at the designated final prompt-token position; `ALL` applies across prompt positions. Our script uses the archived dev CSV and pairs the 008A replay baseline/intervention scores by prompt ID.

| Condition | Intervention | Mean held-out Δ[logit(positive) − logit(negative)] | Evidence |
|---|---|---:|---|
| Primary | `blk.22/e75 ADD +2.5653 ALL` | `-0.6263039112` | 32/32 negative; 8 families |
| Opposite | `blk.22/e75 ADD -2.5653 ALL` | `+0.5863270760` | direction reversed |
| Identity | `blk.22/e75 ADD 0 ALL` | `0` | replay |
| Actual runner-up 2 | `blk.22/e524 MUL 3.0 EXACT` | `-0.3092048764` | 31/32 negative |
| Actual runner-up 3 | `blk.22/e801 MUL 3.0 EXACT` | `-0.0821570754` | 30/32 negative |
| Incorrectly named in 008 | `blk.22/e696 ADD +1.1076 ALL` | `+0.0524659753` | fresh 008A replay |
| Incorrectly named in 008 | `blk.22/e662 ADD -0.1566 ALL` | `-0.0051540732` | fresh 008A replay |

The neutral primary and opposite shifts are `-0.6265869141` and `+0.6300621033`, respectively, over **six neutral statements × two label orders**. Similar shifts on neutral factual prompts are consistent with a task-frame output-label bias, not evidence of sentiment-specific gating. “Unconditional” should not be generalized beyond the tested prompt/task frames. `P(valid)` is only the probability mass of two answer tokens; it does not establish coherence or preservation of unrelated abilities. Generosity figures were conditional probabilities in a few prompts, not population frequencies; promised Yes/No diagnostics were not archived.

## Multiplicity and inference

Experiment 008's implementation did not perform the protocol's Holm adjustment, despite emitting a successful five-criterion result. The public withdrawal is correct. The later, replay-based 008B calculations are **retrospective**: protocol, dataset and outcomes first appeared in one commit; original prompt-level observations and the discovery tensor were not archived. Matching aggregate replay values do not prove the original per-prompt records or an independently timed freeze.

The original code evaluated the top three distinct dev-ranked candidates on held-out data, so `m=3` is a defensible interpretation of “top tested candidates,” but the protocol did not uniquely specify family membership, test statistic, sidedness, control comparison or a separate alpha for each alternative analysis. The script's assertion that this choice was not made after inspecting p-values cannot be independently established from the one-commit archive. `m=12` is a hypothetical sensitivity bound for the 12 development-swept candidates; nine were not evaluated on held-out, so it is not a completed 12-candidate held-out analysis.

Our independently written enumeration and Holm calculation reproduce the 008B **JSON** for:

| Retrospective alternative | Adjusted p-values H1, H2, H3 |
|---|---|
| Two-sided family sign flips vs zero | `0.0234375, 0.0234375, 0.0234375` |
| Two-sided sign flips of family magnitude excess vs control mean | `0.0234375, 0.0234375, 0.0234375` |
| Same vs per-family control maximum | `0.0234375, 0.0234375, 0.140625` |
| Rank formula vs 12 controls | `0.2307692` each; the unadjusted resolution floor is `1/13` |
| Two-sided family t test, df 7 | `5.42466e-8, 7.58493e-7, 5.77629e-5` |

The first two t-test values in 008B's *erratum* (`1.07e-7`, `8.29e-7`) do not match its own JSON or our independent Student-t tail integration; the reject/non-reject decisions remain the same. The 008B Holm code uses `< 0.05` rather than conventional `<= 0.05`; this conservative equality-edge difference has no effect on these values.

Enumerating all signs is exact *conditional on its sign-flip null assumptions*, not an assumption-free test of an arbitrary zero mean. The eight convenience families are not established as independent random draws, and symmetry or a randomized sign assignment is not demonstrated. The t-test also relies on distributional and independence assumptions. The 12-control rank formula is descriptive here: dev-selected candidates and unselected random controls are not established exchangeable. Paired control magnitude contrasts answer a different question, are not selection-adjusted, and require their own sign-flip assumptions. These test families are alternatives, not a correction across all choices of tests, directions, control definitions, and analyses. None of these retrospective results certifies preregistered compliance.

## Cached-generation correction

The old 007C archive says `19/24` is the **matching prefix** for `chat_france_capital`, and full equality holds for each other 16-token prompt. The sum of prefixes, `51`, is not necessarily the number of matched positions. A fresh pinned reference capture records the two 24-token arrays in [generation-recalculated.json](generation-recalculated.json): they differ only at zero-based position 19, so `23/24` positions match in this fresh run. Together with the targeted test's exact Forth-to-uncached-reference match and its two fully matching prompts, this is `55/56` positions for the current replay, **not** a newly discovered historical count. The dynamically calculated cached-reference all-exact flag is correctly false.
