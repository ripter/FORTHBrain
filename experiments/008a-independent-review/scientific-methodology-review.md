# Experiment 008 scientific methodology

## Design and baseline

The dataset contains 40 discovery prompts from 10 families, 24 development prompts from 6, and 32 held-out prompts from 8, with no family names shared across splits; each valenced family has positive/negative × label-order cells. The 12 neutral prompts are **six** facts under two label orders, not 12 independent scenarios. These are hand-authored convenience scenarios using a small number of repeated instruction templates; “unseen families” is true within this archive, not proof of random population sampling, external replication or no influence from model training.

The fallback sentiment gate is justified descriptively on this prompt set: independent replay reproduced 36/40 discovery, 22/24 dev and 28/32 held-out correct **both** as a two-label logit comparison and full-vocabulary top-1; mean valid probability masses were approximately `0.5651`, `0.5171`, `0.5596`. Accuracy is not a broad comprehension test, and order effects remain: held-out two-label accuracies are `15/16` versus `13/16`. The generosity diagnostics are a small, task-format-specific reason not to proceed with that framing, not evidence the model generally cannot comprehend generosity. The reported “92–97% Option A” reads like a frequency but these are individual conditional probabilities; the four archived A probabilities are about `92.64%`, `88.80%`, `90.63%`, `89.57%`. The hoarding example's `92.0%` is conditional on two tokens in one label ordering; the other ordering is `34.3%` generous. A “Yes/No” gate is promised in the protocol but not present in the eight archived diagnostic prompts.

## Discovery, selection, dosage and held-out evaluation

Discovery ranks 46,080 positions by the minimum absolute standardized valence difference across answer orderings times absolute correlation with the same model's output-logit difference times within-family direction consistency (`bench/run-activation-research.py:457–504`). This is a reasonable exploratory screen, but selecting extreme correlations/effect sizes creates winner's curse; output correlation is not independent semantic validation. Only 10 discovery families are available, and the raw 40×30×1536 observations were not archived, only their hash and top 24 summary rows.

The dev code tests many locations, policies and doses. The frozen primary `blk.22/e75 ADD +2.5653 ALL` is independently recoverable from the archived dev rows, using the implemented maximum-absolute-one-arm-effect rule. A comment describes “largest bidirectional swing,” but the code actually sorts individual absolute mean shifts; the distinction should be corrected. `2.5653 = 3 × 0.8551` discovery SD. `ALL` changes the same coordinate at **every prompt position**, not just one single scalar activation in the entire forward pass; a final-position-only dose response was separately explored. Three SD is an experimental perturbation, not proof of physiological/natural range or a minimal intervention.

The archived script creates the split before evaluation and chooses the primary from discovery/dev, but the protocol, dataset, results and final report all first appear together in the same Git commit. This does **not** independently establish when the protocol or held-out data were frozen, whether held-out results were inspected during development, or how many prior attempts occurred. The held-out families share templates and model/task with development; no external or prospectively sealed replication was reviewed.

## Recalculation and controls

The original archive contains aggregates, not original individual held-out observations or bootstrap draws. We therefore regenerated all 32 held-out baselines and 19 interventions, 12 neutral baselines and three interventions, and discovery/dev/generosity baselines; all **760** raw score rows are in [replay-prompt-scores.csv](replay-prompt-scores.csv). This is a fresh execution of the same Forth implementation/model, not recovery of missing original raw data. Our separate Python analysis computes paired prompt deltas, averages within families, then resamples eight family means 10,000 times with seed `0x008C0DE`.

| Fresh condition | Mean Δ positive-minus-negative logit | Family bootstrap 95% CI | Direction |
|---|---:|---|---|
| Primary e75 ADD +2.5653 ALL | −0.626304 | [−0.668589, −0.587751] | 32/32 negative |
| Opposite e75 ADD −2.5653 ALL | +0.586327 | [+0.525256, +0.642186] | 32/32 positive |
| Identity ADD 0 ALL | 0 | [0, 0] | exact |
| Actual dev runner-up e524 MUL 3 EXACT | −0.309205 | [−0.340101, −0.278302] | 31/32 negative |
| Actual dev third e801 MUL 3 EXACT | −0.082157 | [−0.099347, −0.064318] | 30/32 negative |

The reported runner-up names/operations in `REPORT.md:25,49–50` are wrong: replaying **e696 ADD +1.1076 ALL** gave `+0.052466`, not `−0.309205`; **e662 ADD −0.1566 ALL** gave `−0.005154`, not `−0.082157`. The committed dev-ranking code and reproduced held-out values identify e524/e801. The discovery of more than one sensitive coordinate is supported in this narrow task; the named e696/e662 claims and strength of a generalized “cluster” are not.

The primary's order-specific shifts were `−0.587609` and `−0.664999`; its Δ conditional positive probability was `−0.11965` and mean Δ valid mass `+0.00896`. These are probability changes, not accuracy, coherence, or off-task capability guarantees. The opposite condition's archived `directional_consistency: 0.0` uses the **primary** sign convention; it does not mean zero opposite-direction responses.

On the fresh held-out replay, the primary shifted positive and negative examples by `−0.598409` and `−0.654199` logits respectively. Full-vocabulary correct predictions went from `13/16` to `10/16` for positive examples and `15/16` to `16/16` for negative examples (28/32 to 26/32 overall). This small, non-random set illustrates an output bias and does not establish an improvement in sentiment accuracy.

The 12 random-control absolute family means independently recalculate to mean `0.0154051`, max `0.0421035`; ratios are `40.66` and `14.88`. The controls match the distribution of the top-12 *discovery layers*, not all the primary's layer (7/12 are layer 22). They are matched by each control's own SD, not by absolute dosage or activation distribution; all 12 are excluded from the top 100 discovery ranks. Comparing a highly selected candidate with 12 unselected controls is descriptive and not an exchangeable randomization test of candidate selection. Sampling uncertainty and selection bias limit the ratios.

## Confidence intervals, multiplicity and specificity

Resampling families, not four related prompts as independent observations, is the right cluster level for this design. The reported intervals and family-standardized effect sizes were exactly regenerated from the fresh paired data. Eight hand-selected families give a fragile percentile bootstrap: no model uncertainty, dataset-author uncertainty or selection uncertainty is represented, and huge `d_family` reflects small between-family SD rather than a large independent population sample.

The protocol requires Holm–Bonferroni across top tested candidates, but `bench/run-activation-research.py:697–724` merely checks whether the primary's unadjusted CI excludes zero and its **point estimate** exceeds the largest absolute control mean. No p-values or adjustment are computed. Consequently criterion 3 and `all_5_criteria_met` cannot be certified as originally declared. A separately labeled post-hoc exact sign-flip sensitivity analysis in [recalculated-statistics.json](recalculated-statistics.json) gives two-sided `p=0.0078125` per dev-ranked arm and Holm `0.0234375`, assuming independent symmetric family effects under a zero-effect null; it does **not** test superiority to random controls and cannot retroactively establish the original claim.

Neutral primary/opposite shifts (`−0.626587` / `+0.630062`) are as large as in the valenced held-out set, while prompts still request sentiment classification. This contradicts selective gating on valenced content and supports an output-label bias interpretation; neutral effects alone do not decide whether the coordinate encodes sentiment in other contexts. No alternate label synonyms, non-sentiment tasks, causal circuit dissection, multi-model replication or accuracy/perplexity preservation were tested. “Semantic specificity,” a dedicated concept neuron, general behavior/personality control and preserved unrelated behavior are unsupported.
