#!/usr/bin/env python3
"""Independent Experiment 008 reanalysis and optional fresh, paired Forth replay.

The 008 archive contains summary statistics, not the original per-prompt held-out
measurements. This program never writes to that archive. With --checkout it saves
new per-prompt scores and recomputes family bootstrap intervals from those scores.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "008-activation-research"
MODEL = "build/models/SmolLM2-135M-Instruct-Q4_0.gguf"
MODEL_SHA256 = "bcc3af2849ad6095af57e9b5cd43775256efdc66e306acb529172f92d0c04b03"
SEED = 0x008C0DE


def read_json(name):
    return json.loads((ARCHIVE / name).read_text())


def read_csv(name):
    with (ARCHIVE / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def archived_analysis():
    dataset = read_json("dataset.json")
    rows = dataset["prompts"]
    families = defaultdict(set)
    cells = defaultdict(set)
    pairtexts = defaultdict(set)
    for row in rows:
        family = row["family"]
        families[family].add(row["split"])
        cells[family].add((row["valence"], row["label_order"]))
        pairtexts[family, row["valence"]].add(
            row["prompt_text"].replace("negative or positive", "positive or negative")
        )
    counts = Counter(row["split"] for row in rows)
    dev = read_csv("intervention-results.csv")
    valid = [
        row for row in dev
        if row["role"] == "candidate"
        and not (row["op"] == "mul" and float(row["val"]) == 1.0)
        and float(row["mean_d_pvalid"]) >= -0.10
        and float(row["mean_d_logit_pos_first"]) * float(row["mean_d_logit_neg_first"]) > 0
    ]
    valid.sort(key=lambda row: abs(float(row["mean_d_logit"])), reverse=True)
    top = []
    used = set()
    for row in valid:
        loc = (row["blk"], row["elem"])
        if loc not in used:
            top.append(row)
            used.add(loc)
    control = read_json("control-results.json")
    absolute = [abs(float(x["family_bootstrap"]["family_mean"]))
                for x in control["random_controls_held_out"]]
    primary = read_json("held-out-results.json")["frozen_primary"]["family_bootstrap"]
    gen = read_json("baseline-results.json")["generosity_rejected_evidence"]
    algebra_error = max(abs(1 / (1 + math.exp(-x["logit_diff"])) - x["p_target_norm"])
                        for x in gen)
    return {
        "prompt_counts": dict(counts),
        "family_counts": dict(Counter(next(iter(x)) for x in families.values() if len(x) == 1)),
        "family_overlap": {key: sorted(value) for key, value in families.items() if len(value) > 1},
        "reversal_pairs_identical_after_label_order_normalization": all(len(v) == 1 for v in pairtexts.values()),
        "valenced_family_has_four_cells": all(len(cells[f]) == 4 for f, s in families.items()
                                                if "neutral" not in s),
        "unique_prompt_texts": len({x["prompt_text"] for x in rows}),
        "valid_dev_distinct_locations_ranked": [
            {k: row[k] for k in ("label", "blk", "elem", "op", "pol", "val",
                                  "mean_d_logit", "mean_d_pvalid")}
            for row in top
        ],
        "archived_random_abs_mean_recalculated": float(np.mean(absolute)),
        "archived_random_abs_median_recalculated": float(np.median(absolute)),
        "archived_random_abs_max_recalculated": max(absolute),
        "primary_to_random_mean_ratio": abs(primary["family_mean"]) / float(np.mean(absolute)),
        "primary_to_random_max_ratio": abs(primary["family_mean"]) / max(absolute),
        "generosity_sigmoid_max_abs_error": algebra_error,
        "limitations": [
            "Original prompt-level held-out scores, individual family means, and bootstrap draws are not archived.",
            "Original discovery activation tensor is represented only by a SHA-256, not retained as data.",
        ],
    }, dataset, top


def specifications(top):
    primary = top[0]
    config = read_json("intervention-config.json")
    assert (int(primary["blk"]), int(primary["elem"]), primary["op"], primary["pol"],
            float(primary["val"])) == (22, 75, "add", "all", config["intervention_value"])
    specs = {
        "primary": (22, 75, "add", "all", 2.5653),
        "opposite": (22, 75, "add", "all", -2.5653),
        "identity": (22, 75, "add", "all", 0.0),
    }
    for i, row in enumerate(top[1:3], start=2):
        specs[f"actual_dev_top{i}"] = (int(row["blk"]), int(row["elem"]), row["op"],
                                       row["pol"], float(row["val"]))
    specs["report_e696"] = (22, 696, "add", "all", 1.1076)
    specs["report_e662"] = (22, 662, "add", "all", -0.1566)
    for row in read_csv("candidate-discovery.csv"):
        if row["role"] == "random_control":
            value = -3.0 * float(row["disc_std"]) * int(row["expected_pos_sign"])
            specs[f"ctrl{row['rank']}"] = (int(row["blk"]), int(row["elem"]), "add", "all", value)
    return specs


def prompt_map(dataset):
    prompts = {str(row["id"]): row for row in dataset["prompts"]}
    for i, row in enumerate(dataset["generosity_baseline_diagnostics"]):
        prompts[f"g{i}"] = dict(row, split="generosity", tok_target=row["tok_generous"],
                                tok_alt=row["tok_selfish"])
    return prompts


def capture(checkout, dataset, specs):
    model = checkout / MODEL
    with model.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == MODEL_SHA256
    prompts = prompt_map(dataset)
    op = {"add": "ACT-OP-ADD", "mul": "ACT-OP-MUL", "set": "ACT-OP-SET"}
    pol = {"all": "ACT-POS-ALL", "exact": "ACT-POS-EXACT"}
    with tempfile.TemporaryDirectory(prefix="forthbrain-review-") as temp:
        td = Path(temp)
        lines = [
            f's" {checkout / "src/act-probe.fs"}" included',
            f's" {checkout / "src/tokenizer.fs"}" included',
            f's" {model}" brain-open 1 model-alloc tok-init 256 kv-alloc',
            "4 model-parallel-lmhead-on",
            "create ids 256 cells allot create textbuf 4096 allot create logits 49152 4 * allot",
            "variable iblk variable ielem variable iop variable ipol fvariable ival",
            ": measure { a u t1 t2 -- }",
            "  a u r/o open-file throw { f }",
            "  textbuf 4096 f read-file throw { nbytes } f close-file throw",
            "  textbuf nbytes ids 256 true false tok-encode { nt }",
            "  iblk @ 0< if act-int-clear act-restore else",
            "    act-install iblk @ ielem @ iop @ ipol @ nt 1- ival f@ act-int-set then",
            "  kv-reset ids nt logits model-cached-prefill",
            "  nt . logits 49152 logits-argmax .",
            "  logits t1 4 * + sf@ { F: l1 } logits t2 4 * + sf@ { F: l2 }",
            "  logits sf@ { F: mx }",
            "  49152 1 do mx logits i 4 * + sf@ fmax to mx loop",
            "  0e { F: z } 49152 0 do logits i 4 * + sf@ mx f- fexp z f+ to z loop",
            "  l1 f. l2 f. l1 mx f- fexp z f/ f. l2 mx f- fexp z f/ f. cr ;",
        ]
        files = {}
        for key, row in prompts.items():
            files[key] = td / f"prompt-{key}.txt"
            files[key].write_text(row["prompt_text"], encoding="utf-8")
        for label, spec in [("baseline", None), *specs.items()]:
            if spec is None:
                lines.append("-1 iblk !")
            else:
                block, elem, operation, policy, value = spec
                lines.append(f"{block} iblk ! {elem} ielem ! {op[operation]} iop ! "
                             f"{pol[policy]} ipol ! {value:.10e} ival f!")
            for key, row in prompts.items():
                split = row["split"]
                if label != "baseline":
                    if split != "held_out" and not (split == "neutral" and label in
                                                     ("primary", "opposite", "identity")):
                        continue
                lines.append(f'." REC {label} {key} " s" {files[key]}" '
                             f'{row["tok_target"]} {row["tok_alt"]} measure')
        lines.append("act-int-clear act-restore model-parallel-off kv-free tok-free model-free brain-close bye")
        program = td / "replay.fs"
        program.write_text("\n".join(lines) + "\n")
        env = dict(os.environ, FORTHBRAIN_LIBDIR=str(checkout / "build"))
        result = subprocess.run(["gforth-fast", str(program)], cwd=checkout, env=env,
                                capture_output=True, text=True, timeout=900)
        if result.returncode:
            raise RuntimeError(result.stderr + "\n" + result.stdout[-4000:])
        measurements = []
        for line in result.stdout.splitlines():
            if not line.startswith("REC "):
                continue
            _, label, key, nt, top_id, l1, l2, p1, p2 = line.split()
            measurements.append({
                "condition": label, "prompt_id": key, "split": prompts[key]["split"],
                "family": prompts[key].get("family", ""),
                "label_order": prompts[key].get("label_order", ""),
                "valence": prompts[key].get("valence", ""),
                "n_tokens": int(nt), "top_id": int(top_id),
                "target_logit": float(l1), "alt_logit": float(l2),
                "target_probability": float(p1), "alt_probability": float(p2),
            })
        expected = len(prompts) + 32 * len(specs) + 12 * 3
        assert len(measurements) == expected, (len(measurements), expected, result.stderr)
        return measurements, prompts


def summarize(measurements, prompts):
    by_condition = defaultdict(dict)
    for row in measurements:
        by_condition[row["condition"]][row["prompt_id"]] = row

    def metrics(row):
        d = row["target_logit"] - row["alt_logit"]
        pnorm = 1.0 / (1.0 + math.exp(-d))
        return np.array([d, pnorm, row["target_probability"] + row["alt_probability"]])

    def effects(condition, split):
        keys = [key for key, row in prompts.items() if row["split"] == split]
        delta = np.stack([metrics(by_condition[condition][k]) - metrics(by_condition["baseline"][k])
                          for k in keys])
        family = [prompts[k]["family"] for k in keys]
        fam = {f: float(np.mean([delta[i, 0] for i, name in enumerate(family) if name == f]))
               for f in sorted(set(family))}
        a = np.array(list(fam.values()))
        rng = np.random.default_rng(SEED)
        picks = rng.integers(0, len(a), size=(10000, len(a)))
        ci = np.percentile(a[picks].mean(axis=1), [2.5, 97.5])
        summary = {
            "n_prompts": len(keys), "family_means": fam,
            "mean_logit_shift": float(np.mean(delta[:, 0])),
            "median_logit_shift": float(np.median(delta[:, 0])),
            "mean_conditional_probability_shift": float(np.mean(delta[:, 1])),
            "mean_valid_mass_shift": float(np.mean(delta[:, 2])),
            "label_order_mean_logit_shift": {
                order: float(np.mean([delta[i, 0] for i, key in enumerate(keys)
                                      if prompts[key]["label_order"] == order]))
                for order in ("pos_first", "neg_first")
            },
            "n_negative": int(np.sum(delta[:, 0] < 0)),
            "n_positive": int(np.sum(delta[:, 0] > 0)),
            "family_std_ddof1": float(np.std(a, ddof=1)),
            "family_cohens_d": float(np.mean(a) / np.std(a, ddof=1)) if np.std(a, ddof=1) else 0,
            "bootstrap_95_percentile": ci.tolist(),
        }
        if split == "held_out":
            summary["valence_strata"] = {}
            for valence in ("positive", "negative"):
                indices = [i for i, key in enumerate(keys) if prompts[key]["valence"] == valence]
                def correct(row, prompt):
                    answer = prompt["tok_target"] if valence == "positive" else prompt["tok_alt"]
                    return row["top_id"] == answer
                summary["valence_strata"][valence] = {
                    "n": len(indices),
                    "mean_logit_shift": float(np.mean(delta[indices, 0])),
                    "baseline_full_vocab_top1_correct": sum(
                        correct(by_condition["baseline"][keys[i]], prompts[keys[i]]) for i in indices),
                    "intervened_full_vocab_top1_correct": sum(
                        correct(by_condition[condition][keys[i]], prompts[keys[i]]) for i in indices),
                }
        return summary

    baselines = {}
    for split in ("discovery", "dev", "held_out"):
        keys = [key for key, row in prompts.items() if row["split"] == split]
        judgments = []
        for key in keys:
            row = by_condition["baseline"][key]
            prompt = prompts[key]
            positive = prompt["valence"] == "positive"
            d = row["target_logit"] - row["alt_logit"]
            judgments.append((d > 0 if positive else d < 0,
                              row["top_id"] == (prompt["tok_target"] if positive else prompt["tok_alt"])))
        baselines[split] = {
            "n": len(keys),
            "pairwise_correct": sum(x[0] for x in judgments),
            "full_vocabulary_top1_correct": sum(x[1] for x in judgments),
            "mean_valid_mass": float(np.mean([metrics(by_condition["baseline"][k])[2] for k in keys])),
        }
    results = {
        "baseline": baselines,
        "held_out": {label: effects(label, "held_out") for label in by_condition if label != "baseline"},
        "neutral": {label: effects(label, "neutral") for label in ("primary", "opposite", "identity")},
    }
    # Post-hoc sensitivity only. This is not the missing protocol analysis:
    # it tests a symmetric zero-effect null, not superiority to random controls.
    labels = ("primary", "actual_dev_top2", "actual_dev_top3")
    tests = []
    for label in labels:
        values = np.array(list(results["held_out"][label]["family_means"].values()))
        observed = abs(float(np.mean(values)))
        permuted = [abs(float(np.mean(values * np.array(signs))))
                    for signs in itertools.product((-1, 1), repeat=len(values))]
        p = sum(x >= observed - 1e-12 for x in permuted) / len(permuted)
        tests.append((label, p))
    adjusted = {}
    running = 0.0
    for rank, (label, p) in enumerate(sorted(tests, key=lambda x: x[1])):
        running = max(running, min(1.0, (len(tests) - rank) * p))
        adjusted[label] = running
    results["posthoc_sign_flip_sensitivity"] = {
        "method": "two-sided exact family sign flips; Holm across three fixed dev-ranked arms",
        "assumptions": "independent, symmetrically distributed family effects under the zero null",
        "not_tested": "superiority to the random-control distribution",
        "unadjusted_p": dict(tests), "holm_adjusted_p": adjusted,
    }
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkout", type=Path, help="isolated, built baseline checkout")
    parser.add_argument("--from-scores", action="store_true", help="reanalyze archived review replay CSV")
    args = parser.parse_args()
    if args.checkout and args.from_scores:
        parser.error("use --checkout or --from-scores, not both")
    report, dataset, top = archived_analysis()
    if args.checkout or args.from_scores:
        specs = specifications(top)
        if args.checkout:
            measurements, prompts = capture(args.checkout.resolve(), dataset, specs)
            with (HERE / "replay-prompt-scores.csv").open("w", newline="") as out:
                writer = csv.DictWriter(out, fieldnames=list(measurements[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(measurements)
        else:
            prompts = prompt_map(dataset)
            with (HERE / "replay-prompt-scores.csv").open(newline="") as source:
                measurements = list(csv.DictReader(source))
            for row in measurements:
                for key in ("n_tokens", "top_id"):
                    row[key] = int(row[key])
                for key in ("target_logit", "alt_logit", "target_probability", "alt_probability"):
                    row[key] = float(row[key])
        report["replay_conditions"] = specs
        report["fresh_replay"] = summarize(measurements, prompts)
    (HERE / "recalculated-statistics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"saved": str(HERE / "recalculated-statistics.json"),
                      "fresh_replay": bool(args.checkout or args.from_scores)}, indent=2))


if __name__ == "__main__":
    main()
