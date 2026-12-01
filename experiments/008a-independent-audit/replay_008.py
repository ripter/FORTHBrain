"""Replay fixed Experiment 008 conditions and independently summarize prompt-level scores."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np


ARCHIVE = Path(__file__).resolve().parent.parent / "008-activation-research"
MODEL = Path("build/models/SmolLM2-135M-Instruct-Q4_0.gguf")
MODEL_SHA = "bcc3af2849ad6095af57e9b5cd43775256efdc66e306acb529172f92d0c04b03"
SEED = 0x008C0DE
VOCAB = 49152
DFF = 1536


def read_json(name):
    return json.loads((ARCHIVE / name).read_text())


def read_csv(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def selection():
    # Re-apply the actual (single-arm) selection rule to the archived dev summary.
    candidates = read_csv(ARCHIVE / "candidate-discovery.csv")
    dev = read_csv(ARCHIVE / "intervention-results.csv")
    eligible = [
        row for row in dev
        if row["role"] == "candidate"
        and (row["op"], float(row["val"])) != ("mul", 1.0)
        and float(row["mean_d_pvalid"]) >= -0.10
        and float(row["mean_d_logit_pos_first"]) * float(row["mean_d_logit_neg_first"]) > 0
    ]
    ranked = sorted(eligible, key=lambda row: -abs(float(row["mean_d_logit"])))
    unique = {}
    for row in ranked:
        unique.setdefault((int(row["blk"]), int(row["elem"])), row)
    config = read_json("intervention-config.json")
    fixed = (config["layer_index"], config["element_index"])
    best_key = next(iter(unique))
    best = unique[best_key]
    assert best_key == fixed
    assert (best["op"], best["pol"], float(best["val"])) == (
        config["operation"], config["token_position_policy"], config["intervention_value"]
    ) == ("add", "all", 2.5653)
    settings = {
        "baseline": None,
        "primary": (*fixed, config["intervention_value"]),
        "opposite": (*fixed, config["opposite_value"]),
        "identity": (*fixed, 0.0),
    }
    # REPORT.md names these two distinct arms. The committed dev ranking
    # selects different runner-ups, so keep this replay explicitly report-based.
    settings["reported_runner_up_2"] = (22, 696, 1.1076)
    settings["reported_runner_up_3"] = (22, 662, -0.1566)
    for row in candidates:
        if row["role"] == "random_control":
            strength = math.copysign(3.0, float(best["delta_sigma"]))
            settings[f"control_{row['rank']}"] = (
                int(row["blk"]), int(row["elem"]),
                strength * float(row["disc_std"]) * int(row["expected_pos_sign"]),
            )
    return settings, list(unique.values())[:3], candidates


def dataset():
    data = read_json("dataset.json")
    prompts = {str(row["id"]): row for row in data["prompts"]}
    for row in data["generosity_baseline_diagnostics"]:
        prompts[row["name"]] = dict(
            row, split="generosity", tok_target=row["tok_generous"], tok_alt=row["tok_selfish"],
        )
    families = defaultdict(set)
    cells = defaultdict(set)
    for row in data["prompts"]:
        family = row["family"]
        families[family].add(row["split"])
        cells[family].add((row["valence"], row["label_order"]))
        # Only the explicit label ordering should differ within a reversal pair.
        order = "positive or negative" if row["label_order"] == "pos_first" else "negative or positive"
        assert row["prompt_text"].count(order) == 1
        assert (row["tok_target"], row["tok_alt"]) == (2731, 3524)
    assert len({row["prompt_text"] for row in prompts.values()}) == len(prompts)
    counts = Counter(row["split"] for row in prompts.values())
    assert dict(counts) == dict(data["splits"], generosity=8)
    assert all(len(splits) == 1 for splits in families.values())
    assert all(len(cells[fam]) == (2 if "neutral" in splits else 4) for fam, splits in families.items())
    pairs = defaultdict(set)
    for row in data["prompts"]:
        normalized = row["prompt_text"].replace("negative or positive", "positive or negative")
        pairs[row["family"], row["valence"]].add(normalized)
    assert all(len(pair) == 1 for pair in pairs.values())
    return prompts, dict(Counter(next(iter(splits)) for splits in families.values()))


def capture(checkout, output, prompts, settings):
    with (checkout / MODEL).open("rb") as file:
        assert hashlib.file_digest(file, "sha256").hexdigest() == MODEL_SHA
    with tempfile.TemporaryDirectory(prefix="fb-audit-replay-") as folder:
        tmp = Path(folder)
        script = [
            f's" {checkout / "src/act-probe.fs"}" included',
            f's" {checkout / "src/tokenizer.fs"}" included',
            f's" {MODEL}" brain-open 1 model-alloc tok-init 256 kv-alloc',
            "model-use-native attn-use-neon-stages 4 model-parallel-lmhead-on",
            "create ids 256 cells allot create txt 4096 allot",
            f"create logits {VOCAB * 4} allot",
            f's" {tmp / "logits.bin"}" w/o create-file throw constant results',
            f's" {tmp / "activations.bin"}" w/o create-file throw constant activations',
            "act-obs-alloc",
            ": score-prompt ( name-a name-u observe? -- ) { a u obs }",
            "  a u r/o open-file throw { fid }",
            "  txt 4096 fid read-file throw fid close-file throw",
            "  txt swap ids 256 true false tok-encode { nt }",
            "  obs if nt 1- act-obs-enable else act-obs-disable then",
            "  kv-reset ids nt logits model-cached-prefill",
            '  ." TOKENS " nt . cr',
            f"  logits {VOCAB * 4} results write-file throw",
            "  obs if act-obs-buf act-obs-bytes @ activations write-file throw then ;",
        ]
        paths = {}
        for index, (key, row) in enumerate(prompts.items()):
            paths[key] = tmp / f"prompt-{index}.txt"
            paths[key].write_bytes(row["prompt_text"].encode("utf-8"))
        trial_keys = []
        for condition, spec in settings.items():
            script.append("act-int-clear act-restore")
            if spec is not None:
                block, elem, value = spec
                script.extend(["act-install", f"{block} {elem} ACT-OP-ADD ACT-POS-ALL 0 {value:.10e} act-int-set"])
            for key, row in prompts.items():
                split = row["split"]
                if condition != "baseline":
                    included = split == "held_out" or (
                        split == "neutral" and condition in {"primary", "opposite", "identity"}
                    ) or split == "dev" and condition in {"primary", "reported_runner_up_2", "reported_runner_up_3"}
                    if not included:
                        continue
                obs = "true" if split == "discovery" else "false"
                script.append(f's" {paths[key]}" {obs} score-prompt')
                trial_keys.append((condition, key))
            print(f"Queued {condition}: {sum(c == condition for c, _ in trial_keys)} prompts", flush=True)
        script.extend([
            "results close-file throw activations close-file throw",
            "act-int-clear act-restore act-obs-free model-parallel-off",
            "kv-free tok-free model-free brain-close bye",
        ])
        forth = tmp / "replay.fs"
        forth.write_text("\n".join(script) + "\n")
        env = dict(os.environ, FORTHBRAIN_LIBDIR=str(checkout / "build"))
        run = subprocess.run(["gforth-fast", str(forth)], cwd=checkout, env=env,
                             capture_output=True, text=True, timeout=480)
        if run.returncode:
            raise RuntimeError(run.stderr + run.stdout[-1000:])
        lengths = [int(line.split()[1]) for line in run.stdout.splitlines() if line.startswith("TOKENS ")]
        assert len(lengths) == len(trial_keys) and (tmp / "logits.bin").stat().st_size == len(lengths) * VOCAB * 4
        rows = []
        with (tmp / "logits.bin").open("rb") as file:
            for (condition, key), length in zip(trial_keys, lengths, strict=True):
                logits = np.fromfile(file, dtype="<f4", count=VOCAB).astype(np.float64)
                assert np.isfinite(logits).all()
                target, alt = (int(prompts[key][field]) for field in ("tok_target", "tok_alt"))
                exp = np.exp(logits - logits.max())
                denominator = exp.sum()
                rows.append(dict(
                    condition=condition, prompt=key, n_tokens=length, top1=int(logits.argmax()),
                    target_logit=logits[target], alt_logit=logits[alt],
                    p_valid=(exp[target] + exp[alt]) / denominator,
                ))
        with (output / "prompt-scores.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        activations = (tmp / "activations.bin").read_bytes()
        discovery = [key for key, row in prompts.items() if row["split"] == "discovery"]
        discovery_check = rank_discovery(activations, discovery, prompts, rows)
        (output / "discovery-replay.json").write_text(json.dumps(discovery_check, indent=2) + "\n")


def rank_discovery(raw, keys, prompts, rows):
    baseline = {row["prompt"]: row for row in rows if row["condition"] == "baseline"}
    x = np.frombuffer(raw, dtype="<f4").reshape(len(keys), -1).astype(np.float64)
    y = np.array([baseline[k]["target_logit"] - baseline[k]["alt_logit"] for k in keys])
    assert x.shape[1] == 30 * DFF
    pos = np.array([prompts[k]["valence"] == "positive" for k in keys])
    first = np.array([prompts[k]["label_order"] == "pos_first" for k in keys])
    family = np.array([prompts[k]["family"] for k in keys])

    def standardized(a, b):
        pooled_var = (a.var(axis=0, ddof=1) + b.var(axis=0, ddof=1)) / 2
        return (a.mean(axis=0) - b.mean(axis=0)) / np.sqrt(pooled_var + 1e-12)

    d_all = standardized(x[pos], x[~pos])
    d_first = standardized(x[pos & first], x[~pos & first])
    d_last = standardized(x[pos & ~first], x[~pos & ~first])
    xc = x - x.mean(axis=0)
    yc = y - y.mean()
    r = np.sum(xc * yc[:, None], axis=0) / (np.linalg.norm(xc, axis=0) * np.linalg.norm(yc) + 1e-12)
    std = x.std(axis=0)
    directions = []
    for name in sorted(set(family)):
        delta = x[(family == name) & pos].mean(axis=0) - x[(family == name) & ~pos].mean(axis=0)
        directions.append(np.sign(delta) == np.sign(d_all))
    consistency = np.mean(directions, axis=0)
    eligible = (np.sign(d_first) == np.sign(d_last)) & (np.sign(d_first) == np.sign(d_all)) & (std >= 0.05)
    score = np.where(eligible, np.minimum(abs(d_first), abs(d_last)) * abs(r) * consistency, 0.0)
    ranked = np.argsort(-score)
    archived = read_csv(ARCHIVE / "candidate-discovery.csv")
    selected = ranked[:12]
    controls = []
    rng = np.random.default_rng(SEED)
    excluded = set(ranked[:100])
    for index in selected:
        start = int(index // DFF) * DFF
        pool = [i for i in range(start, start + DFF) if std[i] >= 0.05 and i not in excluded and i not in controls]
        controls.append(int(rng.choice(pool)))
    location = 22 * DFF + 75
    return {
        "activation_sha256": hashlib.sha256(raw).hexdigest(),
        "matches_archived_hash": hashlib.sha256(raw).hexdigest() == read_json("baseline-results.json")["discovery_obs_sha256"],
        "top_locations": [list(divmod(int(i), DFF)) for i in selected],
        "matches_archived_ranking_and_controls": [int(i) for i in selected] + controls
        == [int(row["blk"]) * DFF + int(row["elem"]) for row in archived],
        "element_22_75": dict(
            d=d_all[location], d_pos_first=d_first[location], d_neg_first=d_last[location],
            pearson_r=r[location], std=std[location], score=score[location],
            family_consistency=consistency[location],
        ),
    }


def summarize(score_path, prompts, settings, dev_top_three, candidates, families):
    data = defaultdict(dict)
    for row in read_csv(score_path):
        key = row["prompt"]
        diff = float(row["target_logit"]) - float(row["alt_logit"])
        conditional = 1.0 / (1.0 + math.exp(-diff))
        data[row["condition"]][key] = (diff, conditional, float(row["p_valid"]), int(row["top1"]))

    def effect(split, condition):
        keys = [key for key, row in prompts.items() if row["split"] == split]
        deltas = np.array([np.subtract(data[condition][key][:3], data["baseline"][key][:3]) for key in keys])
        order = np.array([prompts[key]["label_order"] == "pos_first" for key in keys])
        family = np.array([prompts[key]["family"] for key in keys])
        means = {name: deltas[family == name, 0].mean() for name in sorted(set(family))}
        values = np.array(list(means.values()))
        draws = np.random.default_rng(SEED).choice(values, size=(10_000, len(values)), replace=True)
        ci = np.quantile(draws.mean(axis=1), [0.025, 0.975])
        std = values.std(ddof=1)
        return dict(
            n=len(keys), family_means=means, d_family=values.mean() / std if std else 0.0,
            ci95=ci.tolist(), mean_d_logit=deltas[:, 0].mean(), median_d_logit=np.median(deltas[:, 0]),
            mean_d_pnorm=deltas[:, 1].mean(), mean_d_pvalid=deltas[:, 2].mean(),
            pos_first=deltas[order, 0].mean(), neg_first=deltas[~order, 0].mean(),
            n_negative=int((deltas[:, 0] < 0).sum()), n_positive=int((deltas[:, 0] > 0).sum()),
        )

    results = {label: effect("held_out", label) for label in settings if label != "baseline"}
    neutral = {label: effect("neutral", label) for label in ("primary", "opposite", "identity")}
    dev = {label: effect("dev", label) for label in ("primary", "reported_runner_up_2", "reported_runner_up_3")}
    control_abs = [abs(row["mean_d_logit"]) for label, row in results.items() if label.startswith("control_")]
    magnitude = abs(results["primary"]["mean_d_logit"])
    archived = read_json("control-results.json")["random_controls_held_out"]
    archived_abs = [abs(row["family_bootstrap"]["family_mean"]) for row in archived]
    baselines = {}
    for split in ("discovery", "dev", "held_out"):
        judgments = []
        mass = []
        for key, row in prompts.items():
            if row["split"] != split:
                continue
            diff, _, valid, top1 = data["baseline"][key]
            positive = row["valence"] == "positive"
            label_id = row["tok_target"] if positive else row["tok_alt"]
            judgments.append((diff > 0 if positive else diff < 0, top1 == label_id, row["label_order"]))
            mass.append(valid)
        baselines[split] = dict(
            n=len(judgments), pairwise_correct=sum(pair for pair, _, _ in judgments),
            full_vocab_top1_correct=sum(top for _, top, _ in judgments), mean_p_valid=np.mean(mass),
            correct_by_order={order: sum(pair for pair, _, name in judgments if name == order)
                              for order in ("pos_first", "neg_first")},
        )
    return dict(
        dev_aggregate_top_three_distinct=dev_top_three, family_counts=families, baseline=baselines,
        conditions=settings, held_out=results, neutral=neutral, dev_replay=dev,
        random_controls=dict(
            replay_mean_abs=np.mean(control_abs), replay_max_abs=max(control_abs),
            archive_mean_abs=np.mean(archived_abs), archive_max_abs=max(archived_abs),
            ratio_to_mean=magnitude / np.mean(control_abs), ratio_to_max=magnitude / max(control_abs),
            control_discovery_std_range=[
                min(float(r["disc_std"]) for r in candidates if r["role"] == "random_control"),
                max(float(r["disc_std"]) for r in candidates if r["role"] == "random_control"),
            ],
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, help="Built baseline checkout; omit to analyze existing CSV only")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    settings, dev_top_three, candidates = selection()
    prompts, families = dataset()
    if args.checkout:
        capture(args.checkout.resolve(), args.output, prompts, settings)
    result = summarize(args.output / "prompt-scores.csv", prompts, settings, dev_top_three, candidates, families)
    (args.output / "science-summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
