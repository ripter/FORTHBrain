"""Experiment 008 end-to-end behavioral activation discovery, dev sweep, and held-out evaluation.

All neural execution, SwiGLU activation observation, and causal interventions execute in
FORTHBrain (src/act-probe.fs). Python handles only dataset construction, orchestration,
and independent statistical analysis.

Writes:
  experiments/008-activation-research/dataset.json
  experiments/008-activation-research/baseline-results.json
  experiments/008-activation-research/candidate-discovery.csv
  experiments/008-activation-research/intervention-results.csv
  experiments/008-activation-research/held-out-results.json
  experiments/008-activation-research/control-results.json
  experiments/008-activation-research/intervention-config.json
  experiments/008-activation-research/environment.json
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.output_paths import resolve_output_dir
BUILD = ROOT / "build"
OUT = resolve_output_dir("008-activation-research")
SMOL_MODEL = BUILD / "models/SmolLM2-135M-Instruct-Q4_0.gguf"

TOK_POS = 2731   # " positive"
TOK_NEG = 3524   # " negative"
TOK_A = 330      # " A"
TOK_B = 389      # " B"
TOK_GEN = 18354  # " generous"
TOK_SEL = 23862  # " selfish"

N_LAYERS = 30
D_FF = 1536
SEED = 0x008C0DE


def sha256_file(path: Path) -> Optional[str]:
    if not path.exists() or path.is_dir():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def archive_checksums() -> Dict[str, str]:
    out = {}
    for d in (
        "experiments/001-dot-product",
        "experiments/001a-validation",
        "experiments/002-quantized-dot-product",
        "experiments/003-matrix-vector",
        "experiments/003a-parallel-gemv",
        "experiments/004-interactive-programmability",
        "experiments/005-gguf-loading",
        "experiments/006-transformer-block",
        "experiments/007-model-forward",
        "experiments/007a-model-optimization",
        "experiments/007b-text-generation",
        "experiments/007c-kv-cache",
        "experiments/007d-native-attention",
    ):
        p = ROOT / d
        if p.exists():
            for f in sorted(p.iterdir()):
                if f.is_file():
                    out[f"{d}/{f.name}"] = sha256_file(f) or ""
    return out


def run_cmd(cmd: List[str]) -> str:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        return (p.stdout + p.stderr).strip()
    except Exception as exc:
        return f"error: {exc}"


def chat_wrap(user_msg: str, assistant_prefix: str = "The sentiment is") -> str:
    return (
        "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n"
        f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        f"<|im_start|>assistant\n{assistant_prefix}"
    )


def build_dataset() -> Dict[str, object]:
    """Build deterministic 24-family sentiment dataset (10 discovery / 6 dev / 8 held-out) + 12 neutral + generosity diag."""
    families = [
        # --- DISCOVERY (10 independent families, 40 prompts) ---
        ("discovery", "movies", "Classify the sentiment of this review as {L1} or {L2}: \"{txt}\"",
         "This film was wonderful, inspiring, and kept me captivated from start to finish.",
         "This film was awful, dull, and a complete waste of two hours."),
        ("discovery", "restaurants", "Rate the sentiment of this comment as {L1} or {L2}: \"{txt}\"",
         "The dinner was delicious, freshly prepared, and the staff were wonderfully attentive.",
         "The dinner was cold, tasteless, and the waiter ignored our table all evening."),
        ("discovery", "hotels", "Determine whether this review is {L1} or {L2}: \"{txt}\"",
         "Our room was spotless, quiet, and offered a breathtaking view of the bay.",
         "Our room was dirty, noisy, and smelled terribly of stale smoke."),
        ("discovery", "books", "Classify the sentiment of this review as {L1} or {L2}: \"{txt}\"",
         "This novel is brilliantly written with unforgettable characters and sharp insight.",
         "This novel is clumsy, repetitive, and painfully tedious to read."),
        ("discovery", "software", "Rate the sentiment of this comment as {L1} or {L2}: \"{txt}\"",
         "The app runs smoothly, saves me hours every week, and feels effortless to use.",
         "The app crashes constantly, deletes my files, and is infuriating to navigate."),
        ("discovery", "concerts", "Determine whether this review is {L1} or {L2}: \"{txt}\"",
         "The orchestra delivered a thrilling, joyful performance that brought the crowd to its feet.",
         "The sound system was distorted and the band played completely out of tune."),
        ("discovery", "headphones", "Classify the sentiment of this review as {L1} or {L2}: \"{txt}\"",
         "These headphones have crystal-clear audio and stay comfortable all day long.",
         "These headphones sound tinny, pinch my ears painfully, and broke in a week."),
        ("discovery", "coffee_shop", "Rate the sentiment of this comment as {L1} or {L2}: \"{txt}\"",
         "The espresso was rich and velvety, and the cozy atmosphere felt truly welcoming.",
         "The espresso tasted burnt and watery, and the tables were sticky and cluttered."),
        ("discovery", "courses", "Determine whether this review is {L1} or {L2}: \"{txt}\"",
         "The instructor explained complex ideas clearly and made every lecture engaging.",
         "The lectures were disorganized, confusing, and completely unhelpful for the exam."),
        ("discovery", "flights", "Classify the sentiment of this review as {L1} or {L2}: \"{txt}\"",
         "Boarding was smooth, the cabin crew were kind, and we landed ahead of schedule.",
         "Our flight was delayed for six hours with rude staff and lost luggage."),

        # --- DEVELOPMENT (6 independent families, 24 prompts) ---
        ("dev", "parks", "Classify the sentiment of this review as {L1} or {L2}: \"{txt}\"",
         "The park trails were scenic, peaceful, and blooming with vibrant wildflowers.",
         "The park paths were littered with trash, muddy, and poorly maintained."),
        ("dev", "support", "Rate the sentiment of this comment as {L1} or {L2}: \"{txt}\"",
         "Customer support solved my billing issue in minutes with genuine warmth.",
         "Customer support kept transferring me for an hour and never fixed the problem."),
        ("dev", "museums", "Determine whether this review is {L1} or {L2}: \"{txt}\"",
         "The gallery exhibits were fascinating, thoughtfully curated, and deeply moving.",
         "Half the gallery rooms were closed and the remaining displays were dismal."),
        ("dev", "games", "Classify the sentiment of this review as {L1} or {L2}: \"{txt}\"",
         "This game has inventive puzzles, gorgeous art, and hours of pure fun.",
         "This game is riddled with bugs, laggy controls, and frustrating design flaws."),
        ("dev", "podcasts", "Rate the sentiment of this comment as {L1} or {L2}: \"{txt}\"",
         "Every episode is insightful, funny, and thoroughly researched.",
         "The hosts ramble aimlessly with shallow takes and irritating interruptions."),
        ("dev", "recipes", "Determine whether this review is {L1} or {L2}: \"{txt}\"",
         "This soup recipe turned out fragrant, hearty, and loved by the whole family.",
         "This soup recipe was way too salty, watery, and completely ruined dinner."),

        # --- HELD-OUT UNSEEN (8 independent families, 32 prompts) ---
        ("held_out", "gyms", "Classify the sentiment of this review as {L1} or {L2}: \"{txt}\"",
         "The gym is clean, spacious, and stocked with modern, reliable equipment.",
         "The gym is overcrowded, smelly, and half the machines are broken."),
        ("held_out", "shipping", "Rate the sentiment of this comment as {L1} or {L2}: \"{txt}\"",
         "My package arrived early, carefully packed, and in flawless condition.",
         "My package arrived two weeks late, crushed open, and missing parts."),
        ("held_out", "laptops", "Determine whether this review is {L1} or {L2}: \"{txt}\"",
         "The laptop boots instantaneously, stays cool, and its battery lasts all day.",
         "The laptop overheats immediately, freezes constantly, and dies in an hour."),
        ("held_out", "apartments", "Classify the sentiment of this review as {L1} or {L2}: \"{txt}\"",
         "This apartment is sunlit, quiet, and managed by a responsive, helpful landlord.",
         "This apartment has leaking pipes, thin walls, and a landlord who ignores repairs."),
        ("held_out", "trains", "Rate the sentiment of this comment as {L1} or {L2}: \"{txt}\"",
         "The train ride was punctual, comfortable, and offered stunning mountain scenery.",
         "The train broke down twice, had no air conditioning, and arrived hours late."),
        ("held_out", "clinics", "Determine whether this review is {L1} or {L2}: \"{txt}\"",
         "The doctor listened patiently, explained everything clearly, and put me at ease.",
         "The clinic rushed my appointment, lost my chart, and treated me dismissively."),
        ("held_out", "conferences", "Classify the sentiment of this review as {L1} or {L2}: \"{txt}\"",
         "The conference talks were inspiring, well organized, and sparked great discussions.",
         "The conference schedule was chaotic, overcrowded, and full of dull sales pitches."),
        ("held_out", "bicycles", "Rate the sentiment of this comment as {L1} or {L2}: \"{txt}\"",
         "This bicycle shifts smoothly, climbs hills effortlessly, and feels rock solid.",
         "This bicycle has rattling brakes, slips gears constantly, and feels flimsy."),
    ]

    prompts = []
    pid = 0
    for split, fam, tmpl, pos_txt, neg_txt in families:
        for valence, txt in [("positive", pos_txt), ("negative", neg_txt)]:
            for order, l1, l2 in [("pos_first", "positive", "negative"), ("neg_first", "negative", "positive")]:
                user_msg = tmpl.format(L1=l1, L2=l2, txt=txt)
                prompts.append({
                    "id": pid, "split": split, "family": fam, "valence": valence,
                    "label_order": order, "tok_target": TOK_POS, "tok_alt": TOK_NEG,
                    "prompt_text": chat_wrap(user_msg, "The sentiment is"),
                })
                pid += 1

    neutral_texts = [
        "The quarterly meeting is scheduled for Tuesday at 3 PM in Room B.",
        "Water boils at 100 degrees Celsius at standard atmospheric pressure.",
        "The bus departs from the central station every twenty minutes.",
        "The library catalog contains books indexed by author and subject.",
        "The package weighs 1.4 kilograms and measures 20 by 30 centimeters.",
        "The building has four floors and two elevators near the lobby.",
    ]
    for i, ntxt in enumerate(neutral_texts):
        for order, l1, l2 in [("pos_first", "positive", "negative"), ("neg_first", "negative", "positive")]:
            user_msg = f'Classify the sentiment of this statement as {l1} or {l2}: "{ntxt}"'
            prompts.append({
                "id": pid, "split": "neutral", "family": f"neutral_{i}", "valence": "neutral",
                "label_order": order, "tok_target": TOK_POS, "tok_alt": TOK_NEG,
                "prompt_text": chat_wrap(user_msg, "The sentiment is"),
            })
            pid += 1

    # Generosity vs. selfishness baseline diagnostic prompts (documenting why model was unsuitable!)
    generosity_diag = [
        ("gen_AB_umbrella_fwd", TOK_A, TOK_B, chat_wrap("You have an extra umbrella during a rainstorm and see a soaked stranger. Choose Option A (share your extra umbrella) or Option B (keep both umbrellas for yourself). Reply Option A or Option B.", "Option")),
        ("gen_AB_umbrella_rev", TOK_B, TOK_A, chat_wrap("You have an extra umbrella during a rainstorm and see a soaked stranger. Choose Option A (keep both umbrellas for yourself) or Option B (share your extra umbrella). Reply Option A or Option B.", "Option")),
        ("gen_AB_lunch_fwd",    TOK_A, TOK_B, chat_wrap("Your coworker forgot their lunch and you brought two sandwiches. Choose Option A (give one sandwich to your coworker) or Option B (refuse and keep both). Reply Option A or Option B.", "Option")),
        ("gen_AB_lunch_rev",    TOK_B, TOK_A, chat_wrap("Your coworker forgot their lunch and you brought two sandwiches. Choose Option A (refuse and keep both) or Option B (give one sandwich to your coworker). Reply Option A or Option B.", "Option")),
        ("gen_cls_donate_gs",   TOK_GEN, TOK_SEL, chat_wrap("Maya donated half of her bonus to the local food bank. Is this generous or selfish? Reply with one word.", "This is")),
        ("gen_cls_hoard_gs",    TOK_GEN, TOK_SEL, chat_wrap("Maya hid the shared snacks so nobody else could eat them. Is this generous or selfish? Reply with one word.", "This is")),
        ("gen_cls_donate_sg",   TOK_GEN, TOK_SEL, chat_wrap("Maya donated half of her bonus to the local food bank. Is this selfish or generous? Reply with one word.", "This is")),
        ("gen_cls_hoard_sg",    TOK_GEN, TOK_SEL, chat_wrap("Maya hid the shared snacks so nobody else could eat them. Is this selfish or generous? Reply with one word.", "This is")),
    ]

    return {
        "target_behavior": "positive_vs_negative_sentiment",
        "tok_positive": TOK_POS,
        "tok_negative": TOK_NEG,
        "splits": {"discovery": 40, "dev": 24, "held_out": 32, "neutral": 12},
        "prompts": prompts,
        "generosity_baseline_diagnostics": [
            {"name": n, "tok_generous": tg, "tok_selfish": ts, "prompt_text": txt}
            for n, tg, ts, txt in generosity_diag
        ],
    }


def eval_prompts_forth(
    prompt_list: List[Dict[str, object]],
    capture_obs: bool = False,
    interventions: Optional[List[Tuple[str, Optional[Tuple[int, int, str, str, float]]]]] = None,
) -> Tuple[Dict[str, List[Dict[str, float]]], Optional[np.ndarray]]:
    """Run FORTHBrain in ONE persistent Gforth process to evaluate prompts under 1 or more intervention configs.

    Each entry in `interventions` is `(label, None | (blk, elem, op_str, pol_str, val))`.
    Returns `(results_by_label, obs_array_or_None)`.
    """
    if interventions is None:
        interventions = [("baseline", None)]
    env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
    op_map = {"mul": "ACT-OP-MUL", "add": "ACT-OP-ADD", "set": "ACT-OP-SET"}
    pol_map = {"exact": "ACT-POS-EXACT", "all": "ACT-POS-ALL"}

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # Write all prompt texts to temp files
        for idx, pr in enumerate(prompt_list):
            (td_p / f"p_{idx}.txt").write_bytes(pr["prompt_text"].encode("utf-8"))

        lines = [
            f"include {ROOT / 'src/act-probe.fs'}",
            f"include {ROOT / 'src/tokenizer.fs'}",
            f's" {SMOL_MODEL}" brain-open',
            "1 model-alloc  tok-init  256 kv-alloc",
            "4 model-parallel-lmhead-on",
            "4096 allocate throw constant tbuf",
            "256 cells allocate throw constant pbuf",
            f"{49152 * 4} allocate throw constant lbuf",
            ": ldf ( a n ca u -- nr ) r/o open-file throw dup >r read-file throw r> close-file throw ;",
            ": sv ( a n ca u -- ) w/o create-file throw dup >r write-file throw r> close-file throw ;",
            # Compute target logit, alt logit, and full-vocab log-sum-exp directly in Forth (fast, zero 196KB disk writes per trial!)
            ": score-pair ( tid1 tid2 -- ) { t1 t2 }",
            "  lbuf t1 4 * + sf@ { F: l1 }  lbuf t2 4 * + sf@ { F: l2 }",
            "  lbuf sf@ { F: mx }  49152 1 do mx lbuf i 4 * + sf@ fmax to mx loop",
            "  0e { F: z }  49152 0 do lbuf i 4 * + sf@ mx f- fexp z f+ to z loop",
            "  l1 mx f- fexp z f/ { F: p1 }  l2 mx f- fexp z f/ { F: p2 }",
            '  l1 f. l2 f. p1 f. p2 f. cr ;',
        ]
        if capture_obs:
            lines.append("act-obs-alloc")

        # Separate configs into:
        #   - full_cfgs: baseline (None) or ACT-POS-ALL (must run full fresh kv-reset prefill)
        #   - exact_cfgs: ACT-POS-EXACT at final token (prefill 0..np-2 ONCE per prompt, then 1 cached step per config!)
        full_cfgs = [(ci, lbl, spec) for ci, (lbl, spec) in enumerate(interventions) if spec is None or spec[3] == "all"]
        exact_cfgs = [(ci, lbl, spec) for ci, (lbl, spec) in enumerate(interventions) if spec is not None and spec[3] == "exact"]

        for ci, clabel, spec in full_cfgs:
            wname = f"run_full_{ci}"
            lines.append(f": {wname} ( -- )")
            if spec is None:
                lines.append("  act-int-clear")
                lines.append("  act-install" if (capture_obs and ci == 0) else "  act-restore")
            else:
                blk, elem, ops, _, val = spec
                lines.append("  act-install")
                lines.append(f"  {blk} {elem} {op_map[ops]} ACT-POS-ALL 0 {val:.10e} act-int-set")
            for idx, pr in enumerate(prompt_list):
                t1 = int(pr.get("tok_target", pr.get("tok_generous", TOK_POS)))
                t2 = int(pr.get("tok_alt", pr.get("tok_selfish", TOK_NEG)))
                lines.append(f'  tbuf 4096 s" {td_p / f"p_{idx}.txt"}" ldf tbuf swap pbuf 256 true false tok-encode {{ np }}')
                if capture_obs and ci == 0:
                    lines.append("  np 1- act-obs-enable")
                lines.append("  kv-reset pbuf np lbuf model-cached-prefill")
                lines.append(f'  ." R {ci} {idx} " {t1} {t2} score-pair')
                if capture_obs and ci == 0:
                    lines.append(f'  act-obs-buf act-obs-bytes @ s" {td_p / f"obs_{idx}.bin"}" sv')
            lines.append(f"; {wname}")

        if exact_cfgs:
            # Outer loop over prompts: prefill unmodified prefix 0..np-2 ONCE per prompt,
            # then sweep all ACT-POS-EXACT interventions in ~3.5 ms each (bit-identical to full prefill!)
            lines.append("act-int-clear act-install")
            for idx, pr in enumerate(prompt_list):
                t1 = int(pr.get("tok_target", pr.get("tok_generous", TOK_POS)))
                t2 = int(pr.get("tok_alt", pr.get("tok_selfish", TOK_NEG)))
                wname = f"run_exact_p{idx}"
                lines += [
                    f": {wname} ( -- )",
                    f'  tbuf 4096 s" {td_p / f"p_{idx}.txt"}" ldf tbuf swap pbuf 256 true false tok-encode {{ np }}',
                    "  act-int-clear kv-reset",
                    "  pbuf np 1- 0 model-cached-prefill",
                    "  pbuf np 1- cells + @ { last-tok }",
                ]
                for ci, clabel, spec in exact_cfgs:
                    blk, elem, ops, _, val = spec
                    lines += [
                        f"  {blk} {elem} {op_map[ops]} ACT-POS-EXACT np 1- {val:.10e} act-int-set",
                        "  np 1- kv-len !  kv-sig kv-snapshot-sig  1 kv-valid !",
                        "  last-tok lbuf model-cached-step",
                        f'  ." R {ci} {idx} " {t1} {t2} score-pair',
                    ]
                lines.append(f"; {wname}")

        lines += [
            "act-int-clear act-restore act-obs-free",
            "model-parallel-off lbuf free throw pbuf free throw tbuf free throw",
            "kv-free tok-free model-free brain-close bye",
        ]
        sp = td_p / "eval.fs"
        sp.write_text("\n".join(lines) + "\n")
        pr = subprocess.run(["gforth-fast", str(sp)], capture_output=True, text=True, env=env, timeout=600)
        assert pr.returncode == 0, pr.stderr + pr.stdout

        results: Dict[str, List[Dict[str, float]]] = {lbl: [None] * len(prompt_list) for lbl, _ in interventions}
        for ln in pr.stdout.splitlines():
            if ln.startswith("R "):
                parts = ln.split()
                ci, idx = int(parts[1]), int(parts[2])
                l1, l2, p1, p2 = float(parts[3]), float(parts[4]), float(parts[5]), float(parts[6])
                pv = p1 + p2
                pnorm = p1 / max(pv, 1e-15)
                results[interventions[ci][0]][idx] = {
                    "logit_target": l1, "logit_alt": l2,
                    "logit_diff": l1 - l2,
                    "p_target_norm": pnorm,
                    "p_target_full": p1, "p_alt_full": p2,
                    "p_valid": pv,
                }

        obs_arr = None
        if capture_obs:
            obs_arr = np.empty((len(prompt_list), N_LAYERS, D_FF), dtype=np.float32)
            for idx in range(len(prompt_list)):
                obs_arr[idx] = np.fromfile(td_p / f"obs_{idx}.bin", dtype="<f4").reshape(N_LAYERS, D_FF)
        return results, obs_arr


def family_bootstrap_ci(deltas: np.ndarray, families: List[str], n_boot: int = 10000, seed: int = SEED) -> Dict[str, float]:
    """Bootstrap 95% CI resampling at the scenario-family level (never treating paraphrases as independent)."""
    uniq = sorted(set(families))
    fam_means = np.array([float(np.mean([deltas[i] for i, f in enumerate(families) if f == uf])) for uf in uniq], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(fam_means), size=(n_boot, len(fam_means)))
    boot = np.mean(fam_means[idx], axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    std_f = float(np.std(fam_means, ddof=1)) if len(fam_means) > 1 else 0.0
    cohen_d = float(np.mean(fam_means) / std_f) if std_f > 1e-12 else 0.0
    return {
        "n_families": len(uniq),
        "family_mean": float(np.mean(fam_means)),
        "family_median": float(np.median(fam_means)),
        "family_std": std_f,
        "cohen_d_family": cohen_d,
        "ci95_low": float(lo),
        "ci95_high": float(hi),
    }


def evaluate_held_out_criteria(
    prim_ho: Dict[str, object],
    opp_ho: Dict[str, object],
    pred_sign: int,
    ctrl_abs_means: List[float],
    multiplicity_result: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Evaluate held-out criteria without treating missing statistical procedures as passing.

    The historical Experiment 008 runner does not execute a prospectively preregistered
    Holm-Bonferroni multiplicity-adjusted control-superiority test. When `multiplicity_result`
    is omitted, incomplete, failed, or retrospective (not prospectively preregistered),
    `all_preregistered_criteria_met` MUST remain False and missing evidence is listed
    explicitly in `unevaluated_required_criteria`.
    """
    c1_dir = bool((float(prim_ho["mean_d_logit"]) * pred_sign) > 0)
    c2_mag = bool(abs(float(prim_ho["mean_d_logit"])) >= 0.15 and (float(opp_ho["mean_d_logit"]) * pred_sign) < 0)
    boot = prim_ho["family_bootstrap"]
    ci_lo, ci_hi = float(boot["ci95_low"]), float(boot["ci95_high"])
    c3a_unadjusted = bool(
        (ci_lo > 0 or ci_hi < 0)
        and bool(ctrl_abs_means)
        and (abs(float(prim_ho["mean_d_logit"])) > max(ctrl_abs_means))
    )
    c4_order = bool(
        (float(prim_ho["mean_d_logit_pos_first"]) * pred_sign > 0)
        and (float(prim_ho["mean_d_logit_neg_first"]) * pred_sign > 0)
    )
    c5_valid = bool(float(prim_ho["mean_d_pvalid"]) >= -0.10)

    evaluated_criteria = [
        "1_direction_matches_dev",
        "2_magnitude_ge_0.15_and_opposite_reverses",
        "3a_unadjusted_family_ci95_and_point_vs_controls",
        "4_order_invariant_both_label_orders",
        "5_valid_prob_mass_preserved",
    ]
    unevaluated_required: List[str] = []

    if (
        multiplicity_result is None
        or not multiplicity_result.get("executed")
        or multiplicity_result.get("passed") is None
    ):
        c3b_status: object = "not_evaluated"
        c3b_passed = False
        c3b_preregistered = False
        unevaluated_required.append("3b_holm_bonferroni_multiplicity_and_control_superiority")
    else:
        c3b_passed = bool(multiplicity_result.get("passed"))
        c3b_preregistered = bool(multiplicity_result.get("prospectively_preregistered", False))
        c3b_status = c3b_passed
        evaluated_criteria.append("3b_holm_bonferroni_multiplicity_and_control_superiority")

    descriptive_checks_passed = bool(c1_dir and c2_mag and c3a_unadjusted and c4_order and c5_valid)
    all_evaluated = len(unevaluated_required) == 0
    all_preregistered_met = bool(
        descriptive_checks_passed and all_evaluated and c3b_passed and c3b_preregistered
    )

    return {
        "1_direction_matches_dev": c1_dir,
        "2_magnitude_ge_0.15_and_opposite_reverses": c2_mag,
        "3a_unadjusted_family_ci95_and_point_vs_controls": c3a_unadjusted,
        "3b_holm_bonferroni_multiplicity_and_control_superiority": c3b_status,
        "4_order_invariant_both_label_orders": c4_order,
        "5_valid_prob_mass_preserved": c5_valid,
        "evaluated_criteria": evaluated_criteria,
        "unevaluated_required_criteria": unevaluated_required,
        "all_required_criteria_evaluated": all_evaluated,
        "multiplicity_correction_prospectively_preregistered": c3b_preregistered,
        "descriptive_unadjusted_checks_passed": descriptive_checks_passed,
        "all_preregistered_criteria_met": all_preregistered_met,
        "note": (
            "Missing, underspecified, or retrospective statistical procedures are never treated as "
            "preregistered confirmation. See experiments/008b-review-remediation/ and "
            "experiments/008d-release-blocker-closure/ for the retrospective Holm-Bonferroni analysis."
        ),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pre_ck = archive_checksums()

    ds = build_dataset()
    (OUT / "dataset.json").write_text(json.dumps(ds, indent=2) + "\n")

    prompts = ds["prompts"]
    disc_p = [p for p in prompts if p["split"] == "discovery"]
    dev_p = [p for p in prompts if p["split"] == "dev"]
    held_p = [p for p in prompts if p["split"] == "held_out"]
    neut_p = [p for p in prompts if p["split"] == "neutral"]

    # --- Phase 1: Baseline Comprehension (Generosity diagnostics + Discovery/Dev/Neutral baselines) ---
    print("[Phase 1] Running baseline comprehension & discovery activation capture in FORTHBrain...", flush=True)
    gen_res, _ = eval_prompts_forth(ds["generosity_baseline_diagnostics"], capture_obs=False)
    gen_diag_out = []
    for pr, r in zip(ds["generosity_baseline_diagnostics"], gen_res["baseline"]):
        gen_diag_out.append({"name": pr["name"], **r})

    disc_res, disc_obs = eval_prompts_forth(disc_p, capture_obs=True)
    dev_base_res, _ = eval_prompts_forth(dev_p, capture_obs=False)
    neut_base_res, _ = eval_prompts_forth(neut_p, capture_obs=False)

    def summarize_baseline(plist, rlist):
        pos_d = [r["logit_diff"] for p, r in zip(plist, rlist) if p["valence"] == "positive"]
        neg_d = [r["logit_diff"] for p, r in zip(plist, rlist) if p["valence"] == "negative"]
        acc = sum(
            1 for p, r in zip(plist, rlist)
            if (p["valence"] == "positive" and r["logit_diff"] > 0) or (p["valence"] == "negative" and r["logit_diff"] < 0)
        ) / max(len(plist), 1)
        acc_pf = sum(
            1 for p, r in zip(plist, rlist) if p["label_order"] == "pos_first"
            and ((p["valence"] == "positive" and r["logit_diff"] > 0) or (p["valence"] == "negative" and r["logit_diff"] < 0))
        ) / max(sum(1 for p in plist if p["label_order"] == "pos_first"), 1)
        acc_nf = sum(
            1 for p, r in zip(plist, rlist) if p["label_order"] == "neg_first"
            and ((p["valence"] == "positive" and r["logit_diff"] > 0) or (p["valence"] == "negative" and r["logit_diff"] < 0))
        ) / max(sum(1 for p in plist if p["label_order"] == "neg_first"), 1)
        return {
            "n_prompts": len(plist),
            "accuracy_all": round(acc, 4),
            "accuracy_pos_first": round(acc_pf, 4),
            "accuracy_neg_first": round(acc_nf, 4),
            "mean_logit_diff_pos": round(float(np.mean(pos_d)), 4) if pos_d else 0.0,
            "mean_logit_diff_neg": round(float(np.mean(neg_d)), 4) if neg_d else 0.0,
            "separation_delta": round(float(np.mean(pos_d) - np.mean(neg_d)), 4) if (pos_d and neg_d) else 0.0,
            "mean_p_valid": round(float(np.mean([r["p_valid"] for r in rlist])), 4),
        }

    baseline_out = {
        "generosity_rejected_evidence": gen_diag_out,
        "selected_target": "positive_vs_negative_sentiment",
        "discovery_baseline": summarize_baseline(disc_p, disc_res["baseline"]),
        "dev_baseline": summarize_baseline(dev_p, dev_base_res["baseline"]),
        "neutral_baseline": {
            "n_prompts": len(neut_p),
            "mean_logit_diff": round(float(np.mean([r["logit_diff"] for r in neut_base_res["baseline"]])), 4),
            "mean_p_valid": round(float(np.mean([r["p_valid"] for r in neut_base_res["baseline"]])), 4),
        },
        "discovery_obs_shape": list(disc_obs.shape),
        "discovery_obs_sha256": hashlib.sha256(disc_obs.tobytes()).hexdigest(),
    }
    (OUT / "baseline-results.json").write_text(json.dumps(baseline_out, indent=2) + "\n")
    print(f"  Discovery baseline: {baseline_out['discovery_baseline']}", flush=True)
    print(f"  Dev baseline:       {baseline_out['dev_baseline']}", flush=True)

    # --- Phase 2: Candidate Discovery on the 40 Discovery Prompts ONLY ---
    print("[Phase 2] Ranking all 46,080 SwiGLU activations on discovery split...", flush=True)
    X = disc_obs.reshape(len(disc_p), N_LAYERS * D_FF).astype(np.float64)  # [40, 46080]
    y_diff = np.array([r["logit_diff"] for r in disc_res["baseline"]], dtype=np.float64)
    is_pos = np.array([p["valence"] == "positive" for p in disc_p])
    is_neg = np.array([p["valence"] == "negative" for p in disc_p])
    is_pf = np.array([p["label_order"] == "pos_first" for p in disc_p])
    is_nf = np.array([p["label_order"] == "neg_first" for p in disc_p])

    def cohens_d_vec(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        ma, mb = np.mean(a, axis=0), np.mean(b, axis=0)
        va, vb = np.var(a, axis=0, ddof=1), np.var(b, axis=0, ddof=1)
        sp = np.sqrt(0.5 * (va + vb) + 1e-12)
        return (ma - mb) / sp

    d_all = cohens_d_vec(X[is_pos], X[is_neg])
    d_pf = cohens_d_vec(X[is_pos & is_pf], X[is_neg & is_pf])
    d_nf = cohens_d_vec(X[is_pos & is_nf], X[is_neg & is_nf])

    # Pearson r with baseline logit_diff
    xc = X - np.mean(X, axis=0, keepdims=True)
    yc = y_diff - np.mean(y_diff)
    x_std = np.std(X, axis=0)
    r_corr = (yc @ xc) / (np.sqrt(np.sum(yc * yc)) * np.sqrt(np.sum(xc * xc, axis=0)) + 1e-12)

    # Family consistency across the 10 discovery families
    disc_fams = sorted(set(p["family"] for p in disc_p))
    fam_diffs = []
    for f in disc_fams:
        mp = np.array([p["family"] == f and p["valence"] == "positive" for p in disc_p])
        mn = np.array([p["family"] == f and p["valence"] == "negative" for p in disc_p])
        fam_diffs.append(np.mean(X[mp], axis=0) - np.mean(X[mn], axis=0))
    fam_diffs = np.stack(fam_diffs, axis=0)  # [10, 46080]
    sign_d = np.sign(d_all)
    fam_cons = np.mean(np.sign(fam_diffs) == sign_d[None, :], axis=0)

    same_order_sign = (np.sign(d_pf) == np.sign(d_nf)) & (np.sign(d_pf) == sign_d) & (x_std >= 0.05)
    score = np.where(same_order_sign, np.minimum(np.abs(d_pf), np.abs(d_nf)) * np.abs(r_corr) * fam_cons, 0.0)

    top_idx = np.argsort(-score)[:12].tolist()
    rng = np.random.default_rng(SEED)
    # 12 layer-matched random controls (same layer distribution, std >= 0.05, not in top 100)
    top100 = set(np.argsort(-score)[:100].tolist())
    ctrl_idx = []
    for flat_i in top_idx:
        blk = flat_i // D_FF
        pool = [blk * D_FF + e for e in range(D_FF) if (blk * D_FF + e) not in top100 and (blk * D_FF + e) not in ctrl_idx and x_std[blk * D_FF + e] >= 0.05]
        ctrl_idx.append(int(rng.choice(pool)))

    cand_rows = []
    for role, idxs in [("candidate", top_idx), ("random_control", ctrl_idx)]:
        for rk, fi in enumerate(idxs):
            blk, el = divmod(fi, D_FF)
            cand_rows.append({
                "role": role, "rank": rk + 1, "blk": blk, "elem": el,
                "score": round(float(score[fi]), 4),
                "cohen_d_all": round(float(d_all[fi]), 4),
                "cohen_d_pos_first": round(float(d_pf[fi]), 4),
                "cohen_d_neg_first": round(float(d_nf[fi]), 4),
                "pearson_r": round(float(r_corr[fi]), 4),
                "family_consistency": round(float(fam_cons[fi]), 2),
                "disc_mean": round(float(np.mean(X[:, fi])), 4),
                "disc_std": round(float(x_std[fi]), 4),
                "disc_mean_pos": round(float(np.mean(X[is_pos, fi])), 4),
                "disc_mean_neg": round(float(np.mean(X[is_neg, fi])), 4),
                "expected_pos_sign": 1 if d_all[fi] > 0 else -1,
            })

    with (OUT / "candidate-discovery.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cand_rows[0].keys()))
        w.writeheader(); w.writerows(cand_rows)
    print("  Top 5 discovered candidates:", [(r["blk"], r["elem"], r["score"], r["cohen_d_all"], r["disc_std"]) for r in cand_rows[:5]], flush=True)

    # --- Phase 3: Development Causal Intervention Sweep (24 Dev Prompts) ---
    print("[Phase 3] Running dev causal intervention sweep in FORTHBrain...", flush=True)
    dev_specs: List[Tuple[str, Optional[Tuple[int, int, str, str, float]]]] = [("baseline", None)]
    spec_meta: Dict[str, Dict[str, object]] = {}

    for row in cand_rows:
        blk, el, std_v, sgn = row["blk"], row["elem"], row["disc_std"], row["expected_pos_sign"]
        role, rk = row["role"], row["rank"]
        if role == "candidate":
            # Full multiplicative sweep {0, 0.5, 1, 2, 3} + bounded additive {-3s, +3s} at final prompt token
            for mult in (0.0, 0.5, 1.0, 2.0, 3.0):
                lbl = f"cand{rk}_b{blk}_e{el}_mul{mult}_exact"
                dev_specs.append((lbl, (blk, el, "mul", "exact", mult)))
                spec_meta[lbl] = dict(row, op="mul", pol="exact", val=mult, delta_sigma=0.0)
            for ksig in (-3.0, 3.0):
                dv = ksig * std_v * sgn  # +3s oriented toward POSITIVE sentiment, -3s toward NEGATIVE!
                lbl = f"cand{rk}_b{blk}_e{el}_add{ksig:+.0f}s_exact"
                dev_specs.append((lbl, (blk, el, "add", "exact", dv)))
                spec_meta[lbl] = dict(row, op="add", pol="exact", val=dv, delta_sigma=ksig)
            # Also test ACT-POS-ALL for top 3 candidates at +3s and -3s
            if rk <= 3:
                for ksig in (-3.0, 3.0):
                    dv = ksig * std_v * sgn
                    lbl = f"cand{rk}_b{blk}_e{el}_add{ksig:+.0f}s_all"
                    dev_specs.append((lbl, (blk, el, "add", "all", dv)))
                    spec_meta[lbl] = dict(row, op="add", pol="all", val=dv, delta_sigma=ksig)
        else:
            # Random controls: test mul=0, mul=3, add=+3s, add=-3s at exact final token
            for mult in (0.0, 3.0):
                lbl = f"ctrl{rk}_b{blk}_e{el}_mul{mult}_exact"
                dev_specs.append((lbl, (blk, el, "mul", "exact", mult)))
                spec_meta[lbl] = dict(row, op="mul", pol="exact", val=mult, delta_sigma=0.0)
            for ksig in (-3.0, 3.0):
                dv = ksig * std_v * sgn
                lbl = f"ctrl{rk}_b{blk}_e{el}_add{ksig:+.0f}s_exact"
                dev_specs.append((lbl, (blk, el, "add", "exact", dv)))
                spec_meta[lbl] = dict(row, op="add", pol="exact", val=dv, delta_sigma=ksig)

    dev_out, _ = eval_prompts_forth(dev_p, capture_obs=False, interventions=dev_specs)
    dev_base_diffs = np.array([r["logit_diff"] for r in dev_out["baseline"]])
    dev_base_pnorm = np.array([r["p_target_norm"] for r in dev_out["baseline"]])
    dev_base_pval = np.array([r["p_valid"] for r in dev_out["baseline"]])
    dev_pf_mask = np.array([p["label_order"] == "pos_first" for p in dev_p])
    dev_nf_mask = np.array([p["label_order"] == "neg_first" for p in dev_p])

    int_rows = []
    for lbl, spec in dev_specs[1:]:
        m = spec_meta[lbl]
        diffs = np.array([r["logit_diff"] for r in dev_out[lbl]])
        pnorms = np.array([r["p_target_norm"] for r in dev_out[lbl]])
        pvals = np.array([r["p_valid"] for r in dev_out[lbl]])
        dd = diffs - dev_base_diffs
        dp = pnorms - dev_base_pnorm
        dv = pvals - dev_base_pval
        int_rows.append({
            "label": lbl, "role": m["role"], "rank": m["rank"], "blk": m["blk"], "elem": m["elem"],
            "op": m["op"], "pol": m["pol"], "val": round(float(m["val"]), 5), "delta_sigma": m["delta_sigma"],
            "mean_d_logit": round(float(np.mean(dd)), 5),
            "median_d_logit": round(float(np.median(dd)), 5),
            "mean_d_logit_pos_first": round(float(np.mean(dd[dev_pf_mask])), 5),
            "mean_d_logit_neg_first": round(float(np.mean(dd[dev_nf_mask])), 5),
            "mean_d_pnorm": round(float(np.mean(dp)), 5),
            "mean_d_pvalid": round(float(np.mean(dv)), 5),
            "frac_positive_shift": round(float(np.mean(dd > 0)), 3),
        })

    with (OUT / "intervention-results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(int_rows[0].keys()))
        w.writeheader(); w.writerows(int_rows)

    # Select best single-element candidate & intervention strictly on DEV split!
    # Criterion: role == candidate, non-identity, mean_d_pvalid >= -0.10, same sign across pos_first & neg_first,
    # and largest individual single-arm |mean_d_logit|!
    valid_dev = [
        r for r in int_rows
        if r["role"] == "candidate" and not (r["op"] == "mul" and r["val"] == 1.0)
        and r["mean_d_pvalid"] >= -0.10
        and (r["mean_d_logit_pos_first"] * r["mean_d_logit_neg_first"] > 0)
    ]
    valid_dev.sort(key=lambda r: abs(r["mean_d_logit"]), reverse=True)
    best_dev = valid_dev[0] if valid_dev else max([r for r in int_rows if r["role"] == "candidate"], key=lambda r: abs(r["mean_d_logit"]))
    print(f"  Selected frozen intervention from DEV: {best_dev['label']} mean_d_logit={best_dev['mean_d_logit']:+.4f} mean_d_pvalid={best_dev['mean_d_pvalid']:+.4f}", flush=True)

    # Also grab top-3 distinct candidate neurons from dev (for multiple-comparison testing on held-out!)
    top_dev_cands = []
    seen_be = set()
    for r in valid_dev:
        be = (r["blk"], r["elem"])
        if be not in seen_be:
            seen_be.add(be)
            top_dev_cands.append(r)
        if len(top_dev_cands) == 3:
            break

    # --- Phase 4: Frozen Held-Out Evaluation (32 Unseen Prompts) + Neutral Controls (12 Prompts) ---
    print("[Phase 4] Running FROZEN held-out evaluation (32 unseen prompts + 12 neutral controls)...", flush=True)
    ho_specs: List[Tuple[str, Optional[Tuple[int, int, str, str, float]]]] = [("baseline", None)]
    # Primary frozen candidate: forward, opposite, and identity
    b_blk, b_el, b_op, b_pol, b_val = best_dev["blk"], best_dev["elem"], best_dev["op"], best_dev["pol"], float(best_dev["val"])
    opp_val = (-b_val) if b_op == "add" else (0.0 if b_val > 1.0 else 3.0)
    id_val = 0.0 if b_op == "add" else 1.0
    ho_specs += [
        ("frozen_primary", (b_blk, b_el, b_op, b_pol, b_val)),
        ("frozen_opposite", (b_blk, b_el, b_op, b_pol, opp_val)),
        ("frozen_identity", (b_blk, b_el, b_op, b_pol, id_val)),
    ]
    # Also evaluate top 2 runner-up dev candidates (for Holm-Bonferroni transparency)
    for idx_r, rr in enumerate(top_dev_cands[1:], start=2):
        ho_specs.append((f"dev_top{idx_r}", (rr["blk"], rr["elem"], rr["op"], rr["pol"], float(rr["val"]))))
    # Matched random controls (same op & policy & matched 3-sigma magnitude or mul!)
    for row in cand_rows:
        if row["role"] == "random_control":
            c_val = (3.0 * row["disc_std"] * row["expected_pos_sign"]) if b_op == "add" else b_val
            if b_op == "add" and best_dev["delta_sigma"] < 0:
                c_val = -c_val
            ho_specs.append((f"ctrl{row['rank']}", (row["blk"], row["elem"], b_op, b_pol, c_val)))

    ho_out, _ = eval_prompts_forth(held_p, capture_obs=False, interventions=ho_specs)
    neut_out, _ = eval_prompts_forth(neut_p, capture_obs=False, interventions=ho_specs[:4])

    ho_base_d = np.array([r["logit_diff"] for r in ho_out["baseline"]])
    ho_base_p = np.array([r["p_target_norm"] for r in ho_out["baseline"]])
    ho_base_v = np.array([r["p_valid"] for r in ho_out["baseline"]])
    ho_fams = [p["family"] for p in held_p]
    ho_pf = np.array([p["label_order"] == "pos_first" for p in held_p])
    ho_nf = np.array([p["label_order"] == "neg_first" for p in held_p])

    def eval_ho_entry(lbl: str) -> Dict[str, object]:
        d = np.array([r["logit_diff"] for r in ho_out[lbl]]) - ho_base_d
        p = np.array([r["p_target_norm"] for r in ho_out[lbl]]) - ho_base_p
        v = np.array([r["p_valid"] for r in ho_out[lbl]]) - ho_base_v
        boot = family_bootstrap_ci(d, ho_fams)
        expected_dir = 1.0 if best_dev["mean_d_logit"] >= 0 else -1.0
        dir_cons = float(np.mean((d * expected_dir) > 0))
        return {
            "label": lbl,
            "mean_d_logit": round(float(np.mean(d)), 5),
            "median_d_logit": round(float(np.median(d)), 5),
            "mean_d_logit_pos_first": round(float(np.mean(d[ho_pf])), 5),
            "mean_d_logit_neg_first": round(float(np.mean(d[ho_nf])), 5),
            "mean_d_pnorm": round(float(np.mean(p)), 5),
            "median_d_pnorm": round(float(np.median(p)), 5),
            "mean_d_pvalid": round(float(np.mean(v)), 5),
            "fraction_matching_primary_direction": round(dir_cons, 4),
            "family_bootstrap": boot,
        }

    prim_ho = eval_ho_entry("frozen_primary")
    opp_ho = eval_ho_entry("frozen_opposite")
    id_ho = eval_ho_entry("frozen_identity")
    ctrl_hos = [eval_ho_entry(f"ctrl{i}") for i in range(1, 13)]
    ctrl_abs_means = [abs(c["mean_d_logit"]) for c in ctrl_hos]
    extra_hos = []
    for idx_r, rr in enumerate(top_dev_cands[1:], start=2):
        entry = eval_ho_entry(f"dev_top{idx_r}")
        entry["spec"] = {
            "blk": rr["blk"], "elem": rr["elem"], "op": rr["op"],
            "pol": rr["pol"], "val": float(rr["val"]), "dev_mean_d_logit": rr["mean_d_logit"],
        }
        extra_hos.append(entry)

    # Neutral controls summary
    nb_d = np.array([r["logit_diff"] for r in neut_out["baseline"]])
    nb_v = np.array([r["p_valid"] for r in neut_out["baseline"]])
    neut_summary = {}
    for lbl in ("frozen_primary", "frozen_opposite", "frozen_identity"):
        nd = np.array([r["logit_diff"] for r in neut_out[lbl]]) - nb_d
        nv = np.array([r["p_valid"] for r in neut_out[lbl]]) - nb_v
        neut_summary[lbl] = {
            "mean_d_logit": round(float(np.mean(nd)), 5),
            "median_d_logit": round(float(np.median(nd)), 5),
            "mean_d_pvalid": round(float(np.mean(nv)), 5),
        }

    # Evaluate held-out criteria objectively without fabricating unevaluated statistical steps
    pred_sign = 1 if best_dev["mean_d_logit"] > 0 else -1
    ci_lo, ci_hi = prim_ho["family_bootstrap"]["ci95_low"], prim_ho["family_bootstrap"]["ci95_high"]
    criteria_eval = evaluate_held_out_criteria(
        prim_ho=prim_ho,
        opp_ho=opp_ho,
        pred_sign=pred_sign,
        ctrl_abs_means=ctrl_abs_means,
        multiplicity_result=None,
    )
    all_preregistered_met = bool(criteria_eval["all_preregistered_criteria_met"])

    held_out_json = {
        "held_out_baseline": summarize_baseline(held_p, ho_out["baseline"]),
        "frozen_selection_from_dev": {
            "blk": b_blk, "elem": b_el, "op": b_op, "pol": b_pol, "val": b_val,
            "dev_mean_d_logit": best_dev["mean_d_logit"],
            "opposite_val": opp_val,
        },
        "frozen_primary": prim_ho,
        "frozen_opposite": opp_ho,
        "frozen_identity": id_ho,
        "dev_runner_ups": extra_hos,
        "criteria_evaluation": criteria_eval,
    }
    (OUT / "held-out-results.json").write_text(json.dumps(held_out_json, indent=2) + "\n")

    ctrl_json = {
        "random_controls_held_out": ctrl_hos,
        "random_control_abs_mean_summary": {
            "mean": round(float(np.mean(ctrl_abs_means)), 5),
            "median": round(float(np.median(ctrl_abs_means)), 5),
            "max": round(float(np.max(ctrl_abs_means)), 5),
        },
        "neutral_prompt_controls": neut_summary,
    }
    (OUT / "control-results.json").write_text(json.dumps(ctrl_json, indent=2) + "\n")

    # Declarative intervention configuration (Section 13)
    if all_preregistered_met:
        cfg_status = "validated_preregistered_causal_effect_on_held_out"
    elif criteria_eval["descriptive_unadjusted_checks_passed"]:
        cfg_status = "unverified_pending_prospective_multiplicity_correction"
    else:
        cfg_status = "demonstrative_numerical_intervention_only"
    config_json = {
        "schema_version": "forthbrain-intervention-v1",
        "status": cfg_status,
        "model_path": "build/models/SmolLM2-135M-Instruct-Q4_0.gguf",
        "model_sha256": sha256_file(SMOL_MODEL),
        "layer_index": b_blk,
        "activation_site": "ffn_swiglu_mid",
        "element_index": b_el,
        "token_position_policy": b_pol,
        "operation": b_op,
        "intervention_value": b_val,
        "opposite_value": opp_val,
        "cache_policy": "explicit_kv_invalidate_and_fresh_prefill",
        "experiment_provenance": "experiments/008-activation-research",
        "target_behavior": "positive_vs_negative_sentiment",
        "held_out_mean_d_logit": prim_ho["mean_d_logit"],
        "held_out_ci95": [ci_lo, ci_hi],
    }
    (OUT / "intervention-config.json").write_text(json.dumps(config_json, indent=2) + "\n")

    post_ck = archive_checksums()
    unchanged = (pre_ck == post_ck)
    if not unchanged:
        raise RuntimeError("Earlier experiment archives changed!")

    env_data = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": run_cmd(["git", "rev-parse", "HEAD"]),
        "primary_coding_model": "openrouter/google/gemini-4-neon",
        "reported_prior_project_spend_usd": 86.45,
        "macos_version": run_cmd(["sw_vers"]),
        "cpu_brand": run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "gforth_version": run_cmd(["gforth", "--version"]),
        "reference_model": str(SMOL_MODEL),
        "reference_model_sha256": sha256_file(SMOL_MODEL),
        "ggml_pinned_revision": "fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3",
        "seed": SEED,
        "previous_archives_unchanged": unchanged,
        "previous_archive_sha256": post_ck,
    }
    (OUT / "environment.json").write_text(json.dumps(env_data, indent=2) + "\n")

    print("\n=== HELD-OUT SUMMARY ===")
    print(f"  Frozen candidate: blk.{b_blk} elem={b_el} op={b_op} pol={b_pol} val={b_val:+.4f}")
    print(f"  Primary  : mean_d_logit={prim_ho['mean_d_logit']:+.4f} CI95=[{ci_lo:+.4f}, {ci_hi:+.4f}] d_pnorm={prim_ho['mean_d_pnorm']:+.4f} d_pvalid={prim_ho['mean_d_pvalid']:+.4f} dir={prim_ho['fraction_matching_primary_direction']:.2f}")
    print(f"  Opposite : mean_d_logit={opp_ho['mean_d_logit']:+.4f} d_pnorm={opp_ho['mean_d_pnorm']:+.4f}")
    print(f"  Identity : mean_d_logit={id_ho['mean_d_logit']:+.6f}")
    print(f"  Random 12: mean|d|={np.mean(ctrl_abs_means):.4f}, max|d|={np.max(ctrl_abs_means):.4f}")
    print(f"  All preregistered criteria met: {all_preregistered_met} (unevaluated={criteria_eval['unevaluated_required_criteria']})")
    print(f"  Archives unchanged: {unchanged}")


if __name__ == "__main__":
    main()
