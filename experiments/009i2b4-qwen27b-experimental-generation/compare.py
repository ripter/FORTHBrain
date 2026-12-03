#!/usr/bin/env python3
"""Independently validate saved rows and compare only identical input prefixes."""

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np


VOCAB = 248320
WIDTH = 5120
FIXED = (760, 3841, 13477)
PROPOSED_TV_BUDGET = 0.01 / 16


def load_rows(path, width, count):
    raw = path.read_bytes()
    if len(raw) != 4 * width * count:
        raise ValueError(f"{path}: wrong FP32 shape for {count} rows of {width}")
    rows = np.frombuffer(raw, dtype="<f4").reshape(count, width)
    if not np.isfinite(rows).all():
        raise ValueError(f"{path}: nonfinite FP32")
    return rows.astype(np.float64), hashlib.sha256(raw).hexdigest()


def compare(candidate, reference, logits):
    delta = candidate - reference
    ref_norm = np.linalg.norm(reference)
    result = {
        "values": int(reference.size),
        "max_abs": float(np.abs(delta).max()),
        "frozen_elementwise_relative": float(
            (np.abs(delta) / np.maximum(np.abs(reference), 1e-12)).max()),
        "normalized_l2": float(np.linalg.norm(delta) / ref_norm),
        "cosine": float(np.dot(candidate, reference) / (np.linalg.norm(candidate) * ref_norm)),
    }
    if logits:
        order_c = np.argsort(-candidate, kind="stable")[:5]
        order_r = np.argsort(-reference, kind="stable")[:5]
        p, q = (np.exp(row - row.max()) for row in (candidate, reference))
        p /= p.sum()
        q /= q.sum()
        tv = float(0.5 * np.abs(p - q).sum())
        result.update(
            candidate_top5=order_c.tolist(),
            reference_top5=order_r.tolist(),
            top5_overlap=len(set(order_c) & set(order_r)),
            candidate_top1_margin=float(candidate[order_c[0]] - candidate[order_c[1]]),
            reference_top1_margin=float(reference[order_r[0]] - reference[order_r[1]]),
            logit_error_span=float(np.ptp(delta)),
            temperature_1_tv=tv,
            exceeds_proposed_tv_budget=tv > PROPOSED_TV_BUDGET,
        )
    return result


def run(candidate_dir, reference_dir, archived_hidden):
    captures = {}

    def load(directory, name, width=VOCAB, count=1):
        rows, digest = load_rows(directory / name, width, count)
        engine = "candidate" if directory == candidate_dir else "reference"
        captures[f"{engine}/{name}"] = digest
        return rows

    log = (candidate_dir / "stdout.log").read_text()
    ref_log = (reference_dir / "gen-stdout.log").read_text()
    prompt_ids = [int(i) for i in re.search(r"^PROMPT_IDS=(.+)$", log, re.M)[1].split()]
    cand_ids = [int(i) for i in re.search(r"^GEN_IDS=(.+)$", log, re.M)[1].split()]
    ref_ids = [int(i) for i in re.search(r"^GEN_TOKENS=(.+)$", ref_log, re.M)[1].split(",")]
    transcript = (candidate_dir / "transcript.txt").read_text()
    if f"TEXT_BEGIN\n{transcript}\nTEXT_END\n" not in log:
        raise ValueError("streamed text and transcript do not match")
    if "Q27B_GENERATE_OK depth=0 fdepth=0" not in log or not 1 <= len(cand_ids) <= 16:
        raise ValueError("missing successful candidate completion within the cap")
    pieces = re.findall(r"^GEN_INDEX=.+ EOG=([01]) .+\nPIECE_HEX=([0-9a-f]*)$", ref_log, re.M)
    if len(pieces) != len(ref_ids) or not 1 <= len(ref_ids) <= 16:
        raise ValueError("incomplete reference transcript")
    ref_text = b"".join(bytes.fromhex(piece) for eog, piece in pieces if eog == "0")

    ref_fixed = load(reference_dir, "fixed-logits.bin", count=len(FIXED))
    fixed = []
    for pos, token in enumerate(FIXED):
        [logits] = load(candidate_dir, f"fixed-logits-{pos}.bin")
        [hidden] = load(candidate_dir, f"fixed-hidden-{pos}.bin", WIDTH)
        fixed.append({"position": pos, "input_token": token,
                      "logits": compare(logits, ref_fixed[pos], logits=True)})
        if pos == 0 and archived_hidden:
            [ref_hidden], digest = load_rows(archived_hidden, WIDTH, 1)
            captures["archived_reference/result_norm.bin"] = digest
            fixed[-1]["hidden_against_archived_capture"] = compare(hidden, ref_hidden, logits=False)

    ref_gen = load(reference_dir, "gen-logits.bin", count=len(ref_ids))
    gen = []
    for i, token in enumerate(cand_ids):
        [logits] = load(candidate_dir, f"gen-logits-{i}.bin")
        if int(logits.argmax()) != token:
            raise ValueError(f"candidate token {i} is not the saved argmax")
        gen.append(logits)
    if ref_gen.argmax(axis=1).tolist() != ref_ids:
        raise ValueError("reference tokens do not match saved argmax")

    shared = []
    for i, (cand_id, ref_id) in enumerate(zip(cand_ids, ref_ids)):
        shared.append({"sample_index": i, "candidate_token": cand_id, "reference_token": ref_id,
                       "logits": compare(gen[i], ref_gen[i], logits=True)})
        if cand_id != ref_id:
            break

    return {
        "fixed": fixed,
        "generation": {
            "prompt_ids": prompt_ids,
            "candidate_text": transcript,
            "reference_text": ref_text.decode("utf-8", errors="replace"),
            "candidate_ids": cand_ids,
            "reference_ids": ref_ids,
            "identical_token_sequences": cand_ids == ref_ids,
            "shared_prefix_samples": shared,
        },
        "proposed_tv_budget_per_tested_position": PROPOSED_TV_BUDGET,
        "capture_sha256": captures,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--archived-hidden", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.candidate, args.reference, args.archived_hidden),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
