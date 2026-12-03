#!/usr/bin/env python3
"""Run the 009I.1 compatibility suite and write its measured result archives.

The acceptance criteria are the assertions in
tests/test_qwen27b_compatibility_009i1.py; they were fixed before the target
rows, logits and allocations were evaluated.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tests.test_qwen27b_compatibility_009i1 import Test009I1  # noqa: E402

EXP = ROOT / "experiments/009i1-qwen27b-compatibility"
PROFILE = json.loads((EXP / "target-model-profile.json").read_text())


def dump(name: str, obj: dict) -> None:
    (EXP / name).write_text(json.dumps(obj, indent=2) + "\n")


def main() -> None:
    suite = unittest.TestLoader().loadTestsFromTestCase(Test009I1)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit("009I.1 suite failed; refusing to write result archives")
    r = Test009I1.results
    base = {
        "experiment": "009i1-qwen27b-compatibility",
        "target": {
            "file": PROFILE["identity"]["file"],
            "sha256": PROFILE["identity"]["sha256"],
            "file_bytes": PROFILE["identity"]["file_bytes"],
        },
        "acceptance_fixed_before_evaluation": True,
    }

    dump("embedding-correctness-results.json", {
        **base,
        "criteria": {
            "row_bytes": 5440,
            "row_offsets": "token_id * row_bytes",
            "decoded_values": "bit-identical to independent Python Q8_0 decode",
            "invalid_ids": "-1, 248320, 1000000000 must raise",
            "synthetic_blocks": "bit-identical; must include zero, negative and positive signed lanes",
        },
        **r["embedding"],
        "outcome": "pass",
    })

    dump("text-trunk-validation-results.json", {
        **base,
        "criteria": {
            "trunk_layers": 64,
            "nextn_layers": 1,
            "full_attention_layers": list(range(3, 64, 4)),
            "recurrent_layers": 48,
            "mtp_tensors": 15,
            "mtp_execution": "must raise outside the trunk",
            "inconsistent_metadata": "must raise before kernel entry",
        },
        "separation": r["separation"],
        "inconsistent_metadata_exceptions": r["badmeta"],
        "outcome": "pass",
    })

    dump("output-projection-results.json", {
        **base,
        "criteria": {
            "untied": True,
            "output_type": "bf16",
            "output_shape": [5120, 248320],
            "logits_bytes": 993280,
            "norm_max_abs": 1e-6,
            "logits_max_abs": 1e-4,
            "logits_cosine_min": 0.999999,
            "top1": "exact",
            "top5": "set equality",
        },
        **r["projection"],
        "outcome": "pass",
    })

    dump("allocation-validation-results.json", {
        **base,
        "criteria": {
            "contexts_actually_allocated": [128, 512],
            "accounting_identity": "alloc = kv + recurrent_state + ffn_scratch + recurrent_scratch + activations + history",
            "q8_scratch_minimum": 18496,
            "release": "ready false and all pointers zero",
            "partial_failure": "exception, no ready state, no live pointers, depth 0, immediate retry succeeds",
        },
        "allocation": r["allocation"],
        "partial_failure": r["failure"],
        "outcome": "pass",
    })

    dump("recurrent-mapping-results.json", {
        **base,
        "criteria": {
            "value_heads": 48,
            "key_heads": 16,
            "state_size": 128,
            "mapping": "key_head = value_head mod 16",
            "output_and_state": "bit-identical to independent sequential reference",
            "alternative_mapping": "mod 4 must disagree by > 1e-3",
        },
        **r["recurrent"],
        "outcome": "pass",
    })
    print(json.dumps({"written": [
        "embedding-correctness-results.json",
        "text-trunk-validation-results.json",
        "output-projection-results.json",
        "allocation-validation-results.json",
        "recurrent-mapping-results.json",
    ]}, indent=2))


if __name__ == "__main__":
    main()
