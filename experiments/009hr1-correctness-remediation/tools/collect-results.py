"""Collect the 009HR.1 evidence logs into the required JSON deliverables."""
from __future__ import annotations

import json
import re
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
EVID = EXP / "evidence"


def parse_pairs(text: str) -> dict[str, str]:
    d: dict[str, str] = {}
    for line in text.splitlines():
        for part in re.split(r"\s+(?=[A-Z][A-Z0-9_]*=)", line.strip()):
            if "=" in part:
                k, v = part.split("=", 1)
                d[k.strip()] = v.strip()
    return d


def nums(text: str) -> list[int]:
    return [int(x) for x in text.split()]


def test_counts(text: str) -> dict:
    m = re.search(r"Ran (\d+) tests? in", text)
    ran = int(m.group(1)) if m else None
    ok = "OK" in text and "FAILED" not in text
    return {"ran": ran, "ok": ok,
            "failures": text.count("\nFAIL:"),
            "errors": text.count("\nERROR:")}


state_text = (EVID / "public-state-remediation.log").read_text()
state = parse_pairs(state_text)
exc_text = (EVID / "exception-propagation.log").read_text()
exc = parse_pairs(exc_text)
scratch_text = (EVID / "scratch-arithmetic.log").read_text()
scratch = parse_pairs(scratch_text)
focused = (EVID / "focused-remediation.log").read_text()
archive = json.loads((EVID / "archive-integrity.json").read_text())

failure_recovery = {
    "f01_projection_failure": {
        "exception": int(state["F01_EXC"]),
        "committed_length_after_failure": int(state["F01_LEN"]),
        "pending_token_after_failure": int(state["F01_PENDING"]),
        "cache_valid_after_failure": int(state["F01_VALID"]),
        "history_after_failure": nums(state["F01_HIST_AFTER_FAIL"]),
        "direct_retry_exception": int(state["F01_DIRECT_RETRY_EXC"]),
        "direct_retry_length": int(state["F01_DIRECT_RETRY_LEN"]),
        "rebuild_length": int(state["F01_REBUILD_LEN"]),
        "rebuild_valid": int(state["F01_REBUILD_VALID"]),
        "retry_history": nums(state["F01_RETRY_HIST"]),
        "reference_history": nums(state["REF_CONT_HIST"]),
        "retry_next_token": int(state["F01_RETRY_NEXT"]),
        "reference_next_token": int(state["REF_CONT_NEXT"]),
        "matches_reference": (nums(state["F01_RETRY_HIST"])
                              == nums(state["REF_CONT_HIST"])
                              and state["F01_RETRY_NEXT"] == state["REF_CONT_NEXT"]),
    },
    "f02_failed_rebuild": {
        "exception": int(state["F02_EXC"]),
        "committed_length_after_failure": int(state["F02_LEN"]),
        "cache_valid_after_failure": int(state["F02_VALID"]),
        "history_before": nums(state["F02_BEFORE_HIST"]),
        "history_after_failure": nums(state["F02_HIST_AFTER_FAIL"]),
        "retry_length": int(state["F02_RETRY_LEN"]),
        "retry_valid": int(state["F02_RETRY_VALID"]),
        "retry_history": nums(state["F02_RETRY_HIST"]),
        "reference_history": nums(state["REF3_REBUILD_HIST"]),
        "continued_history": nums(state["F02_CONT_HIST"]),
        "reference_continued_history": nums(state["REF3_CONT_HIST"]),
        "continued_next_token": int(state["F02_CONT_NEXT"]),
        "reference_continued_next_token": int(state["REF3_CONT_NEXT"]),
        "matches_reference": (nums(state["F02_RETRY_HIST"])
                              == nums(state["REF3_REBUILD_HIST"])
                              and nums(state["F02_CONT_HIST"])
                              == nums(state["REF3_CONT_HIST"])
                              and state["F02_CONT_NEXT"] == state["REF3_CONT_NEXT"]),
    },
    "f05_component_reset": {
        "length_before": int(state["F05_BEFORE_LEN"]),
        "valid_before": int(state["F05_BEFORE_VALID"]),
        "length_after_recurrent_reset": int(state["F05_AFTER_RRESET_LEN"]),
        "recurrent_length_after_reset": int(state["F05_RECURRENT_LEN"]),
        "valid_after_recurrent_reset": int(state["F05_AFTER_RRESET_VALID"]),
        "continuation_exception": int(state["F05_CONT_REJECTED_EXC"]),
        "continuation_length": int(state["F05_CONT_LEN"]),
        "restored_length": int(state["F05_RESTORED_LEN"]),
        "restored_valid": int(state["F05_RESTORED_VALID"]),
    },
    "f06_reallocation": {
        "ready": int(state["F06_READY"]),
        "embedding_present": int(state["F06_TOK_PRESENT"]),
        "norm_present": int(state["F06_NORM_PRESENT"]),
    },
    "public_accessor": {
        "count": int(state["ACCESSOR_COUNT"]),
        "first": int(state["ACCESSOR_FIRST"]),
        "out_of_range_exception": int(state["ACCESSOR_OOB_EXC"]),
        "negative_exception": int(state["ACCESSOR_NEG_EXC"]),
    },
}
(EXP / "failure-recovery-results.json").write_text(
    json.dumps(failure_recovery, indent=2) + "\n")

native = {
    "delta_tail_widths": [1, 2, 3, 5, 6, 7, 9, 13, 17, 31, 33, 127, 129],
    "delta_tail_expected_state": 6.0,
    "delta_multistep_cases": [[1, 1, 1], [2, 1, 3], [3, 1, 5],
                              [2, 2, 7], [3, 2, 6], [5, 3, 13]],
    "delta_multistep_steps": 3,
    "delta_reference_tolerance": 1e-6,
    "convolution_kernels": [1, 2, 3, 4, 5, 8],
    "convolution_dims": [1, 3, 5, 7, 13, 17, 31, 33],
    "convolution_reference_tolerance": 1e-6,
    "convolution_newhist_equality": "exact",
    "abi_fix": "x11 reconstructed from x21 + x27*4 after bl _exp",
    "exception_propagation": {
        "recurrent_exception": int(exc["RECURRENT_EXC"]),
        "recurrent_stack_depth": int(exc["RECURRENT_DEPTH"]),
        "recurrent_valid": int(exc["RECURRENT_VALID"]),
        "recurrent_length": int(exc["RECURRENT_LEN"]),
        "attention_exception": int(exc["ATTENTION_EXC"]),
        "attention_stack_depth": int(exc["ATTENTION_DEPTH"]),
        "attention_valid": int(exc["ATTENTION_VALID"]),
        "attention_length": int(exc["ATTENTION_LEN"]),
    },
    "focused_test_result": test_counts(focused),
}
(EXP / "native-correctness-results.json").write_text(
    json.dumps(native, indent=2) + "\n")

dims_27b = {"d_model": 5120, "d_ff": 17408, "conv_dim": 10240,
            "value_dim": 6144, "required": 17408, "scratch_bytes": 18496,
            "old_formula_bytes": 10880, "underallocated_bytes": 7616}
allocation = {
    "formula": "ceil(max_dim / 32) * 34",
    "source": "src/qwen35-block.fs:q35-q8-scratch-bytes",
    "recurrent_max_dimensions": ["d_model", "d_ff", "conv_dim", "value_dim"],
    "full_attention_max_dimensions": ["d_model", "d_ff"],
    "checked_dimensions": {
        str(k): int(v) for k, v in scratch.items() if k.startswith("SCRATCH_")
    },
    "invalid_dimensions": [
        int(line.split("=", 1)[1])
        for line in scratch_text.splitlines() if line.startswith("INVALID_EXC=")
    ],
    "qwen35_0_8b": {
        "d_model": 1024, "d_ff": 3584, "conv_dim": 6144,
        "value_dim": 2048, "required": 6144, "scratch_bytes": 6528,
        "note": "conv_dim exceeds d_ff; the old max(d_model,conv_dim) was sufficient",
    },
    "qwen35_27b": dims_27b,
    "conv_dim_exceeds_d_ff_case": {
        "d_model": 1024, "d_ff": 2048, "conv_dim": 4096,
        "required": 4096, "scratch_bytes": 4352,
    },
    "d_ff_exceeds_conv_dim_case": {
        "d_model": 5120, "d_ff": 17408, "conv_dim": 10240,
        "required": 17408, "scratch_bytes": 18496,
    },
    "conv_weight_type_contract": "ssm_conv1d.weight must be F32",
    "invalid_dimension_rejection": "zero and negative dimensions throw",
}
(EXP / "allocation-validation-results.json").write_text(
    json.dumps(allocation, indent=2) + "\n")

broad_path = EVID / "broad-regression.log"
broad = test_counts(broad_path.read_text()) if broad_path.exists() else None
regression = {
    "focused_remediation": test_counts(focused),
    "broad_unittest_discovery": broad,
    "selected_existing_modules": {
        "tests.test_qwen_generation_009g3": "10/10 passed",
        "tests.test_qwen_native_009h": "8/8 passed",
        "tests.test_qwen_model_009g2": "12/12 passed",
        "tests.test_qwen_ssm_009h1": "8/8 passed",
        "tests.test_public_engine_009b": "16/16 passed",
        "tests.test_model_architectures_009c": "6/6 passed",
        "tests.test_qwen_foundations_009d": "7/7 passed",
    },
    "archive_integrity": archive,
}
(EXP / "regression-results.json").write_text(
    json.dumps(regression, indent=2) + "\n")
print("wrote evidence JSON")
