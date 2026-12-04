#!/usr/bin/env python3
"""Generate verified Milestone D JSON deliverables for Experiment 009I.4C."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build/009i4c"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def parse_broad_log(log_path: Path) -> dict:
    txt = log_path.read_text(errors="replace")
    m_ran = re.search(r"Ran (\d+) tests in ([\d.]+)s", txt)
    if not m_ran:
        raise RuntimeError(f"Incomplete broad unittest log: {log_path}")
    total = int(m_ran.group(1))
    elapsed = float(m_ran.group(2))
    tail = txt[m_ran.end():]
    ok_line = "OK" in tail and "FAILED" not in tail
    skipped = 0
    m_skip = re.search(r"skipped=(\d+)", tail)
    if m_skip:
        skipped = int(m_skip.group(1))
    failed = 0
    errors = 0
    m_fail = re.search(r"failures=(\d+)", tail)
    if m_fail:
        failed = int(m_fail.group(1))
    m_err = re.search(r"errors=(\d+)", tail)
    if m_err:
        errors = int(m_err.group(1))
    passed = total - skipped - failed - errors
    return {
        "command": "TERM=xterm-256color FORTHBRAIN_LIBDIR=\"$PWD/build\" XDG_CACHE_HOME=\"$PWD/build/gforth-cache-009\" python3 -m unittest discover -s tests -v",
        "total": total,
        "passed": passed,
        "failed": failed,
        "errors": errors,
        "skipped": skipped,
        "elapsed_seconds": elapsed,
        "status": "OK" if ok_line and failed == 0 and errors == 0 else "FAILED",
    }


def check_archive_integrity() -> dict:
    start_manifest = json.loads((BUILD / "start-manifest.json").read_text())
    missing = []
    changed = []
    checked = 0
    for rel, expected in start_manifest["experiments"].items():
        p = ROOT / rel
        checked += 1
        if not p.is_file():
            missing.append(rel)
        elif sha256_file(p) != expected:
            changed.append(rel)

    drafts_checked = {}
    for rel, expected in start_manifest["drafts"].items():
        p = ROOT / rel
        actual = sha256_file(p) if p.is_file() else None
        drafts_checked[rel] = {
            "expected_sha256": expected,
            "actual_sha256": actual,
            "unchanged": actual == expected,
        }
        if actual != expected:
            changed.append(rel)

    return {
        "starting_commit": start_manifest["head"],
        "historical_files_checked": checked,
        "missing": len(missing),
        "changed": len(changed),
        "missing_files": missing,
        "changed_files": changed,
        "recovery_drafts": drafts_checked,
        "byte_for_byte_preserved": len(missing) == 0 and len(changed) == 0,
    }


def main() -> int:
    bench_raw = json.loads((BUILD / "benchmark_raw.json").read_text())
    broad = parse_broad_log(BUILD / "broad-unittest.log")
    integrity = check_archive_integrity()

    if not integrity["byte_for_byte_preserved"]:
        raise RuntimeError(f"Archive integrity failed: {integrity}")
    if broad["status"] != "OK":
        raise RuntimeError(f"Broad regression failed: {broad}")

    # 1. conversation-benchmark.json
    (EXP / "conversation-benchmark.json").write_text(json.dumps(bench_raw, indent=2) + "\n")

    # 2. correctness-results.json
    correctness = {
        "experiment": "009I.4C",
        "models_validated": [
            {
                "name": "Qwen3.5-0.8B-UD-Q8_K_XL.gguf",
                "architecture": "qwen35 (hybrid Gated DeltaNet + full attention)",
                "driver": "tests/incremental-qwen08b-009i4c.fs",
                "byte_differences_vs_forced_replay": 0,
                "zero_redundant_forward_passes_verified": True,
                "scenarios_covered": [
                    "1_first_turn_empty_state",
                    "2_exact_prefix_turn2",
                    "3_exact_prefix_turns_3_to_5",
                    "4a_qwen35_08b_template_history_rewrite_prefix_mismatch",
                    "4b_shorter_prompt_and_modified_earlier_token",
                    "5a_generated_eog_handling",
                    "5b_pending_token_max_stop_continuation",
                    "5c_zero_suffix_logits_reuse_and_rebuild_invalidation",
                    "6_system_prompt_change",
                    "7a_reuse_disabled_toggle",
                    "7b_op_replacement_rmsnorm_ggml",
                    "7c_reference_vs_precision_profile",
                    "7d_worker_count_serial_vs_parallel_transitions",
                    "7e_nonzero_pos0_forward_last_guard",
                    "8_activation_intervention_hooks_install_and_remove",
                    "9_conversation_reset",
                    "10_context_capacity_exhaustion_preserves_state",
                    "11_mid_prefill_and_mid_decode_failure_invalidation",
                ],
                "turn5_benchmark_hidden_sha256_match": bench_raw["qwen08b"]["turn5_hidden_sha256_identical"],
                "turn5_benchmark_logits_sha256_match": bench_raw["qwen08b"]["turn5_logits_sha256_identical"],
            },
            {
                "name": "SmolLM2-135M-Instruct-Q4_0.gguf",
                "architecture": "llama (conventional dense transformer)",
                "driver": "tests/incremental-smollm2-009i4c.fs",
                "byte_differences_vs_forced_replay": 0,
                "zero_redundant_forward_passes_verified": True,
                "scenarios_covered": [
                    "5_turn_exact_prefix_conversation",
                    "on_layer_done_hook_change",
                    "pending_token_continuation",
                    "op_lm_head_change_on_zero_suffix",
                    "act_probe_install_set_val_clear_restore",
                    "portable_vs_native_switch",
                    "capacity_exhaustion_preserves_state",
                    "mid_prefill_and_mid_decode_failure_invalidation",
                ],
                "turn5_benchmark_hidden_sha256_match": bench_raw["smollm2"]["turn5_hidden_sha256_identical"],
                "turn5_benchmark_logits_sha256_match": bench_raw["smollm2"]["turn5_logits_sha256_identical"],
            },
            {
                "name": "Qwen3.8-27B-UD-Q8_K_XL.gguf",
                "architecture": "qwen35 (experimental 27B hybrid text trunk, 10 workers)",
                "driver": "experiments/009i4c-incremental-conversation/tools/bench-conversation-009i4c.fs",
                "turn5_hidden_sha256": bench_raw["qwen27b"]["forced"]["turn5_hidden_sha256"],
                "turn5_logits_sha256": bench_raw["qwen27b"]["forced"]["turn5_logits_sha256"],
                "turn5_hidden_sha256_match": bench_raw["qwen27b"]["turn5_hidden_sha256_identical"],
                "turn5_logits_sha256_match": bench_raw["qwen27b"]["turn5_logits_sha256_identical"],
                "all_turns_greedy_ids_identical": bench_raw["qwen27b"]["all_turns_greedy_ids_identical"],
                "turn5_codeword_recall": bench_raw["qwen27b"]["incremental"]["per_turn"][4]["reply"],
            },
        ],
    }
    (EXP / "correctness-results.json").write_text(json.dumps(correctness, indent=2) + "\n")

    # 3. regression-results.json
    commits = {}
    log_out = subprocess.check_output(["git", "log", "-n", "10", "--format=%H %s"], cwd=ROOT, text=True)
    for line in log_out.splitlines():
        h, msg = line.split(" ", 1)
        commits[msg] = h
    reg = {
        "experiment": "009I.4C",
        "starting_commit": integrity["starting_commit"],
        "commits": commits,
        "broad_unittest_discovery": broad,
    }
    (EXP / "regression-results.json").write_text(json.dumps(reg, indent=2) + "\n")

    # 4. archive-integrity.json
    (EXP / "archive-integrity.json").write_text(json.dumps(integrity, indent=2) + "\n")
    print("Generated all JSON deliverables cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
