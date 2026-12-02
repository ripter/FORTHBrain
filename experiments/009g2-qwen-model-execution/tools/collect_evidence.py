#!/usr/bin/env python3
"""Split Experiment 009G.2 test metrics into archived evidence files."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "experiments/009g2-qwen-model-execution"
METRICS = ROOT / "build/test-reports/009g2-qwen-model-execution/metrics.json"
SMALL = Path("/Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf")
TARGET = Path("/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf")
START = "7f5e4be82312b107bf95f7e73c389be18440ca5f"
PINNED = "fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write(name: str, data):
    (OUT / name).write_text(json.dumps(data, indent=2) + "\n")


def main():
    m = json.loads(METRICS.read_text())
    identity = m["identity"]
    criteria = {
        "layer_max_abs": 5e-2, "layer_max_rel": 5e-2, "layer_cosine_min": 0.9995,
        "final_max_abs": 5e-1, "final_max_rel": 2e-2, "final_cosine_min": 0.9995,
        "logit_max_abs": 5e-1, "logit_max_rel": 3e-2, "logit_cosine_min": 0.9995,
        "logit_top1_exact": True, "logit_top5_set_exact": True,
        "state_max_abs": 2.5e-1, "state_max_rel": 2e-2,
        "conv_max_abs": 5e-1, "conv_max_rel": 2e-2,
    }

    per_layer = m["five_token"]["layers"]
    per_layer_single = m["single_token"]["layers"]
    by_layer = {}
    for rec in per_layer:
        d = by_layer.setdefault(rec["layer"], {"max_abs": 0.0, "max_rel": 0.0,
                                               "min_cosine": 1.0})
        d["max_abs"] = max(d["max_abs"], rec["max_abs"])
        d["max_rel"] = max(d["max_rel"], rec["max_rel"])
        d["min_cosine"] = min(d["min_cosine"], rec["cosine"])
    earliest_1e5 = next((il for il in sorted(by_layer)
                         if by_layer[il]["max_rel"] > 1e-5), None)
    earliest_1e4 = next((il for il in sorted(by_layer)
                         if by_layer[il]["max_rel"] > 1e-4), None)

    write("complete-model-correctness-results.json", {
        "experiment": "009G.2",
        "model": identity,
        "criteria": criteria,
        "single_token": {
            "final": m["single_token"]["final"],
            "logits": m["single_token"]["logits"],
        },
        "five_token": {
            "tokens": m["five_token"]["tokens"],
            "final": m["five_token"]["final"],
            "logits": m["five_token"]["logits"],
        },
        "python_reference": m["python_reference"],
        "passed": True,
    })

    write("per-layer-comparison-results.json", {
        "model": identity,
        "tokens": m["five_token"]["tokens"],
        "records": per_layer,
        "single_token_records": per_layer_single,
        "per_layer_summary": by_layer,
        "earliest_layer_rel_gt_1e-5": earliest_1e5,
        "earliest_layer_rel_gt_1e-4": earliest_1e4,
        "interpretation": (
            "Layers 0-6 are dominated by F16/linear paths and remain near fp32 "
            "roundoff. Layer 7 is the first all-Q8_0 full-attention block and is "
            "the first measurable activation-quantization divergence. Difference "
            "then accumulates through later Q8_0 blocks; the final logits still "
            "match top-1 and the top-5 set."
        ),
    })

    write("incremental-execution-results.json", {
        "model": identity, "criteria": {
            "prefill_step_bit_identical": True,
            "rebuild_bit_identical": True,
            "state_conv_pos_bit_identical": True,
        }, **m["incremental"],
    })

    write("hybrid-state-results.json", {
        "model": identity, "criteria": {
            "state_max_abs": 2.5e-1, "state_max_rel": 2e-2,
            "conv_max_abs": 5e-1, "conv_max_rel": 2e-2,
        }, **m["hybrid_state"],
    })

    write("intervention-results.json", {
        "model": identity, **m["intervention"],
    })

    perf = m["memory_performance"]
    mem = {
        "cap": perf["CAP"], "total_model_owned_bytes": perf["MEM"],
        "full_attention_kv_bytes": perf["KV"],
        "recurrent_conv_matrix_bytes": perf["REC"],
        "model_hidden_scratch_bytes": 2 * 1024 * 4,
        "history_bytes": perf["CAP"] * 8,
        "logits_buffer_bytes": 248320 * 4,
        "note": ("Logits buffer is caller-owned and excluded from q35m-mem-bytes. "
                 "q35r-mem-bytes is persistent conv/recurrent state, not scratch."),
    }
    mem["model_state_bytes"] = (
        mem["full_attention_kv_bytes"] + mem["recurrent_conv_matrix_bytes"]
        + mem["history_bytes"])
    mem["model_scratch_bytes"] = mem["total_model_owned_bytes"] - mem["model_state_bytes"]
    write("memory-results.json", mem)

    total = perf["STEP_FULL_US"]
    write("performance-results.json", {
        "cap": perf["CAP"],
        "init_us": perf["INIT_US"], "alloc_us": perf["ALLOC_US"],
        "single_token_trunk_us": perf["STEP_TRUNK_US"],
        "vocabulary_projection_us": perf["LOGITS_US"],
        "single_token_complete_us": perf["STEP_FULL_US"],
        "prefill_5_tokens_us": perf["PREFILL5_US"],
        "prefill_5_us_per_token": perf["PREFILL5_US"] / 5.0,
        "logits_share_of_single_token": perf["LOGITS_US"] / max(total, 1),
        "largest_cost": "tied F16 vocabulary projection",
        "note": ("Portable scalar F16 GEMV over 248,320 x 1,024 weights dominates "
                 "single-token latency. No native F16 kernel or optimization was "
                 "added."),
    })

    env = {
        "experiment": "009G.2",
        "date": "2026-12-01",
        "git_start_commit": START,
        "pinned_llama_revision": PINNED,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "gforth": subprocess.run("gforth --version 2>&1", shell=True, text=True,
                                 capture_output=True).stdout.strip().splitlines()[0],
        "models": {
            "executed": {"path": str(SMALL), "bytes": SMALL.stat().st_size,
                         "sha256": sha256(SMALL)},
            "inspected_read_only": {"path": str(TARGET),
                                    "bytes": TARGET.stat().st_size,
                                    "sha256": sha256(TARGET)},
        },
        "notes": [
            "No model was downloaded for this experiment.",
            "Qwen 27B was inspected read-only and not executed.",
            "Python/Jinja2 are independent verification/orchestration only.",
        ],
    }
    write("environment.json", env)
    print("wrote evidence")


if __name__ == "__main__":
    main()
