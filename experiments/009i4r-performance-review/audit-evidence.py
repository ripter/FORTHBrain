"""Recompute selected headline results from archived measurements, without inference."""

import hashlib
import json
from pathlib import Path
import re
from statistics import median

ROOT = Path("experiments")
A = ROOT / "009i4a-performance-characterization"
C = ROOT / "009i4c-incremental-conversation"
D = ROOT / "009i4d-batched-prefill"
D1 = ROOT / "009i4d1-conversation-usability"


def read(directory, file):
    return json.loads((directory / file).read_text())


def ratio(before, after):
    return round(before / after, 4)


def conversation(mode):
    runs = mode["raw_runs"]
    for run in runs:
        turns = run["turns"]
        for metric in ("prompt_tokens", "reused_tokens", "new_prompt_tokens",
                       "prefill_us", "ttft_us", "decode_us", "total_us"):
            assert sum(turn[metric] for turn in turns) == run["sum_" + metric], metric
        for turn in turns:
            assert turn["reused_tokens"] + turn["new_prompt_tokens"] == turn["prompt_tokens"]
    return {
        "repetitions": len(runs),
        "prompt_tokens": runs[0]["sum_prompt_tokens"],
        "reused_tokens": runs[0]["sum_reused_tokens"],
        "computed_tokens": runs[0]["sum_new_prompt_tokens"],
        "median_sum_prefill_us": median(run["sum_prefill_us"] for run in runs),
        "median_sum_total_us": median(run["sum_total_us"] for run in runs),
        "median_turn5_ttft_us": median(run["turns"][4]["ttft_us"] for run in runs),
        "turn5_hidden_hashes": sorted({run["turn5_hidden_sha256"] for run in runs}),
        "turn5_logits_hashes": sorted({run["turn5_logits_sha256"] for run in runs}),
        "turn_ids_by_repetition": [[turn["ids"] for turn in run["turns"]] for run in runs],
    }


def archive_results():
    w2 = read(A, "optimization-results.json")["before_after_summary"]["qwen38_27b_w2_short"]
    before, after = w2["before_gforth_nw1"], w2["after_gforth_fast_nw10"]
    w2_before = median(before["prefill_us"]["samples"])
    w2_after = median(after["prefill_us"]["samples"])
    scaling = read(A, "worker-scaling-results.json")["complete_model_scaling_27b_after_optimizations"]

    complete = read(D, "complete-model-benchmarks.json")
    w3 = complete["qwen38_27b_nw10"]["w3_55_b1_b8_b16"]
    w3_medians = {b: median(x["prefill_us"] for x in row["samples"]) for b, row in w3.items()}
    llama = complete["pinned_llama_cpp_comparison"]["runs"]
    llama_w3 = {
        k: v["workloads"]["W3_batch_prefill"] for k, v in llama.items() if k.startswith("qwen27b")
    }

    c_raw = read(C, "conversation-benchmark.json")
    c_conversations = {
        brain: {mode: conversation(c_raw[brain][mode]) for mode in ("forced", "incremental")}
        for brain in ("qwen27b", "qwen08b", "smollm2")
    }
    d_raw = read(D, "incremental-conversation-benchmarks.json")["qwen38_27b_nw10"]
    d_conversations = {mode: conversation(d_raw[mode]) for mode in ("forced_seq_b1", "inc_seq_b1", "inc_bat_b8")}
    forced, reused_and_batched = d_conversations["forced_seq_b1"], d_conversations["inc_bat_b8"]
    smoke = (D1 / "evidence/27b-smoke.txt").read_text()
    smoke_turns = re.findall(r"stats: prompt_tokens=(\d+) reused=(\d+) new_prompt=(\d+) replay=(\S+)", smoke)
    assert len(smoke_turns) == 10 and sum(turn[-1] == "incremental" for turn in smoke_turns) == 9
    assert "context_used=187  capacity=2048  turns=20  max_tokens=1  cache_valid=1" in smoke

    return {
        "009i4a": {
            "w2_prefill_us_before_after": [w2_before, w2_after],
            "w2_prefill_speedup": ratio(w2_before, w2_after),
            "w2_decode_speedup": ratio(median(before["decode_us"]["samples"]),
                                       median(after["decode_us"]["samples"])),
            "27b_w2_decode_us_per_forward_step_by_worker": {
                row["meta"]["workers"]: round(median(row["w2_short"]["decode_us"]["samples"])
                                               / row["w2_short"]["decode_fwd_calls"], 2)
                for row in scaling
            },
            "raw_suite_sha256": hashlib.sha256((A / "evidence/broad-unittest.log").read_bytes()).hexdigest(),
        },
        "009i4c": c_conversations,
        "009i4d": {
            "w3_prefill_median_us": w3_medians,
            "w3_b8_vs_b1_prefill_ratio": ratio(w3_medians["b1"], w3_medians["b8"]),
            "w3_b8_vs_llama_prefill_ratio": {
                k: ratio(v["median_prefill_us"], w3_medians["b8"]) for k, v in llama_w3.items()
            },
            "w3_greedy_ids_by_batch": {k: v["ids"] for k, v in w3.items()},
            "w3_llama_greedy_ids": {k: v["ids"] for k, v in llama_w3.items()},
            "five_turn_27b": d_conversations,
            "five_turn_27b_speedups": {
                metric: ratio(forced[metric], reused_and_batched[metric])
                for metric in ("median_sum_prefill_us", "median_sum_total_us", "median_turn5_ttft_us")
            },
        },
        "009i4d1": {
            "27b_smoke_turns": smoke_turns,
            "broad_run_summary": read(D1, "regression-results.json")["broad_unittest_discovery"],
        },
    }


if __name__ == "__main__":
    print(json.dumps(archive_results(), indent=2))
