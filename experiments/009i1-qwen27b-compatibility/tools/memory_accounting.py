#!/usr/bin/env python3
"""Target 27B memory accounting from the extracted profile.

Calculated estimates are separated from the actual bounded allocations measured
by tests/qwen27b-allocation-009i1.fs at 128 and 512 tokens. Larger contexts are
calculated only, as required by the assignment.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tests.test_qwen27b_compatibility_009i1 import (  # noqa: E402
    BUILD, parse_flags, run_forth,
)

EXP = ROOT / "experiments/009i1-qwen27b-compatibility"
PROFILE = json.loads((EXP / "target-model-profile.json").read_text())
M = PROFILE["dimensions"]
R = PROFILE["recurrent"]
TRUNK = PROFILE["text_trunk"]

D = M["hidden_size"]
DFF = M["feed_forward_size"]
NH = M["attention_head_count"]
NKV = M["attention_head_count_kv"]
HD = M["key_length"]
NFULL = TRUNK["full_attention_count"]
NLINEAR = TRUNK["recurrent_count"]
S_K = R["state_size"]
N_K = R["group_count_key_heads"]
N_V = R["time_step_rank_value_heads"]
CONV_DIM = R["conv_dim"]
KERNEL = R["conv_kernel"]
Q8LEN = ((max(D, DFF, CONV_DIM, R["value_dim"]) + 31) // 32) * 34

CONV_HISTORY = NLINEAR * CONV_DIM * (KERNEL - 1) * 4
DELTA_STATE = NLINEAR * N_V * S_K * S_K * 4
RECURRENT_STATE = CONV_HISTORY + DELTA_STATE
MODEL_ACTIVATIONS = 2 * D * 4
FFN_SCRATCH = (
    D * 4 + 2 * NH * HD * 4 + NH * HD * 4 * 4 + NKV * HD * 4 * 2
    + D * 4 * 4 + DFF * 4 * 3 + Q8LEN
)
RECURRENT_SCRATCH = (
    Q8LEN + D * 4 * 5 + CONV_DIM * 4 * 2 + R["value_dim"] * 4 * 4
    + N_V * 4 * 3 + N_V * 8 + CONV_DIM * (KERNEL - 1) * 4
    + R["key_dim"] * 4 * 2 + DFF * 4 * 3
)
KV_PER_POS = 2 * NFULL * NKV * HD * 4


def estimate(cap: int) -> dict:
    kv_state = KV_PER_POS * cap
    pos = cap * 8
    scores = cap * 4
    history = cap * 8
    total = (kv_state + pos + scores + RECURRENT_STATE + FFN_SCRATCH
             + RECURRENT_SCRATCH + MODEL_ACTIVATIONS + history)
    return {
        "context_capacity": cap,
        "mmap_weights_bytes": PROFILE["identity"]["file_bytes"],
        "kv_state_bytes": kv_state,
        "kv_position_table_bytes": pos,
        "attention_scores_scratch_bytes": scores,
        "convolution_history_bytes": CONV_HISTORY,
        "delta_recurrent_state_bytes": DELTA_STATE,
        "recurrent_state_bytes": RECURRENT_STATE,
        "full_attention_scratch_bytes": FFN_SCRATCH,
        "recurrent_scratch_bytes": RECURRENT_SCRATCH,
        "model_activations_bytes": MODEL_ACTIVATIONS,
        "token_history_bytes": history,
        "tokenizer_vocabulary_runtime_bytes": 0,
        "native_backend_bytes": 0,
        "model_owned_total_bytes": total,
        "legacy_reported_bytes": kv_state + pos + scores + RECURRENT_STATE + MODEL_ACTIVATIONS + history,
        "omitted_scratch_bytes": FFN_SCRATCH + RECURRENT_SCRATCH,
        "total_gib": round(total / 1024 ** 3, 6),
        "source": "calculated from target-model-profile.json",
    }


def main() -> None:
    out = run_forth(ROOT / "tests/qwen27b-allocation-009i1.fs", timeout=600)
    f = parse_flags(out)
    actual = {}
    for cap in (128, 512):
        g = lambda n: int(f[f"CAP_{cap}_{n}"])
        actual[str(cap)] = {
            "context_capacity": cap,
            "source": "actual bounded allocation",
            "q35m_alloc_bytes": g("ALLOC"),
            "legacy_q35m_mem_bytes": g("MEM"),
            "kv_including_scores_and_pos_bytes": g("KV"),
            "recurrent_state_bytes": g("RECSTATE"),
            "full_attention_scratch_bytes": g("FSCRATCH"),
            "recurrent_scratch_bytes": g("RSCRATCH"),
            "model_owned_total_bytes": g("ALLOC"),
            "released_ready": g("READY_AFTER_FREE") == 0,
            "pointers_zero": all(g(k) != 0 for k in (
                "X_ZERO", "Y_ZERO", "FSCRATCH_ZERO", "RSCRATCH_ZERO",
                "KV_ZERO", "REC_ZERO")),
        }
    estimates = {str(c): estimate(c) for c in (128, 512, 4096, 16384, 32768)}
    reference = estimate(262144)
    reference["note"] = ("advertised context; not a validated runtime capacity "
                         "and not allocated in this experiment")
    doc = {
        "schema": "forthbrain.memory-accounting.v1",
        "experiment": "009i1-qwen27b-compatibility",
        "model": {
            "file": PROFILE["identity"]["file"],
            "sha256": PROFILE["identity"]["sha256"],
            "file_bytes": PROFILE["identity"]["file_bytes"],
            "trunk_tensor_bytes": PROFILE["tensor_summary"]["trunk_tensor_bytes"],
            "mtp_tensor_bytes": PROFILE["mtp"]["tensor_bytes"],
        },
        "storage_classes": {
            "memory_mapped_weights": "read-only MAP_PRIVATE GGUF; not model-owned",
            "model_owned_allocations": "q35m/q35/q35r allocate() buffers",
            "tokenizer_vocabulary": "GGUF string/int arrays remain in the mmap; runtime tokenizer scratch is separate and was not loaded here",
            "native_backend": "zero in portable-core mode; backend buffers are not measured here",
        },
        "derived_constants": {
            "hidden_size": D, "feed_forward_size": DFF, "query_heads": NH,
            "kv_heads": NKV, "head_dim": HD, "full_attention_layers": NFULL,
            "recurrent_layers": NLINEAR, "state_size": S_K, "key_heads": N_K,
            "value_heads": N_V, "conv_dim": CONV_DIM, "conv_kernel": KERNEL,
            "q8_scratch_bytes": Q8LEN, "kv_bytes_per_position": KV_PER_POS,
            "convolution_history_bytes": CONV_HISTORY,
            "delta_recurrent_state_bytes": DELTA_STATE,
        },
        "actual_bounded_allocations": actual,
        "calculated_estimates": estimates,
        "advertised_context_reference": reference,
        "accounting_qualification": {
            "legacy": "q35m-mem-bytes = KV (including scores/position) + recurrent state + two activations + token history",
            "corrected": "q35m-alloc-bytes adds the full-attention block scratch and recurrent block scratch",
            "underreport_128_tokens": estimates["128"]["omitted_scratch_bytes"],
            "underreport_512_tokens": estimates["512"]["omitted_scratch_bytes"],
            "note": "The historical 009G.2 test constant is retained unchanged; the corrected total is reported separately.",
        },
    }
    (EXP / "memory-accounting.json").write_text(json.dumps(doc, indent=2) + "\n")
    print(json.dumps({
        "actual_128": actual["128"]["q35m_alloc_bytes"],
        "actual_512": actual["512"]["q35m_alloc_bytes"],
        "estimate_32768_gib": estimates["32768"]["total_gib"],
        "reference_262144_gib": reference["total_gib"],
        "omitted_scratch": estimates["128"]["omitted_scratch_bytes"],
    }, indent=2))


if __name__ == "__main__":
    main()
