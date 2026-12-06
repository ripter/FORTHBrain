#!/usr/bin/env python3
"""R002.E — build corrected-measurements.json from archived and fresh evidence.

Every number in the output is read from a file: the archived R002.S raw log and
JSON, the archived R002.P evidence, the R002.B round captures, or the R002.E
evidence logs. Nothing is retyped by hand, so the reconciliation can be audited
against its sources.
"""
from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "experiments/r002e-research-errata"
EV = EXP / "evidence"
R002S = ROOT / "experiments/r002s-m3-max-optimization-spike"
R002B = ROOT / "experiments/r002b-benchmark-round"
R002P = ROOT / "experiments/r002p-hardware-research-preparation"

KBENCH_KEYS = [
    "q8_0_ffn_gate_M3584_K1024_nw1",
    "q8_0_ffn_gate_M3584_K1024_nw8",
    "f16_attn_q_M4096_K1024_nw1",
    "f16_attn_q_M4096_K1024_nw8",
    "bf16_attn_q_M4096_K1024_nw1",
    "bf16_attn_q_M4096_K1024_nw8",
]
KBENCH_WEIGHT_BYTES = {
    "q8_0_ffn_gate_M3584_K1024_nw1": 3584 * (1024 // 32) * 34,
    "q8_0_ffn_gate_M3584_K1024_nw8": 3584 * (1024 // 32) * 34,
    "f16_attn_q_M4096_K1024_nw1": 4096 * 1024 * 2,
    "f16_attn_q_M4096_K1024_nw8": 4096 * 1024 * 2,
    "bf16_attn_q_M4096_K1024_nw1": 4096 * 1024 * 2,
    "bf16_attn_q_M4096_K1024_nw8": 4096 * 1024 * 2,
}


def gbs_from_us(weight_bytes: int, med_us: int) -> float:
    """Decimal GB/s from bytes and microseconds."""
    return weight_bytes / (med_us * 1000.0)


def parse_r002s_raw_log() -> dict:
    """Archived R002.S kernel log: printed value is bytes/us*1000 (1e6 x GB/s)."""
    out = {}
    path = R002S / "evidence/kernel-bench-small.log"
    for line in path.read_text().splitlines():
        match = re.match(r"GEMV blk=(\d+) fmt=(\d+) M=(\d+) K=(\d+) nw=(\d+) (\S+)\s+GB/s", line.strip())
        if match:
            blk, fmt, m, k, nw, printed = match.groups()
            m, k, nw = int(m), int(k), int(nw)
            wbytes = m * (k // 32) * 34 if fmt == "8" else m * k * 2
            printed = float(printed)
            out[f"blk{blk}_fmt{fmt}_M{m}_K{k}_nw{nw}"] = {
                "printed_value_labelled_gbs": printed,
                "weight_bytes": wbytes,
                "implied_median_us": round(wbytes * 1000.0 / printed, 3),
                "corrected_weight_gbs": round(printed / 1e6, 6),
            }
        elif line.strip().startswith(("SILU_MUL", "VEC_ADD", "RMS_NORM")):
            op = line.split()[0].lower()
            ns = int(re.search(r"ns=(\d+)", line).group(1))
            out[f"elementwise_{op}"] = {"median_ns": ns}
    return out


# Explicit mapping from the R002.E/R002.S JSON key to the raw-log line key.
KEY_TO_RAW = {
    "q8_0_ffn_gate_M3584_K1024_nw1": "blk0_fmt8_M3584_K1024_nw1",
    "q8_0_ffn_gate_M3584_K1024_nw8": "blk0_fmt8_M3584_K1024_nw8",
    "f16_attn_q_M4096_K1024_nw1": "blk3_fmt1_M4096_K1024_nw1",
    "f16_attn_q_M4096_K1024_nw8": "blk3_fmt1_M4096_K1024_nw8",
    "bf16_attn_q_M4096_K1024_nw1": "blk3_fmt30_M4096_K1024_nw1",
    "bf16_attn_q_M4096_K1024_nw8": "blk3_fmt30_M4096_K1024_nw8",
}


def parse_r002e_runs() -> dict:
    out: dict[str, list[dict]] = {}
    for path in sorted(EV.glob("kernel-bench-corrected-run*.log")):
        for line in path.read_text().splitlines():
            match = re.match(
                r"R002E KBENCH key=(\S+).*wbytes=(\d+)\s+bytes=(\d+)\s+med_us=(\d+)"
                r"\s+w_gbs=(\S+)\s+gbs=(\S+)\s+gibs=(\S+)", line)
            if match:
                out.setdefault(match.group(1), []).append({
                    "run": path.name,
                    "wbytes": int(match.group(2)),
                    "bytes": int(match.group(3)),
                    "med_us": int(match.group(4)),
                    "w_gbs": float(match.group(5)),
                    "gbs": float(match.group(6)),
                    "gibs": float(match.group(7)),
                })
    return out


def parse_r002b_kernel_small() -> dict:
    path = R002B / "evidence/kern-small-08b-real-tensors.log"
    out = {}
    if not path.is_file():
        return out
    for line in path.read_text().splitlines():
        match = re.match(r"GEMV blk=(\d+) fmt=(\d+) M=(\d+) K=(\d+) nw=(\d+) (\S+)\s+GB/s", line.strip())
        if match:
            blk, fmt, m, k, nw, printed = match.groups()
            out[f"blk{blk}_fmt{fmt}_M{m}_K{k}_nw{nw}"] = {
                "printed_value_labelled_gbs": float(printed),
                "corrected_weight_gbs": round(float(printed) / 1e6, 6),
            }
        elif line.strip().startswith(("SILU_MUL", "VEC_ADD", "RMS_NORM")):
            op = line.split()[0].lower()
            out[f"elementwise_{op}"] = {"median_ns": int(re.search(r"ns=(\d+)", line).group(1))}
    return out


def parse_units_selftest() -> list[dict]:
    path = EV / "units-selftest.log"
    rows = []
    for line in path.read_text().splitlines():
        match = re.match(r"R002E UNITS bytes=(\d+) us=(\d+) gbs=(\S+)\s+gibs=(\S+)", line)
        if match:
            b, us = int(match.group(1)), int(match.group(2))
            rows.append({
                "bytes": b, "us": us,
                "tool_gbs": float(match.group(3)), "tool_gibs": float(match.group(4)),
                "recomputed_gbs": b / (us * 1000.0),
                "recomputed_gibs": b / (us * 1073.741824),
            })
    return rows


def parse_repeatability() -> dict:
    def summarise(paths):
        reps = ref = cand = 0
        for path in paths:
            for line in path.read_text().splitlines():
                if line.startswith("R002E REPEAT rep="):
                    reps += 1
                    if re.search(r"d_refserial_refpooled=[1-9]", line):
                        ref += 1
                    if re.search(r"d_candserial_candpooled=[1-9]", line):
                        cand += 1
        return {"repetitions": reps, "pooled_portable_reference_varies": ref,
                "pooled_native_candidate_varies": cand}

    pre = [EV / "oracle-repeatability.log", EV / "oracle-repeatability-run2.log",
           EV / "oracle-repeatability-run3.log"]
    post = [EV / f"oracle-repeatability-corrected-run{i}.log" for i in (1, 2, 3)]
    return {
        "case": "real-attn-q M=4096 K=1024 nw=8 (archived harness case)",
        "pre_correction_defective_fill": summarise([p for p in pre if p.is_file()]),
        "corrected_fill": summarise([p for p in post if p.is_file()]),
    }


def harness_summary() -> dict:
    out = {}
    for path in sorted(EV.glob("harness-*.log")):
        counts = {"PASS": 0, "FAIL": 0, "SKIP": 0, "INFO": 0}
        for line in path.read_text().splitlines():
            for verdict in counts:
                if line.startswith(f"R002E {verdict} "):
                    counts[verdict] += 1
        out[path.stem] = {
            "completed": "R002E DONE" in path.read_text(),
            **counts,
        }
    return out


def main() -> int:
    r002s_json = json.loads((R002S / "current-bottlenecks.json").read_text())
    fresh = r002s_json["fresh_r002s_kernel_measurements_small_model"]
    r002s_raw = parse_r002s_raw_log()
    r002b = parse_r002b_kernel_small()
    r002e = parse_r002e_runs()

    entries = []
    for key in KBENCH_KEYS:
        raw_key = KEY_TO_RAW[key]
        raw = r002s_raw.get(raw_key, {})
        json_value = fresh.get(f"{key}_gbs")
        runs = r002e.get(key, [])
        med_us = [r["med_us"] for r in runs]
        w_gbs = [r["w_gbs"] for r in runs]
        consistent = (json_value is not None and raw
                      and abs(json_value - raw["corrected_weight_gbs"]) < 0.05)
        entries.append({
            "key": key,
            "weight_bytes": KBENCH_WEIGHT_BYTES[key],
            "r002s_json_reported_gbs": json_value,
            "r002s_raw_log_printed_value": raw.get("printed_value_labelled_gbs"),
            "r002s_raw_log_implied_median_us": raw.get("implied_median_us"),
            "corrected_from_archived_raw_gbs": raw.get("corrected_weight_gbs"),
            "json_vs_archived_raw_consistent": bool(consistent),
            "json_value_reconstructible_from_archived_raw": False,
            "json_value_status": ("consistent with the archived raw log"
                                  if consistent else
                                  "UNVERIFIED: not reconstructible from any archived raw capture"),
            "r002b_fresh_gbs": (r002b.get(raw_key, {}) or {}).get("corrected_weight_gbs"),
            "r002e_targeted_runs": runs,
            "r002e_median_us": statistics.median(med_us) if med_us else None,
            "r002e_median_w_gbs": round(statistics.median(w_gbs), 4) if w_gbs else None,
            "r002e_min_max_w_gbs": [round(min(w_gbs), 4), round(max(w_gbs), 4)] if w_gbs else None,
        })

    elementwise = {}
    for op, json_key in (("silu_mul", "silu_mul_n17408_ns"),
                         ("vec_add", "vec_add_n17408_ns"),
                         ("rms_norm", "rms_norm_n17408_ns")):
        raw = r002s_raw.get(f"elementwise_{op}", {})
        elementwise[op] = {
            "r002s_json_reported_ns": fresh.get(json_key),
            "r002s_raw_log_ns": raw.get("median_ns"),
            "r002b_fresh_ns": r002b.get(f"elementwise_{op}", {}).get("median_ns"),
            "status": ("raw log line absent in the archived capture"
                       if not raw else
                       "consistent" if raw.get("median_ns") == fresh.get(json_key)
                       else "inconsistent with the archived raw log"),
        }

    traffic = json.loads((EV / "weight-traffic.json").read_text())
    repeatability = parse_repeatability()

    result = {
        "experiment": "R002.E",
        "bandwidth_unit_defect": {
            "affected_tools": [
                "experiments/r002s-m3-max-optimization-spike/tools/bench-kernels-small.fs",
                "experiments/r002p-hardware-research-preparation/tools/r002p-harness.fs",
            ],
            "historical_expression": "bytes / median_us * 1000",
            "historical_label": "GB/s",
            "error_factor": 1e6,
            "correct_decimal_gbs": "bytes / (median_us * 1000)",
            "correct_binary_gibs": "bytes / (median_us * 1073.741824)",
            "historical_files_preserved": True,
            "corrected_tools": [
                "experiments/r002e-research-errata/tools/r002e-kernel-bench.fs",
                "experiments/r002e-research-errata/tools/r002e-harness.fs",
            ],
        },
        "unit_selftest": parse_units_selftest(),
        "kernel_bandwidth_entries": entries,
        "elementwise_entries": elementwise,
        "weight_traffic_and_headroom": traffic,
        "oracle_repeatability": repeatability,
        "harness_reproduction": harness_summary(),
    }

    out = EXP / "corrected-measurements.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {out.relative_to(ROOT)}")
    for entry in entries:
        print(f"  {entry['key']:<32} json={entry['r002s_json_reported_gbs']:<8} "
              f"raw_corrected={entry['corrected_from_archived_raw_gbs']:<10} "
              f"consistent={entry['json_vs_archived_raw_consistent']} "
              f"r002e_median={entry['r002e_median_w_gbs']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
