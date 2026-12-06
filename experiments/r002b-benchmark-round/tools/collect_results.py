#!/usr/bin/env python3
"""R002.B — parse the captured benchmark logs into a machine-readable summary.

Reads only the raw evidence logs written by run_round.py and emits
benchmark-results.json plus a human-readable digest on stdout. Every parsed
value keeps its source log and raw line so the summary can be audited against
the captures. Nothing is recomputed from anything other than the raw logs.

Usage:
  collect_results.py                 parse every available log
  collect_results.py --print         also print the digest tables
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "experiments/r002b-benchmark-round"
EVIDENCE = EXP / "evidence"
OUT = EXP / "benchmark-results.json"

KV = re.compile(r"([A-Za-z0-9_./-]+)=(-?[0-9]+(?:\.[0-9]+)?(?:e[-+]?[0-9]+)?)")


def read(name: str) -> str:
    path = EVIDENCE / f"{name}.log"
    return path.read_text(errors="replace") if path.is_file() else ""


def steps() -> list[dict]:
    manifest = EVIDENCE / "steps.jsonl"
    if not manifest.is_file():
        return []
    return [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]


def kv_fields(line: str) -> dict:
    out = {}
    for key, value in KV.findall(line):
        try:
            out[key] = float(value)
        except ValueError:
            pass
    return out


def parse_dram(text: str) -> list[dict]:
    rows = []
    for line in text.splitlines():
        if line.startswith("DRAM_READ"):
            fields = kv_fields(line)
            rows.append({
                "threads": int(fields["threads"]),
                "median_gbs": fields["median_gbs"],
                "min_gbs": fields["min_gbs"],
                "max_gbs": fields["max_gbs"],
            })
    return rows


def parse_insn_bench(text: str) -> list[dict]:
    return [dict(kv_fields(line), raw=line.strip())
            for line in text.splitlines() if line.strip() and "=" in line]


def parse_insn_probe(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def parse_kernel_small(text: str) -> list[dict]:
    """Parse bench-kernels-small.fs output.

    The archived tool prints ``bytes/median_us * 1000`` labelled "GB/s", i.e.
    B/us * 1000, which is 1e6 times the decimal GB/s value (the archived
    R002.S evidence log uses the same convention). Both the raw printed number
    and the normalised GB/s are kept.
    """
    rows = []
    for line in text.splitlines():
        if line.startswith("GEMV "):
            fields = kv_fields(line)
            row = {
                "kind": "gemv",
                "blk": int(fields.get("blk", -1)),
                "fmt": int(fields.get("fmt", -1)),
                "M": int(fields.get("M", -1)),
                "K": int(fields.get("K", -1)),
                "nw": int(fields.get("nw", -1)),
                "raw_printed_gbs": None,
                "gbs": None,
                "raw": line.strip(),
            }
            match = re.search(r"(-?[0-9.]+)\s+GB/s", row["raw"])
            if match:
                raw = float(match.group(1))
                row["raw_printed_gbs"] = raw
                row["gbs"] = raw / 1e6
            rows.append(row)
        elif line.startswith(("SILU_MUL", "VEC_ADD", "RMS_NORM")):
            fields = kv_fields(line)
            rows.append({
                "kind": "elementwise",
                "op": line.split()[0],
                "n": int(fields.get("n", -1)),
                "median_ns": fields.get("ns"),
                "raw": line.strip(),
            })
    return rows


def parse_iso(text: str) -> list[dict]:
    rows = []
    for line in text.splitlines():
        if line.startswith("ISO_GEMV"):
            fields = kv_fields(line)
            rows.append({
                "model": "27B" if "model=27B" in line else "0.8B",
                "label": re.search(r"label=(\S+)", line).group(1) if "label=" in line else None,
                "fmt": re.search(r"fmt=(\S+)", line).group(1) if "fmt=" in line else None,
                "kernel": re.search(r"kernel=(\S+)", line).group(1) if "kernel=" in line else None,
                "M": int(fields.get("M", -1)),
                "K": int(fields.get("K", -1)),
                "bytes": int(fields.get("bytes", -1)),
                "nw": int(fields.get("nw", -1)),
                "med_us": fields.get("med_us"),
                "min_us": fields.get("min_us"),
                "max_us": fields.get("max_us"),
            })
        elif line.startswith("DISPATCH_STAT"):
            fields = kv_fields(line)
            rows.append({
                "model": None,
                "label": "dispatch",
                "spin": int(fields.get("spin", -1)),
                "nw": int(fields.get("nw", -1)),
                "med_200_us": fields.get("med_200_us"),
            })
    return rows


def parse_kbench(text: str) -> list[dict]:
    rows = []
    for line in text.splitlines():
        if line.startswith("KBENCH "):
            fields = kv_fields(line)
            rows.append({
                "group": re.search(r"group=(\S+)", line).group(1),
                "fmt": int(fields.get("fmt", -1)),
                "ntensors": int(fields.get("ntensors", -1)),
                "M": int(fields.get("M", -1)),
                "K": int(fields.get("K", -1)),
                "workers": int(fields.get("workers", -1)),
                "B": int(fields.get("B", -1)),
                "rep": int(fields.get("rep", -1)),
                "seq_us": fields.get("seq_us"),
                "bat_us": fields.get("bat_us"),
            })
    return rows


def parse_r002p(text: str) -> dict:
    """Parse R002.P harness output.

    The harness prints ref_gbs/cand_gbs as B/us * 1000 (1e6 x decimal GB/s), the
    same convention as bench-kernels-small.fs; normalised values are added.
    """
    cases = []
    other_lines = 0
    for line in text.splitlines():
        if not line.startswith("R002P "):
            continue
        parts = line.split()
        if len(parts) < 3 or parts[1] not in ("PASS", "FAIL", "INFO"):
            # Registry listings, selection banners, and harness info lines.
            other_lines += 1
            continue
        verdict, kind = parts[1], parts[2]
        fields = kv_fields(line)
        case = {
            "verdict": verdict,
            "kind": kind,
            "label": re.search(r"label=(\S+)", line).group(1) if "label=" in line else None,
            "M": int(fields.get("M", -1)),
            "K": int(fields.get("K", -1)),
            "B": int(fields.get("B", -1)),
            "nw": int(fields.get("nw", -1)),
            "bytes_differ": int(fields.get("bytes_differ", -1)),
            "maxabs": fields.get("maxabs"),
            "nan": int(fields.get("nan", -1)),
            "ref_us": fields.get("ref_us"),
            "cand_us": fields.get("cand_us"),
            "ref_gbs_raw_printed": fields.get("ref_gbs"),
            "cand_gbs_raw_printed": fields.get("cand_gbs"),
        }
        if case["ref_gbs_raw_printed"] is not None:
            case["ref_gbs"] = case["ref_gbs_raw_printed"] / 1e6
        if case["cand_gbs_raw_printed"] is not None:
            case["cand_gbs"] = case["cand_gbs_raw_printed"] / 1e6
        cases.append(case)
    summary = {
        "cases": len(cases),
        "non_case_lines": other_lines,
        "pass": sum(1 for c in cases if c["verdict"] == "PASS"),
        "fail": sum(1 for c in cases if c["verdict"] == "FAIL"),
        "info": sum(1 for c in cases if c["verdict"] == "INFO"),
        "byte_identical": sum(1 for c in cases if c["bytes_differ"] == 0),
    }
    return {"summary": summary, "cases": cases}


def parse_decode(text: str, prefix: str) -> list[dict]:
    rows = []
    for line in text.splitlines():
        if "tokens=" in line and ("warmup" in line or "pass" in line):
            fields = kv_fields(line)
            label = "warmup" if "warmup" in line else re.search(r"(pass\d+)", line).group(1)
            row = {
                "label": label,
                "tokens": int(fields.get("tokens", -1)),
                "prefill_us": fields.get("prefill_us"),
                "decode_us": fields.get("decode_us"),
                "tok_per_s": fields.get("tok/s") or fields.get("tok/s(incl_sample)"),
                "ms_per_token": fields.get("ms/token(incl_sample)"),
            }
            match = re.search(r"(-?[0-9.]+)\s+tok/s", line)
            if match and row["tok_per_s"] is None:
                row["tok_per_s"] = float(match.group(1))
            rows.append(row)
    return rows


def parse_sweep(text: str) -> dict:
    meta, w1, w2 = {}, [], []
    for line in text.splitlines():
        if line.startswith("META "):
            fields = kv_fields(line)
            meta = {
                "workers": int(fields.get("workers", -1)),
                "spin": int(fields.get("spin", -1)),
                "cap": int(fields.get("cap", -1)),
                "open_us": fields.get("open_us"),
                "alloc_bytes": fields.get("alloc_bytes"),
                "profile": re.search(r"profile=(\S+)", line).group(1) if "profile=" in line else None,
            }
        elif line.startswith("WARMUP_STEP_US"):
            meta["warmup_step_us"] = kv_fields(line).get("WARMUP_STEP_US")
        elif line.startswith("W1_SINGLE"):
            fields = kv_fields(line)
            w1.append({
                "rep": int(fields.get("rep", -1)),
                "trunk_us": fields.get("trunk_us"),
                "logits_us": fields.get("logits_us"),
                "sample_us": fields.get("sample_us"),
                "total_us": fields.get("total_us"),
                "top1": int(fields.get("top1", -1)),
            })
        elif line.startswith("W2_SHORT"):
            fields = kv_fields(line)
            ids = re.search(r"ids=([0-9,]+)", line)
            w2.append({
                "rep": int(fields.get("rep", -1)),
                "prefill_us": fields.get("prefill_us"),
                "ttft_us": fields.get("ttft_us"),
                "gen_tokens": int(fields.get("gen_tokens", -1)),
                "decode_us": fields.get("decode_us"),
                "decode_fwd_us": fields.get("decode_fwd_us"),
                "sample_us": fields.get("sample_us"),
                "total_us": fields.get("total_us"),
                "stop": int(fields.get("stop", -1)),
                "ids": [int(t) for t in ids.group(1).split(",")] if ids else [],
            })
    out = {"meta": meta, "w1": w1, "w2": w2}
    if w1:
        totals = [r["total_us"] for r in w1 if r["total_us"] is not None]
        if totals:
            out["w1_median_total_us"] = statistics.median(totals)
    if w2:
        prefill = [r["prefill_us"] for r in w2 if r["prefill_us"] is not None]
        decode = [r["decode_us"] for r in w2 if r["decode_us"] is not None]
        gen = [r["gen_tokens"] for r in w2 if r["gen_tokens"] > 1]
        if prefill:
            out["w2_median_prefill_us"] = statistics.median(prefill)
            out["w2_median_prefill_tok_per_s"] = round(13 / (statistics.median(prefill) / 1e6), 3)
        if decode and gen:
            steps = statistics.median([g - 1 for g in gen])
            med = statistics.median(decode)
            out["w2_median_decode_us"] = med
            out["w2_median_decode_ms_per_token"] = round(med / steps / 1000, 3)
            out["w2_median_decode_tok_per_s"] = round(steps / (med / 1e6), 3)
    return out


def parse_llama(text: str) -> dict:
    """Parse the archived 009I.4A llama-bench-all output.

    Single-token steps are printed as LLAMA_W1; prompt workloads (W2/W3) are
    printed as LLAMA_GEN with a prefill mode of batch_prefill or seq_prefill.
    """
    rows, load, rss = [], {}, {}
    for line in text.splitlines():
        if line.startswith("LLAMA_LOAD"):
            fields = kv_fields(line)
            load = {
                "repack": int(fields.get("repack", -1)),
                "ctx": int(fields.get("ctx", -1)),
                "vocab": int(fields.get("vocab", -1)),
                "model_load_us": fields.get("model_load_us"),
                "ctx_init_us": fields.get("ctx_init_us"),
                "total_load_us": fields.get("total_load_us"),
            }
        elif line.startswith("LLAMA_W1"):
            fields = kv_fields(line)
            rows.append({
                "workload": "W1",
                "nt": int(fields.get("nt", -1)),
                "rep": int(fields.get("rep", -1)),
                "trunk_us": fields.get("trunk_us"),
                "full_us": fields.get("full_us"),
                "top1": int(fields.get("top1", -1)),
            })
        elif line.startswith("LLAMA_GEN"):
            fields = kv_fields(line)
            ids = re.search(r"ids=([0-9,]+)", line)
            fwd = int(fields.get("fwd_calls", 0)) or None
            decode_fwd = fields.get("decode_fwd_us")
            rows.append({
                "workload": re.search(r"work=(\S+)", line).group(1),
                "mode": re.search(r"mode=(\S+)", line).group(1),
                "nt": int(fields.get("nt", -1)),
                "rep": int(fields.get("rep", -1)),
                "prompt_tokens": int(fields.get("prompt", -1)),
                "gen_tokens": int(fields.get("gen", -1)),
                "fwd_calls": fwd,
                "prefill_us": fields.get("prefill_us"),
                "ttft_us": fields.get("ttft_us"),
                "decode_fwd_us": decode_fwd,
                "sample_us": fields.get("sample_us"),
                "total_us": fields.get("total_us"),
                "decode_ms_per_token": (round(decode_fwd / fwd / 1000.0, 3)
                                        if decode_fwd and fwd else None),
                "ids": [int(t) for t in ids.group(1).split(",")] if ids else [],
            })
        elif line.startswith("LLAMA_RSS"):
            rss = {"max_rss_bytes": kv_fields(line).get("max_rss_bytes")}
    return {"load": load, "rows": rows, "rss": rss}


def parse_gate_identity(text: str) -> dict:
    return {
        "probe_ok_marker": "R002S_STABILITY_OK" in text,
        "identical_lines": [line.strip() for line in text.splitlines()
                            if "identical" in line],
        "pass_lines": [line.strip() for line in text.splitlines()
                       if line.strip().endswith("ok")],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--print", dest="show", action="store_true")
    args = parser.parse_args()

    manifest = steps()
    result = {
        "experiment": "R002.B",
        "generated_from": "raw evidence logs only",
        "steps": [{k: v for k, v in s.items() if k != "argv"} for s in manifest],
        "hardware": {
            "dram_read": parse_dram(read("hw-dram-read-bw")),
            "insn_probe": parse_insn_probe(read("hw-insn-probe")),
            "insn_bench": parse_insn_bench(read("hw-insn-bench")),
        },
        "gates": {
            "fullstack_identity_probe": parse_gate_identity(read("gate-fullstack-identity-probe")),
            "27b_identity_runs": [
                {"name": name,
                 "ok": "OK" in read(name) or "ok" in read(name),
                 "tail": read(name).strip().splitlines()[-3:]}
                for name in ("gate-27b-1w-vs-10w-identity-a", "gate-27b-1w-vs-10w-identity-b")
            ],
        },
        "kernels": {
            "small_08b_real_tensors": parse_kernel_small(read("kern-small-08b-real-tensors")),
            "isolated_scaling": {},
            "batched_gemm_vs_gemv": parse_kbench(read("kern-batched-gemm-vs-gemv-sweep")),
            "r002p_harness_selfcheck": parse_r002p(read("kern-r002p-harness-selfcheck")),
        },
        "model": {
            "decode_08b_8w": parse_decode(read("model-08b-decode-8w"), "R002S_08B"),
            "decode_27b_10w": parse_decode(read("model-27b-decode-10w"), "R002S_27B"),
            "mode_08b": {
                backend: parse_decode(read(f"model-08b-{backend}-1w"), "R002B_08B_MODE")
                for backend in ("portable", "native")
            },
            "sweeps": {"08b": {}, "27b": {}},
        },
        "reference": {
            "llama_08b": parse_llama(read("ref-llama-08b-nt1-nt8")),
            "llama_27b": parse_llama(read("ref-llama-27b-nt10-nt12")),
        },
    }

    for s in manifest:
        name = s["name"]
        match = re.match(r"kern-iso-(08b|27b)-nw(\d+)$", name)
        if match:
            key = f"{match.group(1)}-nw{match.group(2)}"
            result["kernels"]["isolated_scaling"][key] = parse_iso(read(name))
        match = re.match(r"model-sweep-(08b|27b)-nw(\d+)$", name)
        if match:
            key = f"nw{match.group(2)}"
            result["model"]["sweeps"][match.group(1)][key] = parse_sweep(read(name))

    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")

    if args.show:
        dram = result["hardware"]["dram_read"]
        if dram:
            print("\nDRAM read ceiling (GB/s, median of 7):")
            for row in dram:
                print(f"  threads={row['threads']:>2}  median={row['median_gbs']:.2f}  "
                      f"min={row['min_gbs']:.2f}  max={row['max_gbs']:.2f}")
        for model in ("08b", "27b"):
            sweep = result["model"]["sweeps"][model]
            if not sweep:
                continue
            print(f"\n{model.upper()} complete-model worker sweep (W2 median):")
            for key in sorted(sweep, key=lambda k: int(k[2:])):
                data = sweep[key]
                if "w2_median_decode_tok_per_s" in data:
                    print(f"  {key:>5}: prefill={data.get('w2_median_prefill_tok_per_s')} tok/s  "
                          f"decode={data.get('w2_median_decode_ms_per_token')} ms/tok "
                          f"({data.get('w2_median_decode_tok_per_s')} tok/s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
