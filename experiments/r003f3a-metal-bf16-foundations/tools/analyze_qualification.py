#!/usr/bin/env python3
"""Parse raw R003.F.3A qualification output into structured evidence JSON."""
from __future__ import annotations
import json, re, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVID = EXP / "evidence"
RAW = EVID / "qualification-raw.log"

def kv_parse(line: str) -> dict:
    out = {}
    for tok in line.strip().split()[1:]:
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        out[k] = v
    return out

def main() -> int:
    if not RAW.exists():
        print("missing qualification-raw.log", file=sys.stderr)
        return 1
    lines = RAW.read_text().splitlines()
    rows = []
    summary_line = None
    stride = wrapper = overlay = lifecycle = None
    for ln in lines:
        if ln.startswith("BF16ROW "):
            d = kv_parse(ln)
            for k in ("pattern", "B", "M", "K", "exact", "diff_elems", "diff_bytes",
                      "nonfin_cpu", "nonfin_gpu", "nonfin_mismatch", "nonfin_bitdiff",
                      "repeat", "canary", "stack"):
                d[k] = int(d[k])
            d["max_abs"] = float(d["max_abs"])
            d["max_scaled_rel"] = float(d["max_scaled_rel"])
            rows.append(d)
        elif ln.startswith("BF16STRIDE "):
            stride = kv_parse(ln)
            for k in list(stride):
                try: stride[k] = int(stride[k])
                except ValueError: pass
        elif ln.startswith("BF16WRAPPER "):
            wrapper = kv_parse(ln); wrapper = {k: int(v) for k, v in wrapper.items()}
        elif ln.startswith("BF16OVERLAY "):
            overlay = kv_parse(ln); overlay = {k: int(v) for k, v in overlay.items()}
        elif ln.startswith("BF16LIFECYCLE "):
            lifecycle = kv_parse(ln); lifecycle = {k: int(v) for k, v in lifecycle.items()}
        elif ln.startswith("BF16SUMMARY "):
            summary_line = kv_parse(ln)
            for k in list(summary_line):
                try: summary_line[k] = int(summary_line[k])
                except ValueError: pass
    if summary_line is None:
        print("missing BF16SUMMARY", file=sys.stderr)
        return 1
    by_kernel = defaultdict(list)
    for r in rows:
        by_kernel[r["kernel"]].append(r)

    def aggregate(kernel: str) -> dict:
        rs = by_kernel[kernel]
        return {
            "rows": len(rs),
            "all_exact": all(r["exact"] == 1 for r in rs),
            "exact_rows": sum(1 for r in rs if r["exact"] == 1),
            "total_diff_elems": sum(r["diff_elems"] for r in rs),
            "total_diff_bytes": sum(r["diff_bytes"] for r in rs),
            "max_abs_error": max((r["max_abs"] for r in rs), default=0.0),
            "max_scaled_rel_error": max((r["max_scaled_rel"] for r in rs), default=0.0),
            "total_nonfin_cpu": sum(r["nonfin_cpu"] for r in rs),
            "total_nonfin_gpu": sum(r["nonfin_gpu"] for r in rs),
            "total_nonfin_mismatch": sum(r["nonfin_mismatch"] for r in rs),
            "total_nonfin_bitdiff": sum(r["nonfin_bitdiff"] for r in rs),
            "repeat_ok_all": all(r["repeat"] == 1 for r in rs),
            "canary_ok_all": all(r["canary"] == 1 for r in rs),
            "stack_ok_all": all(r["stack"] == 1 for r in rs),
            "shapes": sorted({(r["B"], r["M"], r["K"]) for r in rs}),
            "patterns": sorted({r["pattern"] for r in rs}),
        }
    aggs = {k: aggregate(k) for k in ("seq", "tree", "emu64")}
    out = {
        "assignment": "R003.F.3A",
        "qualification_kind": "bounded CPU-versus-Metal BF16 projection reference",
        "exact_gate": "emu64 only: diff_bytes==0 and diff_elems==0 and nonfin_mismatch==0 (strict production CPU contract)",
        "approximate_research_only": ["seq", "tree"],
        "rows": rows,
        "by_kernel": aggs,
        "emulators": {
            "stride": stride,
            "wrapper_canaries": wrapper,
            "overlay": overlay,
            "lifecycle": lifecycle,
        },
        "raw_summary": summary_line,
        "checks": {
            "exact_fail_zero": summary_line.get("exact_fail") == 0,
            "engineering_fail_zero": summary_line.get("engineering_fail") == 0,
            "canary_fail_zero": summary_line.get("canary_fail") == 0,
            "repeat_fail_zero": summary_line.get("repeat_fail") == 0,
            "stack_fail_zero": summary_line.get("stack_fail") == 0,
            "stride_fail_zero": summary_line.get("stride_fail") == 0,
            "host_canary_fail_zero": summary_line.get("host_canary_fail") == 0,
            "overlay_fail_zero": summary_line.get("overlay_fail") == 0,
            "lifecycle_fail_zero": summary_line.get("lifecycle_fail") == 0,
            "selector_fail_zero": summary_line.get("selector_fail") == 0,
            "live_bufs_zero": summary_line.get("live_bufs") == 0,
            "live_grps_zero": summary_line.get("live_grps") == 0,
            "stack_balanced": summary_line.get("stack_balanced") == 1,
            "emu64_all_exact_and_zero_diff": aggs["emu64"]["all_exact"] and aggs["emu64"]["total_diff_elems"] == 0 and aggs["emu64"]["total_diff_bytes"] == 0,
        },
    }
    ok = all(out["checks"].values())
    out["status"] = "PASS" if ok else "FAIL"
    (EVID / "qualification-summary.json").write_text(json.dumps(out, indent=2) + "\n")
    for k in ("seq", "tree", "emu64"):
        a = aggs[k]
        print(f"KERNEL {k}: rows={a['rows']} exact_rows={a['exact_rows']} total_diff_elems={a['total_diff_elems']} total_diff_bytes={a['total_diff_bytes']} max_abs={a['max_abs_error']:.9g} max_scaled_rel={a['max_scaled_rel_error']:.9g} nonfin_bitdiff={a['total_nonfin_bitdiff']} repeat_ok={a['repeat_ok_all']} canary_ok={a['canary_ok_all']} stack_ok={a['stack_ok_all']}")
    print("CHECKS", json.dumps(out["checks"], sort_keys=True))
    print("SUMMARY", out["status"], json.dumps(summary_line, sort_keys=True))
    return 0 if ok else 1

if __name__ == "__main__":
    raise SystemExit(main())
