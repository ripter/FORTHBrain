#!/usr/bin/env python3
"""012D independent reconciliation of the pooled worst-case benchmark ratios.

Two published sets of "pooled worst-case" F/L ratios disagree:

  review (012A REPORT.md / research_notes/performance.md)
        1.721 / 1.571 (prefill, W3/CARD), 1.408 / 1.392 (decode, W3/CARD)
  012B recalculation (public-claims-correction-matrix.md, docs/benchmarks.md)
        1.79 / 1.58 (prefill, W3/CARD), 1.47 / 1.45 (committed-forward decode)

This probe recomputes both from the archived 011A raw BENCH rows and records
which quantity each set actually measures, plus the exact source rows.

Raw sources (digests checked against 012B benchmark-recalculation.json):
  experiments/011a-public-release-engineering/logs/cpu-bench-stage1.log  (screen)
  experiments/011a-public-release-engineering/logs/cpu-bench-stage2.log  (confirmation)

usage: python3 experiments/012d-independent-final-verification/probes/reconcile_ratios.py
Writes experiments/012d-independent-final-verification/benchmark-ratio-reconciliation.json
"""
from __future__ import annotations

import hashlib
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LOGS = ROOT / "experiments/011a-public-release-engineering/logs"
STAGE1 = LOGS / "cpu-bench-stage1.log"
STAGE2 = LOGS / "cpu-bench-stage2.log"
OUT = ROOT / "experiments/012d-independent-final-verification/benchmark-ratio-reconciliation.json"
EXPECTED_DIGESTS = {
    "cpu-bench-stage1.log": "b41d74d88182f632cb831c00c784e54ae8f7d0be09bf516bae4c59ec633798a6",
    "cpu-bench-stage2.log": "d03cb8a4ce178628c07fd22e1ad2f4589096d7539e1f059f2ed35cdc6b3c9b12",
}

HDR = re.compile(r"^=== (\w+)(?: repack=(\d))? (stage\d)(?: nt=(\d+)| nts=\[([^\]]+)\]) rc=(\d+) max_rss=(\d+) ===")
KV = re.compile(r"(\w+)=([^\s]+)")
COLS = ("prefill_us", "decode_fwd_us", "decode_us")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse(path: Path, stage: str) -> list[dict]:
    rows = []
    cur = None
    for raw in path.read_text().splitlines():
        m = HDR.match(raw)
        if m:
            cur = {"stage": m.group(3), "engine": m.group(1), "repack": m.group(2)}
            continue
        if not raw.startswith("BENCH "):
            continue
        kv = dict(KV.findall(raw[6:]))
        if "prefill_us" not in kv:
            continue
        eng = ("llama_cpp_repack" + kv["repack"]) if kv["engine"] == "llama_cpp" else kv["engine"]
        rows.append({
            "stage": cur["stage"] if cur else stage,
            "engine": eng,
            "nt": int(kv["nt"]) if "nt" in kv else None,
            "prompt": kv["prompt"],
            "rep": int(kv["rep"]),
            "np": int(kv["np"]),
            "gen": int(kv["gen"]),
            "fwd_calls": int(kv["fwd_calls"]),
            "prefill_us": int(kv["prefill_us"]),
            "decode_fwd_us": int(kv["decode_fwd_us"]),
            "decode_us": int(kv["decode_us"]),
            "sample_us": int(kv["sample_us"]),
            "total_us": int(kv["total_us"]),
            "ids": kv["ids"],
            "line": raw.strip(),
        })
    return rows


def row_extremes(rows: list[dict], prompt: str, col: str) -> dict:
    f = [r for r in rows if r["prompt"] == prompt and r["engine"] == "forthbrain"]
    l = [r for r in rows if r["prompt"] == prompt and r["engine"].startswith("llama_cpp")]
    fmax = max(f, key=lambda r: r[col])
    lmin = min(l, key=lambda r: r[col])
    return {
        "definition": f"fastest single llama.cpp row (minimum {col}) divided by slowest single "
                      f"FORTHBrain row (maximum {col}); no per-cell aggregation",
        "llama_fastest_us": lmin[col],
        "llama_fastest_cell": f"{lmin['engine']} nt={lmin['nt']} rep={lmin['rep']}",
        "llama_fastest_line": lmin["line"],
        "forthbrain_slowest_us": fmax[col],
        "forthbrain_slowest_cell": f"{fmax['engine']} nt={fmax['nt']} rep={fmax['rep']}",
        "forthbrain_slowest_line": fmax["line"],
        "ratio": round(lmin[col] / fmax[col], 4),
        "ratio_4dp": f"{lmin[col] / fmax[col]:.4f}",
    }


def median_extremes(rows: list[dict], prompt: str, col: str) -> dict:
    cells: dict[tuple, list[int]] = {}
    for r in rows:
        if r["prompt"] != prompt:
            continue
        cells.setdefault((r["engine"], r["nt"]), []).append(r[col])
    med = {k: statistics.median(v) for k, v in cells.items()}
    f = {k: v for k, v in med.items() if k[0] == "forthbrain"}
    l = {k: v for k, v in med.items() if k[0].startswith("llama_cpp")}
    fk = max(f, key=lambda k: f[k])
    lk = min(l, key=lambda k: l[k])
    return {
        "definition": f"fastest llama.cpp cell median (minimum median {col}) divided by slowest "
                      f"FORTHBrain cell median (maximum median {col})",
        "llama_fastest_cell": f"{lk[0]} nt={lk[1]}",
        "llama_fastest_median_us": l[lk],
        "llama_cell_n": len(cells[lk]),
        "forthbrain_slowest_cell": f"{fk[0]} nt={fk[1]}",
        "forthbrain_slowest_median_us": f[fk],
        "forthbrain_cell_n": len(cells[fk]),
        "ratio": round(l[lk] / f[fk], 4),
        "ratio_4dp": f"{l[lk] / f[fk]:.4f}",
    }


def best_per_engine(rows: list[dict], prompt: str, col: str) -> dict:
    cells: dict[tuple, list[int]] = {}
    for r in rows:
        if r["prompt"] != prompt:
            continue
        cells.setdefault((r["engine"], r["nt"]), []).append(r[col])
    med = {k: statistics.median(v) for k, v in cells.items()}
    f = {k: v for k, v in med.items() if k[0] == "forthbrain"}
    l1 = {k: v for k, v in med.items() if k[0] == "llama_cpp_repack1"}
    fb = min(f, key=lambda k: f[k])          # fastest F = smallest duration
    lb = min(l1, key=lambda k: l1[k])         # fastest L1
    return {
        "definition": f"published headline basis: rate ratio of best FORTHBrain cell median {col} "
                      f"over best llama.cpp repack=1 cell median {col}, i.e. llama duration / "
                      f"FORTHBrain duration",
        "forthbrain_best_cell": f"{fb[0]} nt={fb[1]}",
        "forthbrain_best_median_us": f[fb],
        "llama_best_cell": f"{lb[0]} nt={lb[1]}",
        "llama_best_median_us": l1[lb],
        "rate_ratio": round(l1[lb] / f[fb], 4),
        "rate_ratio_4dp": f"{l1[lb] / f[fb]:.4f}",
        "duration_ratio_F_over_L": round(f[fb] / l1[lb], 4),
    }


def main() -> None:
    digests = {p.name: sha256(p) for p in (STAGE1, STAGE2)}
    s1 = parse(STAGE1, "stage1")
    s2 = parse(STAGE2, "stage2")
    out: dict = {
        "schema_version": "1.0.0",
        "assignment": "012D",
        "question": "Do the review's pooled worst-case ratios (1.721/1.571/1.408/1.392) and the "
                    "012B recalculation (1.79/1.58/1.47/1.45) measure the same quantity?",
        "sources": {
            "stage1_screen": {"path": str(STAGE1.relative_to(ROOT)), "sha256": digests[STAGE1.name],
                              "timed_rows": len(s1)},
            "stage2_confirmation": {"path": str(STAGE2.relative_to(ROOT)), "sha256": digests[STAGE2.name],
                                    "timed_rows": len(s2)},
            "digests_match_012b_record": digests == EXPECTED_DIGESTS,
        },
        "published_sets": {
            "review_012a": {"prefill_W3": 1.721, "prefill_CARD": 1.571,
                            "decode_W3": 1.408, "decode_CARD": 1.392,
                            "source": "experiments/012a-adversarial-public-review/REPORT.md:147; "
                                      "research_notes/performance.md:43",
                            "quoted_pairs_us": {"prefill_W3": "4934266/2866645",
                                                "prefill_CARD": "15920241/10134588",
                                                "decode_W3": "2556898/1815758",
                                                "decode_CARD": "2557804/1837518"}},
            "recalculation_012b": {"prefill_W3": 1.79, "prefill_CARD": 1.58,
                                   "decode_W3": 1.47, "decode_CARD": 1.45,
                                   "source": "experiments/012b-adversarial-claims-remediation/"
                                             "public-claims-correction-matrix.md:107; docs/benchmarks.md:38"},
        },
        "recomputed": {},
    }
    for label, rows in (("stage2_confirmation", s2), ("stage1_screen", s1), ("stage1+stage2_pooled", s1 + s2)):
        block = {}
        for prompt in ("W3", "CARD"):
            for col in COLS:
                key = f"{prompt}.{col}"
                block[key] = {
                    "row_extremes": row_extremes(rows, prompt, col),
                    "median_extremes": median_extremes(rows, prompt, col),
                }
        out["recomputed"][label] = block
    out["recomputed"]["stage2_confirmation_best_per_engine_repack1"] = {
        f"{p}.{c}": best_per_engine(s2, p, c) for p in ("W3", "CARD") for c in COLS
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")
    for label in ("stage2_confirmation", "stage1_screen", "stage1+stage2_pooled"):
        print(f"\n== {label}")
        for prompt in ("W3", "CARD"):
            for col in COLS:
                b = out["recomputed"][label][f"{prompt}.{col}"]
                r, m = b["row_extremes"], b["median_extremes"]
                print(f"  {prompt:4s} {col:13s} row-extreme {r['llama_fastest_us']:>9d}/"
                      f"{r['forthbrain_slowest_us']:>9d} = {r['ratio_4dp']:>7s}   "
                      f"median-extreme {m['llama_fastest_median_us']:>11.1f}/"
                      f"{m['forthbrain_slowest_median_us']:>11.1f} = {m['ratio_4dp']:>7s}")
    print("\n== stage2 best-per-engine vs repack=1 (published headline basis)")
    for prompt in ("W3", "CARD"):
        for col in COLS:
            b = out["recomputed"]["stage2_confirmation_best_per_engine_repack1"][f"{prompt}.{col}"]
            print(f"  {prompt:4s} {col:13s} {b['forthbrain_best_median_us']:.0f} vs "
                  f"{b['llama_best_median_us']:.0f} = {b['rate_ratio_4dp']}")


if __name__ == "__main__":
    main()
