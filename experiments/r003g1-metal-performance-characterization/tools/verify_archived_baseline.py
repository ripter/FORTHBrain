#!/usr/bin/env python3
"""R003.G.1 — Verify cited prior baseline figures against archived raw evidence."""
from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EV = EXP / "evidence"
R4D = ROOT / "experiments/r003f4d-metal-full-attention/evidence"
R3F3B = ROOT / "experiments/r003f3b-metal-bf16-projections/evidence"


def parse_kv(text: str, prefix: str) -> dict:
    for ln in text.splitlines():
        idx = ln.find(prefix)
        if idx >= 0:
            out = {}
            for tok in ln[idx + len(prefix):].strip().split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    if k == "ids":
                        out[k] = v
                        continue
                    try:
                        out[k] = int(v)
                    except ValueError:
                        out[k] = v
            return out
    return {}


def main() -> int:
    cited = {
        "27b": {
            "w3_short": {"prompt_n": 55, "g3_pf": 24.41, "g4_pf": 24.75, "g3_dc": 4.81, "g4_dc": 4.47},
            "card185": {"prompt_n": 166, "g3_pf": 20.67, "g4_pf": 21.01, "g3_dc": 3.51, "g4_dc": 2.83},
            "long512": {"prompt_n": 547, "g3_pf": 20.65, "g4_pf": 23.80, "g3_dc": 3.87, "g4_dc": 2.99},
            "long1200": {"prompt_n": 1352, "g3_pf": 15.83, "g4_pf": 19.77, "g3_dc": 2.98, "g4_dc": 1.65},
        }
    }
    hist_llama_cited = {
        "27b": {
            "w3_short": {"prompt_tokens": 55, "pf": 124.46, "dc": 12.29},
            "card185": {"prompt_tokens": 166, "pf": 170.80, "dc": 12.30},
            "long512": {"prompt_tokens": 547, "pf": 201.84, "dc": 12.27},
            "long1200": {"prompt_tokens": 1352, "pf": 198.28, "dc": 12.22},
            "08b_w3_short": {"prompt_tokens": 55, "pf": 1793.05, "dc": 188.64},
            "08b_card185": {"prompt_tokens": 166, "pf": 4411.02, "dc": 189.0},
            "08b_long512": {"prompt_tokens": 547, "pf": 5987.5, "dc": 187.52},
        }
    }
    out = {"cited_current_baseline": cited, "recomputed_from_archived_raw_logs": {}, "matches": {}}
    # recompute from archived raw bench-27b logs
    recomputed = {}
    matches = {}
    for wl, row in cited["27b"].items():
        recomputed[wl] = {}
        ok = True
        for eng, key in (("metal_g3", "g3"), ("metal_g4", "g4")):
            pfs, dcs = [], []
            for rep in (1, 2, 3):
                p = R4D / f"bench-27b-{eng}-{wl}-r{rep}.log"
                if not p.exists():
                    ok = False
                    continue
                m = parse_kv(p.read_text(errors="replace"), "MEASURED ")
                pfs.append(m["prompt_n"] / (m["prefill_us"] / 1e6))
                dcs.append(m["decode_steps"] / (m["decode_us"] / 1e6))
            if pfs:
                pf = round(statistics.median(pfs), 2)
                dc = round(statistics.median(dcs), 2)
                recomputed[wl][f"{key}_pf"] = pf
                recomputed[wl][f"{key}_dc"] = dc
                ok = ok and abs(pf - row[f"{key}_pf"]) <= 0.011 and abs(dc - row[f"{key}_dc"]) <= 0.011
            else:
                ok = False
        matches[wl] = ok
    # waits per forward from r4d raw summary (or logs)
    waits = {}
    for model in ("27b", "08b"):
        waits[model] = {}
        for eng in ("metal_g2", "metal_g3", "metal_g4"):
            # g2/g3 from r4c3 if r4d lacks g2; r4d has g3/g4
            if eng == "metal_g2":
                base = ROOT / "experiments/r003f4c3-metal-deltanet-integration/evidence"
                f = base / f"bench-{model}-metal_g2-card185-r1.log"
                prefix = "MEASURED "
            else:
                f = R4D / f"bench-{model}-{eng}-card185-r1.log"
                prefix = "MEASURED "
            if not f.exists():
                continue
            m = parse_kv(f.read_text(errors="replace"), prefix)
            chunks = (m["prompt_n"] + max(1, m.get("eff_b", 1)) - 1) // max(1, m.get("eff_b", 1))
            fwd = chunks + m["decode_steps"]
            waits[model][eng] = {"sync_waits": m.get("sync_waits"), "forward_calls": fwd,
                                 "waits_per_forward": m.get("sync_waits", 0) / fwd if fwd else None}
    # historical llama raw check
    hist = {"summary": {}, "recomputed": {}, "matches": {}, "source_sha256": {}}
    sp = R3F3B / "llamacpp-comparison-summary.json"
    rp = R3F3B / "llamacpp-comparison-raw.json"
    hist["source_sha256"]["summary"] = hashlib.sha256(sp.read_bytes()).hexdigest()
    if rp.exists():
        hist["source_sha256"]["raw"] = hashlib.sha256(rp.read_bytes()).hexdigest()
        raw = json.loads(rp.read_text())
        for tag, block in raw.items():
            if not block:
                continue
            by_w = {}
            for r in block["runs"]:
                by_w.setdefault(r["workload"], []).append(r)
            for wl, rs in by_w.items():
                key = wl if tag == "27b" else f"08b_{wl}"
                pf = round(statistics.median(r["obs"]["timings"].get("prompt_per_second", 0) for r in rs), 2)
                dc = round(statistics.median(r["obs"]["timings"].get("predicted_per_second", 0) for r in rs), 2)
                hist["recomputed"][key] = {"prompt_tokens": rs[0]["prompt_tokens"], "pf": pf, "dc": dc}
                c = hist_llama_cited["27b"].get(key)
                if c:
                    hist["matches"][key] = (abs(pf - c["pf"]) <= 0.011 and abs(dc - c["dc"]) <= 0.011
                                            and rs[0]["prompt_tokens"] == c["prompt_tokens"])
    # simulate raw log SHA list for provenance
    files = sorted(R4D.glob("bench-27b-metal_g[34]-*.log"))
    out["archived_raw_files_checked"] = len(files)
    out["recomputed_from_archived_raw_logs"] = recomputed
    out["matches"] = matches
    out["waits_per_forward"] = waits
    out["historical_llamacpp_r3f3b"] = hist
    out["waits_claims"] = {
        "27b_graph4_one_wait": waits.get("27b", {}).get("metal_g4", {}).get("waits_per_forward") == 1.0,
        "27b_graph3_17_waits": waits.get("27b", {}).get("metal_g3", {}).get("waits_per_forward") == 17.0,
        "27b_graph2_65_waits": waits.get("27b", {}).get("metal_g2", {}).get("waits_per_forward") == 65.0,
    }
    out["all_ok"] = (all(matches.values()) and all(hist["matches"].values()) and
                     all(out["waits_claims"].values()))
    EV.mkdir(parents=True, exist_ok=True)
    (EV / "archived-baseline-verification.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"ARCHIVED_BASELINE_VERIFICATION all_ok={out['all_ok']} matches={matches} "
          f"hist_matches={hist['matches']} waits={out['waits_claims']}")
    return 0 if out["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
