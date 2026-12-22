#!/usr/bin/env python3
"""Independently recalculate all R003.F.4A summary metrics directly from raw .log files."""
from __future__ import annotations
import json
import re
import statistics
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
EVID = EXP / "evidence"


def parse_kv(text: str, prefix: str) -> dict:
    for ln in text.splitlines():
        idx = ln.find(prefix)
        if idx >= 0:
            out = {}
            for tok in ln[idx + len(prefix):].strip().split():
                if "=" not in tok:
                    continue
                k, v = tok.split("=", 1)
                if k == "ids":
                    out[k] = [int(x) for x in v.split(",") if x]
                else:
                    try:
                        out[k] = int(v)
                    except ValueError:
                        out[k] = v
            return out
    return {}


def parse_rss(text: str) -> int:
    m = re.search(r"(\d+)\s+maximum resident set size", text)
    return int(m.group(1)) if m else 0


def summarize_model(tag: str) -> dict:
    groups: dict[tuple[str, str], list[dict]] = {}
    for lp in sorted(EVID.glob(f"bench-{tag}-*-r*.log")):
        m = re.fullmatch(rf"bench-{tag}-(.+)-([^-]+)-r(\d+)\.log", lp.name)
        if not m:
            continue
        engine, wl, rep = m.group(1), m.group(2), int(m.group(3))
        txt = lp.read_text()
        meas = parse_kv(txt, "MEASURED ")
        if not meas:
            continue
        pf_tps = meas["prompt_n"] / (meas["prefill_us"] / 1e6) if meas.get("prefill_us", 0) > 0 else 0.0
        dc_tps = meas["decode_steps"] / (meas["decode_us"] / 1e6) if meas.get("decode_us", 0) > 0 else 0.0
        groups.setdefault((wl, engine), []).append({
            "rep": rep,
            "log": lp.name,
            "prompt_n": meas["prompt_n"],
            "decode_steps": meas["decode_steps"],
            "prefill_ms": meas["prefill_us"] / 1e3,
            "decode_ms": meas["decode_us"] / 1e3,
            "ttft_ms": meas["ttft_us"] / 1e3,
            "total_ms": meas["total_us"] / 1e3,
            "prefill_tps": pf_tps,
            "decode_tps": dc_tps,
            "cmd_bufs": meas.get("cmd_bufs", 0),
            "sync_waits": meas.get("sync_waits", 0),
            "dispatches": meas.get("dispatches", 0),
            "graph_chains": meas.get("graph_chains", 0),
            "graph_saved_waits": meas.get("graph_saved_waits", 0),
            "graph_barriers": meas.get("graph_barriers", 0),
            "peak_rss_mib": parse_rss(txt) / (1024 * 1024),
            "ids": meas.get("ids", []),
        })

    summary = {}
    for (wl, engine), rows in sorted(groups.items()):
        rows.sort(key=lambda x: x["rep"])
        ids_unique = len({tuple(r["ids"]) for r in rows})
        summary.setdefault(wl, {})[engine] = {
            "n_reps": len(rows),
            "prompt_n": rows[0]["prompt_n"],
            "decode_steps": rows[0]["decode_steps"],
            "prefill_tps_median": round(statistics.median(r["prefill_tps"] for r in rows), 2),
            "prefill_tps_min": round(min(r["prefill_tps"] for r in rows), 2),
            "prefill_tps_max": round(max(r["prefill_tps"] for r in rows), 2),
            "decode_tps_median": round(statistics.median(r["decode_tps"] for r in rows), 2),
            "decode_tps_min": round(min(r["decode_tps"] for r in rows), 2),
            "decode_tps_max": round(max(r["decode_tps"] for r in rows), 2),
            "ttft_ms_median": round(statistics.median(r["ttft_ms"] for r in rows), 1),
            "total_ms_median": round(statistics.median(r["total_ms"] for r in rows), 1),
            "cmd_bufs": rows[0]["cmd_bufs"],
            "sync_waits": rows[0]["sync_waits"],
            "dispatches": rows[0]["dispatches"],
            "graph_chains": rows[0]["graph_chains"],
            "graph_saved_waits": rows[0]["graph_saved_waits"],
            "graph_barriers": rows[0]["graph_barriers"],
            "peak_rss_mib_max": round(max(r["peak_rss_mib"] for r in rows), 1),
            "ids_consistent": (ids_unique == 1),
            "ids": rows[0]["ids"],
            "raw_logs": [r["log"] for r in rows],
        }
    return summary


def main() -> int:
    out = {
        "source": "recalculated directly from raw evidence/bench-*.log and evidence/profile-*.log",
        "models": {},
        "profile_delta": {},
    }
    for tag in ("27b", "08b"):
        out["models"][tag] = summarize_model(tag)

    # Compute profile before/after delta directly from raw profile logs
    for bf16 in ("auto", "strict"):
        p_g0 = EVID / f"profile-baseline-{bf16}.log"
        p_g1 = EVID / f"profile-graph-{bf16}.log"
        if not (p_g0.exists() and p_g1.exists()):
            continue
        def load_prof(p: Path) -> dict:
            d = {}
            for ln in p.read_text().splitlines():
                if ln.startswith("PROF "):
                    kv = parse_kv(ln, "PROF ")
                    d[kv["label"]] = kv
            return d
        r0 = load_prof(p_g0)
        r1 = load_prof(p_g1)
        def net(r: dict, k: str) -> float:
            return r["p16_plus_d16"][k] - r["p16_only"][k]
        out["profile_delta"][bf16] = {
            "decode16_net": {
                k: {"g0": net(r0, k), "g1": net(r1, k), "delta": net(r1, k) - net(r0, k)}
                for k in ("wall_us", "c_cmds", "c_disp", "c_bar", "c_gpu_us", "c_true_sync_us",
                          "c_enc_us", "c_com_us", "c_qdelay_us", "c_postw_us", "c_wait_us",
                          "c_idle_gap_us", "c_ul_us", "c_ul_b", "c_dl_us", "c_dl_b", "q35_ffn_us", "q35r_ffn_us")
            },
            "prefill_card185": {
                k: {"g0": r0["prefill_prompt"][k], "g1": r1["prefill_prompt"][k],
                    "delta": r1["prefill_prompt"][k] - r0["prefill_prompt"][k]}
                for k in ("wall_us", "c_cmds", "c_disp", "c_bar", "c_gpu_us", "c_true_sync_us",
                          "c_enc_us", "c_com_us", "c_qdelay_us", "c_postw_us", "c_wait_us",
                          "c_idle_gap_us", "c_ul_us", "c_ul_b", "c_dl_us", "c_dl_b", "q35_ffn_us", "q35r_ffn_us")
            },
        }

    (EVID / "performance-summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print("WROTE evidence/performance-summary.json")
    for tag, mdata in out["models"].items():
        for wl, engs in mdata.items():
            print(f"[{tag} {wl}]")
            for eng, s in engs.items():
                print(f"  {eng:16s}: pf={s['prefill_tps_median']:6.2f} dc={s['decode_tps_median']:5.2f} "
                      f"cmds={s['cmd_bufs']} waits={s['sync_waits']} saved={s['graph_saved_waits']} "
                      f"rss={s['peak_rss_mib_max']:.0f}MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
