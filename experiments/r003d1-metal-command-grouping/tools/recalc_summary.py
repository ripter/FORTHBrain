#!/usr/bin/env python3
"""Independently recalculate all R003.D.1 benchmark medians from raw logs."""
from __future__ import annotations
import json
from pathlib import Path
import re
import statistics

EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"


def parse_log(path: Path) -> dict:
    text = path.read_text()
    rows = []
    for m in re.finditer(r"R003_MEASURE([^\n]+)", text):
        fields = {}
        for k, v in re.findall(r"([A-Za-z0-9_]+)=([^\s]+)", m.group(1)):
            fields[k] = int(v) if re.fullmatch(r"-?[0-9]+", v) else v
        rows.append(fields)
    rss = re.search(r"([0-9]+)\s+maximum resident set size", text)
    startup = re.search(r"R003_STARTUP_US=([0-9]+)", text)
    ids = re.findall(r"^ids=([0-9,]+)$", text, re.MULTILINE)
    return {
        "rows": rows,
        "peak_rss_bytes": int(rss.group(1)) if rss else None,
        "cold_load_us": int(startup.group(1)) if startup else None,
        "ids": ids,
    }


def main() -> int:
    manifest = json.loads((EVIDENCE / "bench-manifest.json").read_text())
    grouped: dict[tuple[str, str], list[dict]] = {}
    for entry in manifest["entries"]:
        p = EXP / entry["log"]
        parsed = parse_log(p)
        assert len(parsed["rows"]) == 2, f"expected 2 rows in {p}"
        cold, warm = parsed["rows"][0], parsed["rows"][1]
        delta_fields = (
            "projections", "dispatches", "cmd_buffers", "commits", "sync_waits",
            "grouped_cmds", "overlapped_cmds", "input_uploads", "cpu_q8_fallbacks",
            "gpu_exec_us", "gpu_command_us", "gpu_submit_us", "gpu_wait_us",
        )
        deltas = {k: warm[k] - cold[k] for k in delta_fields}
        prompt_tps = warm["prompt_tokens"] * 1_000_000.0 / warm["prefill_us"]
        decode_tps = (warm["generated"] - 1) * 1_000_000.0 / warm["decode_us"] if warm["generated"] > 1 else 0.0
        sample = {
            "rep": entry["rep"],
            "log": entry["log"],
            "cold_load_us": parsed["cold_load_us"],
            "peak_rss_mib": parsed["peak_rss_bytes"] / (1024 * 1024) if parsed["peak_rss_bytes"] else None,
            "prompt_tokens": warm["prompt_tokens"],
            "generated": warm["generated"],
            "batch": warm["batch"],
            "prefill_us": warm["prefill_us"],
            "decode_us": warm["decode_us"],
            "ttft_us": warm["ttft_us"],
            "total_us": warm["total_us"],
            "prompt_tps": prompt_tps,
            "committed_decode_tps": decode_tps,
            "ids": parsed["ids"][-1] if parsed["ids"] else "",
            "deltas": deltas,
        }
        grouped.setdefault((entry["prompt"], entry["config"]), []).append(sample)

    summary = {"ok": True, "model": manifest["model"], "reps": manifest["reps"], "max_new": manifest["max_new"], "cases": {}}
    for (prompt_name, cfg_name), samples in sorted(grouped.items()):
        assert len({s["ids"] for s in samples}) == 1, f"inconsistent token IDs in {prompt_name}/{cfg_name}"
        med = {
            "prompt_tokens": int(statistics.median(s["prompt_tokens"] for s in samples)),
            "generated": int(statistics.median(s["generated"] for s in samples)),
            "batch": int(statistics.median(s["batch"] for s in samples)),
            "cold_load_ms": round(statistics.median(s["cold_load_us"] for s in samples) / 1000.0, 2),
            "prefill_ms": round(statistics.median(s["prefill_us"] for s in samples) / 1000.0, 2),
            "ttft_ms": round(statistics.median(s["ttft_us"] for s in samples) / 1000.0, 2),
            "decode_ms": round(statistics.median(s["decode_us"] for s in samples) / 1000.0, 2),
            "total_ms": round(statistics.median(s["total_us"] for s in samples) / 1000.0, 2),
            "prompt_tps": round(statistics.median(s["prompt_tps"] for s in samples), 2),
            "committed_decode_tps": round(statistics.median(s["committed_decode_tps"] for s in samples), 2),
            "peak_rss_mib": round(statistics.median(s["peak_rss_mib"] for s in samples), 1),
            "deltas": {
                k: round(statistics.median(s["deltas"][k] for s in samples), 1)
                for k in samples[0]["deltas"]
            },
            "ids": samples[0]["ids"],
            "raw_samples": samples,
        }
        summary["cases"].setdefault(prompt_name, {})[cfg_name] = med

    # Verify identical generated IDs across all 3 configs for each prompt
    for prompt_name, cfgs in summary["cases"].items():
        id_set = {v["ids"] for v in cfgs.values()}
        assert len(id_set) == 1, f"ID mismatch across configs for {prompt_name}: { {k: v['ids'] for k, v in cfgs.items()} }"
        s_sync = cfgs["metal-sync"]
        s_grp = cfgs["metal-grouped"]
        summary["cases"][prompt_name]["speedup_grouped_vs_sync"] = {
            "prompt_tps_ratio": round(s_grp["prompt_tps"] / s_sync["prompt_tps"], 3),
            "committed_decode_tps_ratio": round(s_grp["committed_decode_tps"] / s_sync["committed_decode_tps"], 3),
            "total_ms_ratio": round(s_sync["total_ms"] / s_grp["total_ms"], 3),
            "total_ms_saved": round(s_sync["total_ms"] - s_grp["total_ms"], 2),
            "cmd_buffer_reduction": int(s_sync["deltas"]["cmd_buffers"] - s_grp["deltas"]["cmd_buffers"]),
            "blocking_overhead_ms_saved": round((s_sync["deltas"]["gpu_command_us"] - s_grp["deltas"]["gpu_command_us"]) / 1000.0, 2),
            "wait_ms_saved": round((s_sync["deltas"]["gpu_wait_us"] - s_grp["deltas"]["gpu_wait_us"]) / 1000.0, 2),
        }

    (EVIDENCE / "performance-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for prompt_name, cfgs in summary["cases"].items():
        print(f"=== {prompt_name} ===")
        for cfg in ("native-r002", "metal-sync", "metal-grouped"):
            c = cfgs[cfg]
            d = c["deltas"]
            print(f"  {cfg:14s}: prompt={c['prompt_tps']:6.2f} t/s  ttft={c['ttft_ms']:7.2f}ms  "
                  f"decode={c['committed_decode_tps']:5.2f} t/s  total={c['total_ms']:7.2f}ms  "
                  f"rss={c['peak_rss_mib']:6.1f}MiB  cmds={int(d['cmd_buffers'])}  "
                  f"ovl={int(d['overlapped_cmds'])}  gpu_exec={d['gpu_exec_us']/1000:.1f}ms  "
                  f"gpu_cmd={d['gpu_command_us']/1000:.1f}ms  gpu_wait={d['gpu_wait_us']/1000:.1f}ms")
        sp = cfgs["speedup_grouped_vs_sync"]
        print(f"  grouped/sync  : prompt {sp['prompt_tps_ratio']}x, decode {sp['committed_decode_tps_ratio']}x, "
              f"total {sp['total_ms_ratio']}x (-{sp['total_ms_saved']}ms), "
              f"cmds -{sp['cmd_buffer_reduction']}, wait -{sp['wait_ms_saved']}ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
