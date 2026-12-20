#!/usr/bin/env python3
"""Render concise Markdown from the archived R003.B/C derived measurements."""
import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
model = json.loads((EXP / "evidence/model-performance.json").read_text())
print("| Prompt | Backend | Cold load s | Warm prompt tok/s | Warm TTFT ms | Committed decode tok/s | Warm total ms | Effective batch | Peak RSS MiB |")
print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
for case in model["cases"]:
    d = case["derived"]
    rss = case["whole_process_peak_rss_bytes"] / 1048576
    print(f"| {case['prompt']} | {case['backend']} | {case['cold_load_us']/1e6:.3f} | "
          f"{d['warm_prompt_tps_median']:.2f} | {d['warm_ttft_us_median']/1000:.1f} | "
          f"{d['warm_committed_decode_tps_median']:.2f} | {d['warm_total_us_median']/1000:.1f} | "
          f"{d['warm_batch_median']:g} | {rss:.1f} |")

projection = json.loads((EXP / "evidence/projection-summary.json").read_text())
print("\n| Kernel | Shape / batch | Native single µs | Native 8-worker µs | GPU execution µs | GPU command µs |")
print("|---|---|---:|---:|---:|---:|")
for case in projection["cases"]:
    if case["label"] == "synthetic-control" or case["B"] not in (1, 8):
        continue
    shape = ("real 3584x1024" if case["label"].startswith("real")
             else "synthetic 6144x5120")
    print(f"| {case['kernel']} | {shape} / B={case['B']} | "
          f"{case['native_single_us']:.1f} | {case['native_pool8_us']:.1f} | "
          f"{case['gpu_execution_ms']*1000:.1f} | {case['gpu_command_ms']*1000:.1f} |")
