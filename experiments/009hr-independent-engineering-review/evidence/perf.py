"""Re-score the raw 009H.1 records; no timings are collected here."""
from collections import defaultdict
from pathlib import Path
from statistics import median
import re

p = Path("experiments/009h1-native-recurrent/evidence")
groups = defaultdict(list)
for line in (p / "complete-model-benchmark.log").read_text().splitlines():
    if line.startswith("MODEL CONFIG="):
        groups[line.split("CONFIG=")[1].split(" REP")[0].strip()].append(line)
ref = (p / "llama-bench-009h1.log").read_text().splitlines()
for line in ref:
    if line.startswith("GEN_MODE="):
        groups["reference " + worker + " " + line.split()[0][9:]].append(line)
    elif line.startswith("=== THREADS="):
        worker = line.split()[1]
print("config | n | prefill ms | ttft ms | forward/decode ms [min,max] | total6 ms")
for name, records in groups.items():
    def values(key, divisor):
        return [int(re.search(rf"\b{key}=(\d+)", s)[1]) / divisor for s in records]
    pre = values("PREFILL(?:13)?_US", 1000)
    ttft = values("TTFT_US", 1000)
    decode = values("DECODE5_FWD_US", 5000)
    total = values("TOTAL6_US", 1000)
    print(f"{name} | {len(records)} | {median(pre):.3f} | {median(ttft):.3f} | "
          f"{median(decode):.4f} [{min(decode):.4f},{max(decode):.4f}] | {median(total):.3f}")
