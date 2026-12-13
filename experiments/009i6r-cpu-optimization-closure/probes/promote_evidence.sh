#!/bin/sh
# 009I.6.R — promote reproducibility-critical evidence from build/tmp/009i6r into the
# permanent experiment archive. Raw logs are copied unmodified.
set -u
ROOT="$(pwd)"
A="$ROOT/experiments/009i6r-cpu-optimization-closure"
T="$ROOT/build/tmp/009i6r"
mkdir -p "$A/logs" "$A/probes" "$A/data"
cp "$T"/logs/*.log "$A/logs/" 2>/dev/null
cp "$T"/logs/host-state-*.txt "$A/logs/" 2>/dev/null
cp "$T"/logs/fresh-clone-*.json "$A/logs/" 2>/dev/null
cp "$T"/logs/_run_order.log "$T"/logs/_correctness_driver.out "$T"/logs/_bench_sequence.out "$T"/logs/_phase2.out "$A/logs/" 2>/dev/null
cp "$T"/scripts/*.sh "$T"/scripts/*.py "$A/probes/" 2>/dev/null
cp "$T"/data/*.json "$A/data/" 2>/dev/null
if [ -f "$T/data/adv/adv_results.json" ]; then cp "$T/data/adv/adv_results.json" "$A/data/adv-independent-results.json"; fi
if [ -d "$T/data/pyref-009i6r" ]; then rm -rf "$A/data/python-ref-fixtures"; cp -R "$T/data/pyref-009i6r" "$A/data/python-ref-fixtures"; fi
du -sh "$A" | sed 's/^/archive size: /'
find "$A" -type f | wc -l | sed 's/^/archive files: /'
