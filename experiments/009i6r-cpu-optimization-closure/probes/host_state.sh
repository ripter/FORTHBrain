#!/bin/sh
# 009I.6.R — host-resource snapshot (read-only; never terminates any process).
# Usage: sh host_state.sh <label>
LABEL="${1:-snapshot}"
echo "=== HOST_STATE label=$LABEL ==="
date -u '+%Y-%m-%dT%H:%M:%SZ'
uptime
echo "--- hw ---"
sysctl -n hw.model machdep.cpu.brand_string hw.ncpu hw.memsize hw.perflevel0.physicalcpu hw.perflevel1.physicalcpu 2>&1
echo "--- swap ---"
sysctl vm.swapusage
echo "--- vm_stat ---"
vm_stat
echo "--- memory_pressure ---"
memory_pressure 2>&1 | tail -4
echo "--- power ---"
pmset -g batt | head -2
echo "--- thermal ---"
pmset -g therm 2>&1 | head -5
echo "--- inference / benchmark processes ---"
ps -axo pid,ppid,pcpu,pmem,rss,etime,command | grep -i -E 'llama|gforth|forthbrain|run-server|bench' | grep -v grep | cut -c1-240
echo "--- top cpu ---"
top -l 1 -o cpu -n 10 | sed -n '1,12p'
echo "=== END_HOST_STATE label=$LABEL ==="
