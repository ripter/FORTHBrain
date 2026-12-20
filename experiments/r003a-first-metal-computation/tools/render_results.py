#!/usr/bin/env python3
"""Recalculate R003.A summaries from raw Forth logs; emit JSON and static HTML."""
from __future__ import annotations

import csv
import hashlib
import html
import json
from pathlib import Path
import re
import statistics

EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"
M2_LOG = EVIDENCE / "measurements-m2.log"
NEURAL_LOG = EVIDENCE / "measurements-neural.log"


def rows(text: str, prefix: str):
    for line in text.splitlines():
        if line.startswith(prefix + ","):
            yield next(csv.reader([line]))


def number(value: str):
    value = value.strip()
    try:
        return int(value)
    except ValueError:
        return float(value)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def median(values):
    return statistics.median(values)


def summarize_m2(text: str):
    groups = {}
    for row in rows(text, "R003CSV"):
        if len(row) != 21:
            raise ValueError(f"bad R003CSV row ({len(row)} fields): {row}")
        values = [row[0], row[1]] + [number(v) for v in row[2:]]
        _, op, rep, m, k, n, b, cpu, enc, com, wait, total, gpu, retr, e2e, \
            maxabs, maxrel, exact, invalid, repeat, canary = values
        key = (op, m, k, n, b)
        record = dict(rep=rep, cpu_us=cpu, encode_ms=enc, commit_ms=com,
                      wait_ms=wait, gpu_total_ms=total, gpu_execution_ms=gpu,
                      retrieval_us=retr, e2e_us=e2e, max_abs=maxabs,
                      max_rel=maxrel, exact=exact, invalid=invalid,
                      repeat_errors=repeat, canary_errors=canary)
        groups.setdefault(key, []).append(record)
        if invalid or repeat or canary:
            raise ValueError(f"correctness failure in raw row: {row}")
    summaries = []
    for (op, m, k, n, b), records in sorted(groups.items()):
        cpu = median([r["cpu_us"] for r in records])
        command = median([r["gpu_total_ms"] * 1000 for r in records])
        execution = median([r["gpu_execution_ms"] * 1000 for r in records])
        e2e = median([r["e2e_us"] for r in records])
        summaries.append(dict(
            operation=op, M=m, K=k, N=n, B=b, repetitions=len(records),
            median_cpu_us=cpu, median_gpu_command_us=command,
            median_gpu_execution_us=execution, median_gpu_e2e_us=e2e,
            median_encode_us=median([r["encode_ms"] * 1000 for r in records]),
            median_commit_us=median([r["commit_ms"] * 1000 for r in records]),
            median_wait_us=median([r["wait_ms"] * 1000 for r in records]),
            median_retrieval_us=median([r["retrieval_us"] for r in records]),
            speedup_command=cpu / command if command else None,
            speedup_e2e=cpu / e2e if e2e else None,
            max_abs=max(r["max_abs"] for r in records),
            max_rel=max(r["max_rel"] for r in records),
            exact_binary32=min(r["exact"] for r in records), raw=records))
    return summaries


def summarize_neural(text: str):
    groups = {}
    for row in rows(text, "R003NEURAL"):
        if len(row) != 22:
            raise ValueError(f"bad R003NEURAL row ({len(row)} fields): {row}")
        values = [row[0], row[1]] + [number(v) for v in row[2:]]
        _, label, rep, m, k, b, native, enc, com, wait, total, gpu, retr, e2e, \
            gpu_abs, gpu_rel, native_abs, native_rel, exact, invalid, repeat, canary = values
        key = (label, m, k, b)
        groups.setdefault(key, []).append(dict(
            rep=rep, native_us=native, encode_ms=enc, commit_ms=com,
            wait_ms=wait, gpu_total_ms=total, gpu_execution_ms=gpu,
            retrieval_us=retr, e2e_us=e2e, gpu_max_abs=gpu_abs,
            gpu_max_rel=gpu_rel, native_max_abs=native_abs,
            native_max_rel=native_rel, exact=exact, invalid=invalid,
            repeat_errors=repeat, canary_errors=canary))
        if invalid or repeat or canary:
            raise ValueError(f"correctness failure in raw row: {row}")
    summaries = []
    for (label, m, k, b), records in sorted(groups.items()):
        native = median([r["native_us"] for r in records])
        command = median([r["gpu_total_ms"] * 1000 for r in records])
        execution = median([r["gpu_execution_ms"] * 1000 for r in records])
        e2e = median([r["e2e_us"] for r in records])
        summaries.append(dict(
            operation=label, M=m, K=k, B=b, repetitions=len(records),
            median_native_us=native, median_gpu_command_us=command,
            median_gpu_execution_us=execution, median_gpu_e2e_us=e2e,
            median_encode_us=median([r["encode_ms"] * 1000 for r in records]),
            median_commit_us=median([r["commit_ms"] * 1000 for r in records]),
            median_wait_us=median([r["wait_ms"] * 1000 for r in records]),
            median_retrieval_us=median([r["retrieval_us"] for r in records]),
            speedup_command=native / command if command else None,
            speedup_e2e=native / e2e if e2e else None,
            max_abs=max(r["gpu_max_abs"] for r in records),
            max_rel=max(r["gpu_max_rel"] for r in records),
            native_max_abs=max(r["native_max_abs"] for r in records),
            native_max_rel=max(r["native_max_rel"] for r in records), raw=records))
    return summaries


def fmt_ms(us):
    return f"{us / 1000:.6f}"


def fmt_speed(value):
    return f"{value:.3f}×"


def table(summaries, neural=False):
    cpu_key = "median_native_us" if neural else "median_cpu_us"
    cpu_label = "Native CPU" if neural else "Forth CPU"
    body = []
    for item in summaries:
        shape = f"M={item['M']} K={item['K']} B={item['B']}"
        if not neural:
            shape = f"M={item['M']} K={item['K']} N={item['N']} B={item['B']}"
        cpu = item[cpu_key]
        gpu = item["median_gpu_command_us"]
        width_cpu = min(100, max(0.5, 100 * cpu / max(cpu, gpu)))
        width_gpu = min(100, max(0.5, 100 * gpu / max(cpu, gpu)))
        body.append(f"""<tr><td><strong>{html.escape(item['operation'])}</strong><br>
<small>{shape}; n={item['repetitions']}</small></td>
<td>{fmt_ms(cpu)}</td><td>{fmt_ms(item['median_gpu_execution_us'])}</td>
<td>{fmt_ms(gpu)}</td><td>{fmt_ms(item['median_gpu_e2e_us'])}</td>
<td>{fmt_speed(item['speedup_command'])}</td><td>{fmt_speed(item['speedup_e2e'])}</td>
<td>{item['max_abs']:.3g}</td><td>{item['max_rel']:.3g}</td></tr>
<tr class="bars"><td colspan="9"><span>{cpu_label}</span><div class="track"><i class="cpu" style="width:{width_cpu:.2f}%"></i></div>
<span>GPU command</span><div class="track"><i class="gpu" style="width:{width_gpu:.2f}%"></i></div></td></tr>""")
    return f"""<table><thead><tr><th>Measured workload</th><th>{cpu_label} median ms</th>
<th>GPU execution median ms</th><th>GPU command median ms</th><th>GPU e2e+read median ms</th>
<th>CPU/GPU command</th><th>CPU/GPU e2e</th><th>Max abs</th><th>Max rel</th></tr></thead>
<tbody>{''.join(body)}</tbody></table>"""


def main():
    for path in (M2_LOG, NEURAL_LOG):
        if not path.exists():
            raise SystemExit(f"missing {path}; run make measure and neural-measure first")
    m2_text = M2_LOG.read_text()
    neural_text = NEURAL_LOG.read_text()
    if "R003A_ALL_OK" not in m2_text or "R003A_NEURAL_OK" not in neural_text:
        raise SystemExit("raw logs do not contain their success sentinels")
    for row in rows(m2_text, "R003TEST"):
        if int(row[-1]) != 0:
            raise SystemExit(f"failed synthetic gate: {row}")
    for row in rows(neural_text, "R003NEURAL_TEST"):
        if int(row[-1]) != 0:
            raise SystemExit(f"failed neural gate: {row}")
    m2 = summarize_m2(m2_text)
    neural = summarize_neural(neural_text)
    if not m2 or not neural:
        raise SystemExit("no raw measurement rows found")
    name = re.search(r'"name"\s*:\s*"([^"]+)"', m2_text)
    result = {
        "schema": "r003a-measured-results-v1",
        "device": name.group(1) if name else "unknown",
        "timing_note": "Per-case medians of raw repetitions. GPU command=encode+commit+blocking wait CPU total; GPU execution is the overlapping MTLCommandBuffer timestamp interval; e2e adds Forth shared-memory retrieval. CPU and GPU used identical input bytes.",
        "numerical_note": "CPU portable references accumulate in binary64. Metal shaders accumulate in binary32. Q8_0 native CPU is the existing single-thread Forth-authored ARM64 path. No strict-parity claim.",
        "sources": {M2_LOG.name: digest(M2_LOG), NEURAL_LOG.name: digest(NEURAL_LOG)},
        "synthetic": m2, "neural": neural,
    }
    (EVIDENCE / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>R003.A measured Forth-controlled Metal results</title>
<style>body{{font:15px/1.45 -apple-system,BlinkMacSystemFont,sans-serif;max-width:1400px;margin:2rem auto;padding:0 1rem;color:#17202a}}
h1{{margin-bottom:.2rem}}table{{border-collapse:collapse;width:100%;margin:1rem 0 2rem}}th,td{{padding:.5rem;border-bottom:1px solid #ddd;text-align:right}}th:first-child,td:first-child{{text-align:left}}th{{background:#f2f5f7}}small{{color:#52616f}}.note{{background:#edf5f2;border-left:4px solid #287d67;padding:1rem}}.bars td{{padding:.2rem .5rem .8rem}}.bars span{{display:inline-block;width:100px;font-size:12px}}.track{{display:inline-block;width:45%;height:9px;background:#eee}}i{{display:block;height:9px}}.cpu{{background:#dc8b36}}.gpu{{background:#3478c8}}code{{background:#f3f3f3;padding:.15rem .3rem}}</style>
<h1>FORTHBrain R003.A — measured Metal computation</h1>
<p>Actual device: <strong>{html.escape(result['device'])}</strong>. Static, dependency-free rendering of raw Forth measurements; no simulated activity or placeholder values.</p>
<div class="note"><strong>Timing classes:</strong> {html.escape(result['timing_note'])}<br>
<strong>Numerical contract:</strong> {html.escape(result['numerical_note'])}</div>
<h2>Vector, dot, dense GEMV, dense batched GEMM</h2>{table(m2)}
<h2>Q8_0 neural projection</h2>{table(neural, neural=True)}
<h2>Reproduce</h2><p><code>make -C experiments/r003a-first-metal-computation measure REPEATS=7</code><br>
<code>make -C experiments/r003a-first-metal-computation neural-measure NEURAL_REPEATS=3</code><br>
<code>make -C experiments/r003a-first-metal-computation html</code></p>
<p>Raw SHA-256:<br>{'<br>'.join(f'{html.escape(k)}: <code>{v}</code>' for k,v in result['sources'].items())}</p>
<p>Derived per-repetition records and summaries: <code>evidence/results.json</code>. Raw logs remain authoritative.</p>
</html>"""
    (EVIDENCE / "results.html").write_text(page)
    print(f"wrote {EVIDENCE / 'results.json'}")
    print(f"wrote {EVIDENCE / 'results.html'}")
    print(f"recalculated {len(m2)} synthetic and {len(neural)} neural cases")


if __name__ == "__main__":
    main()
