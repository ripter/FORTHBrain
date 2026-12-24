#!/usr/bin/env python3
"""R003.G.2C — derive the whole-engine benchmark drivers from the archived
R003.G.2B drivers (read-only).

Writes:
  forth/bench-driver-bf16.fs        (primary 48-new-token rotated benchmark;
                                     env B4D_BF16_KERNEL = inc | a7 | a7all)
  forth/bench-paired-driver-bf16.fs (same-process adjacent A/B check;
                                     labels g2_bf16inc / g2_bf16a7 /
                                     g4_bf16inc / g4_bf16a7)
Both keep the Q8 selector at q8opt and add the BF16 selector words, the
device-measured L2/L3 rows and the a7 dispatch counters to the output.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
SRC = ROOT / "experiments/r003g2b-metal-q8-projection-optimization/forth"

HEADER = """\\ R003.G.2C — generated whole-engine benchmark driver (from the archived
\\ R003.G.2B driver by tools/make_bench_drivers.py). Q8 selector stays q8opt;
\\ the A/B variable is the strict BF16 kernel selector
\\ (FORTHBRAIN_METAL_BF16_KERNEL / B4D_BF16_KERNEL = inc | a7 | a7all).
"""


def rep(s: str, old: str, new: str, count: int | None = 1) -> str:
    c = s.count(old)
    if count is None:
        assert c >= 1, old[:70]
        return s.replace(old, new)
    assert c == count, (old[:70], c)
    return s.replace(old, new)


def build_primary() -> str:
    s = (SRC / "bench-driver-q8.fs").read_text()
    body = s[s.index("require ../../../forthbrain.fs"):]
    s = HEADER + body
    # BF16 selector from the environment, applied after the BF16 mode/group setup.
    old = ("    bgrp s\" metal-use-bf16-group\" find-name ?dup if name>interpret execute else drop then\n")
    new = old + ("    s\" B4D_BF16_KERNEL\" s\" a7\" env-s\n"
                 "    2dup s\" inc\" str= if 2drop s\" metal-use-bf16-inc\" opt-run else\n"
                 "    2dup s\" a7all\" str= if 2drop s\" metal-use-bf16-a7all\" opt-run else\n"
                 "    2drop s\" metal-use-bf16-a7\" opt-run then then\n")
    s = rep(s, old, new)
    s = rep(s, '  ."  bf16_grp=" bgrp 0 .r\n',
            '  ."  bf16_grp=" bgrp 0 .r\n  ."  bf16_kernel=" fb-gpu-bf16-kernel$ type\n')
    s = rep(s, '  ."  ids=" ng print-ids cr ;',
            '  ."  bf16_kernel=" fb-gpu-bf16-kernel$ type\n'
            '  ."  bf16_a7_calls=" fb-gpu-bf16-a7-calls 0 .r\n'
            '  ."  bf16_a7_fallbacks=" fb-gpu-bf16-a7-fallbacks 0 .r\n'
            '  ."  bf16_l2_rows=" fb-last-gpu-bf16-l2-rows 0 .r\n'
            '  ."  bf16_l3_rows=" fb-last-gpu-bf16-l3-rows 0 .r\n'
            '  ."  ids=" ng print-ids cr ;')
    return s


def build_paired() -> str:
    s = (SRC / "bench-paired-driver.fs").read_text()
    body = s[s.index("require ../../../forthbrain.fs"):]
    s = HEADER + body
    s = rep(s, ': run-one { useopt gmode np maxn label-a label-u | ng dec }',
            'Variable p-a7b 0 p-a7b !\n: run-one { useopt gmode np maxn label-a label-u | ng dec }')
    s = rep(s, '  q8-capture\n  pid-buf np maxn fb-generate-tokens to ng',
            '  q8-capture\n  s" fb-gpu-bf16-a7-calls" q8-call0 p-a7b !\n  pid-buf np maxn fb-generate-tokens to ng')
    s = rep(s, '  useopt if s" metal-use-q8opt" opt-run else s" metal-use-opt" opt-run then',
            '  useopt 2 = if s" metal-use-bf16-a7all" opt-run else\n'
            '  useopt if s" metal-use-bf16-a7" opt-run else s" metal-use-bf16-inc" opt-run then then')
    s = rep(s, '  ."  kernel=" useopt if ." q8opt" else ." opt" then',
            '  ."  kernel=" useopt 2 = if ." a7all" else useopt if ." a7" else ." inc" then then')
    s = rep(s, '  ."  ids=" ng print-ids cr ;',
            '  ."  bf16_a7_calls=" s" fb-gpu-bf16-a7-calls" q8-call0 p-a7b @ - 0 .r\n'
            '  ."  bf16_a7_fallbacks=" s" fb-gpu-bf16-a7-fallbacks" q8-call0 0 .r\n'
            '  ."  bf16_l2_rows=" s" fb-last-gpu-bf16-l2-rows" q8-call0 0 .r\n'
            '  ."  bf16_l3_rows=" s" fb-last-gpu-bf16-l3-rows" q8-call0 0 .r\n'
            '  ."  ids=" ng print-ids cr ;')
    s = rep(s, '      0 2 pid-len @ maxn s" g2_inc" run-one\n'
               '      1 2 pid-len @ maxn s" g2_q8opt" run-one\n'
               '      0 4 pid-len @ maxn s" g4_inc" run-one\n'
               '      1 4 pid-len @ maxn s" g4_q8opt" run-one\n',
            '      0 2 pid-len @ maxn s" g2_bf16inc" run-one\n'
            '      1 2 pid-len @ maxn s" g2_bf16a7" run-one\n'
            '      0 4 pid-len @ maxn s" g4_bf16inc" run-one\n'
            '      1 4 pid-len @ maxn s" g4_bf16a7" run-one\n'
            '      2 4 pid-len @ maxn s" g4_bf16all" run-one\n')
    s = rep(s, '      1 4 pid-len @ maxn s" g4_q8opt" run-one\n'
               '      0 4 pid-len @ maxn s" g4_inc" run-one\n'
               '      1 2 pid-len @ maxn s" g2_q8opt" run-one\n'
               '      0 2 pid-len @ maxn s" g2_inc" run-one\n',
            '      1 4 pid-len @ maxn s" g4_bf16a7" run-one\n'
            '      2 4 pid-len @ maxn s" g4_bf16all" run-one\n'
            '      0 4 pid-len @ maxn s" g4_bf16inc" run-one\n'
            '      1 2 pid-len @ maxn s" g2_bf16a7" run-one\n'
            '      0 2 pid-len @ maxn s" g2_bf16inc" run-one\n')
    # cumulative a7 calls are not a per-run delta here: report the run's own
    # selector validity through the kernel field and the per-request L2/L3 rows.
    return s


def main() -> int:
    for name, text in (("bench-driver-bf16.fs", build_primary()),
                       ("bench-paired-driver-bf16.fs", build_paired())):
        out = EXP / "forth" / name
        out.write_text(text)
        print(f"wrote {out} ({len(text)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
