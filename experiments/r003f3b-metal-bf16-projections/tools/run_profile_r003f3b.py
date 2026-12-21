#!/usr/bin/env python3
"""R003.F.3B Milestone 5 — Run per-op profiler on Qwen3.8-27B across BF16 modes."""
from __future__ import annotations
import importlib.util
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"
TMP = ROOT / "build/tmp/r003f3b"
PID_DIR = TMP / "pids"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)


def parse_prof(text: str) -> list[dict]:
    rows = []
    for ln in text.splitlines():
        if not ln.startswith("PROF "):
            continue
        kv = {}
        for tok in ln[5:].split():
            if "=" not in tok:
                continue
            k, v = tok.split("=", 1)
            if k in ("bf16", "label"):
                kv[k] = v
            else:
                kv[k] = int(v)
        rows.append(kv)
    return rows


def main() -> int:
    configs = [
        ("off", 1),
        ("auto", 1),
        ("output", 1),
        ("strict", 1),
        ("strict", 0),
        ("dd_exp", 1),
        ("f32_exp", 1),
    ]
    all_rows = []
    for bf16, grp in configs:
        print(f"  [profile] bf16={bf16} grp={grp} ...", flush=True)
        env = os.environ.copy()
        env.update({
            "TMPDIR": str(TMP),
            "XDG_CACHE_HOME": str(ROOT / "build/cache"),
            "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
            "PF_BF16": bf16,
            "PF_GRP": str(grp),
            "PF_BATCH": "32",
        })
        code, out = bench_pids.run_recorded(
            [GFORTH, str(EXP / "forth/profile-27b-r003f3b.fs")],
            env=env, cwd=ROOT, pid_dir=PID_DIR, timeout=600,
            task=f"r003f3b-prof-{bf16}-g{grp}",
        )
        assert code == 0, out[-1000:]
        (EVIDENCE / f"prof-{bf16}-g{grp}.log").write_text(out)
        rows = parse_prof(out)
        for r in rows:
            r["research_only"] = bf16 in ("dd_exp", "f32_exp")
            all_rows.append(r)
            print(f"    {r['label']:18s} wall={r['wall_us']/1000:7.1f}ms q8={ (r['q8_mv_us']+r['q8_mm_us'])/1000:6.1f}ms "
                  f"bf16_out={r['bf16_out_us']/1000:5.1f}ms bf16_qkv={r['bf16_qkv_us']/1000:5.1f}ms bf16_mm={r['bf16_mm_us']/1000:5.1f}ms "
                  f"wait={r['gpu_wait_us']/1000:6.1f}ms cmds={r['cmd_bufs']}")
    (EVIDENCE / "profile-27b-r003f3b.json").write_text(json.dumps({"rows": all_rows}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
