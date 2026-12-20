#!/usr/bin/env python3
"""Measure Milestone 2 unified-memory ownership across:
  - 0.8B: native-r002, metal-copy, metal-nocopy
  - 27B:  native-r002, metal-nocopy (plus exact calculated copy delta)
Captures whole-process peak RSS (/usr/bin/time -l), GPU allocated bytes,
mapped nocopy bytes, copied weight bytes, neural state bytes, and host
swap/memory_pressure snapshots before and after.
"""
from __future__ import annotations
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"
TMP = ROOT / "build/tmp/r003e"
PID_DIR = TMP / "pids"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL_08B = os.environ.get("FORTHBRAIN_QWEN35_08B", str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"))
MODEL_27B = os.environ.get("FORTHBRAIN_QWEN38_27B", str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"))

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)

PROBE_FS = TMP / "mem-probe.fs"
PROBE_SRC = r"""
require ../../../forthbrain.fs

: env-u ( a u def -- n )
  { a u def } a u getenv dup 0= if 2drop def exit then
  0 0 2swap >number nip 0= if d>s else 2drop def then ;
: env-s ( a u da du -- a u )
  { a u da du } a u getenv dup 0= if 2drop da du then ;

Create ids 32 cells allot
: init-ids ( -- )
  248045 ids 0 cells + !  846 ids 1 cells + !  198 ids 2 cells + !
  12675 ids 3 cells + !  248046 ids 4 cells + !  198 ids 5 cells + !
  16 6 ?do 760 i + ids i cells + ! loop ;

: opt-exec-0 ( a u -- n )
  find-name ?dup if name>interpret execute else 0 then ;

: main ( -- )
  init-ids
  s" MEM_MODEL" s" build/models/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" env-s { ma mu }
  s" MEM_BACKEND" s" native" env-s { ba bu }
  s" MEM_CTX" 4096 env-u { ctx }
  s" MEM_WORKERS" 10 env-u { nw }
  s" MEM_BATCH" 16 env-u { bs }

  ba bu s" metal" str= if fb-use-metal else fb-use-native then
  nw fb-set-workers
  bs fb-set-batch-size
  utime drop { t0 }
  ma mu ctx fb-load
  utime drop t0 - { load-us }
  fb-sampler-greedy
  ids 16 4 fb-generate-tokens { ng }

  ." MEM_RESULT config=" fb-model-config$ type
  ."  backend=" ba bu type
  ."  weight_mode=" fb-gpu-weight-mode$ type
  ."  ctx=" ctx 0 .r
  ."  load_us=" load-us 0 .r
  ."  file_bytes=" brain-file-size 0 .r
  ."  mapped_nocopy_bytes=" fb-gpu-mapped-bytes 0 .r
  ."  copied_weight_bytes=" fb-gpu-weight-bytes 0 .r
  ."  copied_weight_count=" fb-gpu-weight-buffers 0 .r
  ."  gpu_cur_alloc_bytes="
  s" mt-device" find-name ?dup if
    name>interpret execute ?dup if
      s" fbm-device-current-allocated-size" find-name name>interpret execute
    else 0 then
  else 0 then 0 .r
  ."  cpu_state_bytes=" s" q35m-state-bytes" opt-exec-0 0 .r
  ."  cpu_scratch_bytes=" s" q35m-scratch-bytes" opt-exec-0 0 .r
  ."  cpu_block_scratch_bytes=" s" q35m-block-scratch-bytes" opt-exec-0 0 .r
  ."  cpu_rec_scratch_bytes=" s" q35m-recurrent-scratch-bytes" opt-exec-0 0 .r
  ."  cpu_batch_scratch_bytes=" s" q35m-batch-scratch-bytes" opt-exec-0 0 .r
  ."  populated_tokens=" fb-context-used 0 .r
  ."  ng=" ng 0 .r
  ."  gpu_proj=" fb-gpu-projection-calls 0 .r
  ."  live_bufs=" fb-gpu-live-buffers 0 .r
  ."  live_grps=" fb-gpu-live-groups 0 .r
  ."  weight_upload_us=" s" mt-weight-upload-us" fb-backend-variable-or-zero 0 .r cr
  fb-close
  ." MEM_AFTER_CLOSE live_bufs=" fb-gpu-live-buffers 0 .r
  ."  live_grps=" fb-gpu-live-groups 0 .r cr ;

main bye
"""


def host_snapshot() -> dict:
    snap = {}
    for key, cmd in [
        ("swap", ["sysctl", "vm.swapusage"]),
        ("vm_stat", ["vm_stat"]),
        ("pressure", ["memory_pressure", "-Q"]),
    ]:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        snap[key] = p.stdout.strip()
    return snap


def parse_rss_bytes(output: str) -> int:
    m = re.search(r"(\d+)\s+maximum resident set size", output)
    return int(m.group(1)) if m else 0


def parse_kv_line(output: str, prefix: str) -> dict:
    for line in output.splitlines():
        if line.startswith(prefix):
            out = {}
            for tok in line[len(prefix):].strip().split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    try:
                        out[k] = int(v)
                    except ValueError:
                        out[k] = v
            return out
    return {}


def run_case(label: str, model: str, backend: str, wmode: str, nw: int, bs: int, ctx: int) -> dict:
    env = os.environ.copy()
    env.pop("FORTHBRAIN_METAL_FAIL", None)
    env.update({
        "TMPDIR": str(TMP),
        "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "MEM_MODEL": model,
        "MEM_BACKEND": backend,
        "MEM_CTX": str(ctx),
        "MEM_WORKERS": str(nw),
        "MEM_BATCH": str(bs),
        "FORTHBRAIN_METAL_WEIGHT_MODE": wmode,
    })
    cmd = ["/usr/bin/time", "-l", GFORTH, str(PROBE_FS)]
    t0 = time.monotonic()
    code, out = bench_pids.run_recorded(cmd, env=env, cwd=ROOT, pid_dir=PID_DIR, timeout=300, task=f"r003e-mem-{label}")
    wall_s = time.monotonic() - t0
    (EVIDENCE / f"mem-{label}.log").write_text(out)
    res = parse_kv_line(out, "MEM_RESULT ")
    after = parse_kv_line(out, "MEM_AFTER_CLOSE ")
    rss = parse_rss_bytes(out)
    assert code == 0, f"{label} failed rc={code}:\n{out[-1500:]}"
    return {
        "label": label,
        "exit_code": code,
        "wall_s": round(wall_s, 3),
        "peak_rss_bytes": rss,
        "peak_rss_mib": round(rss / (1024 ** 2), 2),
        "metrics": res,
        "after_close": after,
    }


def main() -> int:
    TMP.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    PROBE_FS.write_text(PROBE_SRC)

    before = host_snapshot()
    cases = [
        ("08b-native", MODEL_08B, "native", "nocopy", 8, 8, 2048),
        ("08b-metal-copy", MODEL_08B, "metal", "copy", 8, 16, 2048),
        ("08b-metal-nocopy", MODEL_08B, "metal", "nocopy", 8, 16, 2048),
        ("27b-native", MODEL_27B, "native", "nocopy", 10, 8, 4096),
        ("27b-metal-nocopy", MODEL_27B, "metal", "nocopy", 10, 16, 4096),
    ]
    results = []
    for c in cases:
        print(f"Running memory probe: {c[0]} ...", flush=True)
        r = run_case(*c)
        print(f"  peak_rss={r['peak_rss_mib']:.2f} MiB  mapped={r['metrics'].get('mapped_nocopy_bytes', 0):,} B  "
              f"copied={r['metrics'].get('copied_weight_bytes', 0):,} B  "
              f"gpu_alloc={r['metrics'].get('gpu_cur_alloc_bytes', 0):,} B  "
              f"upload_us={r['metrics'].get('weight_upload_us', 0):,}  "
              f"load_us={r['metrics'].get('load_us', 0):,}", flush=True)
        results.append(r)
    after = host_snapshot()

    summary = {
        "host_before": before,
        "host_after": after,
        "results": results,
        "calculated_27b_copy_additional_bytes": 24_624_660_480,
        "calculated_27b_copy_additional_gib": round(24_624_660_480 / (1024 ** 3), 3),
    }
    (EVIDENCE / "memory-ownership.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Wrote evidence/memory-ownership.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
