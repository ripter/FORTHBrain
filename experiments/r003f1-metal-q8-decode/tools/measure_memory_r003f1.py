#!/usr/bin/env python3
"""Measure memory ownership for CPU vs Metal nocopy b1 vs Metal nocopy opt (0.8B and 27B)."""
from __future__ import annotations
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"
TMP = ROOT / "build/tmp/r003f1"
PID_DIR = TMP / "pids"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL_08B = os.environ.get("FORTHBRAIN_QWEN35_08B", str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"))
MODEL_27B = os.environ.get("FORTHBRAIN_QWEN38_27B", str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"))

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)


def parse_re(text: str, pat: str) -> int:
    m = re.search(pat, text)
    return int(m.group(1)) if m else 0


def parse_kv(text: str, prefix: str) -> dict:
    for ln in text.splitlines():
        if ln.startswith(prefix):
            d = {}
            for tok in ln[len(prefix):].strip().split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    try:
                        d[k] = int(v)
                    except ValueError:
                        d[k] = v
            return d
    return {}


def run_probe(label: str, model: str, backend: str, kernel: str, workers: int, batch: int, ctx: int) -> dict:
    pfile = TMP / f"mem-{label}.ids"
    pfile.write_text("248045 846 198 12675 248046 198 248045 872 198 9419 248046 198 248045 74455 198 248068\n")
    env = os.environ.copy()
    env.pop("FORTHBRAIN_METAL_FAIL", None)
    env.update({
        "TMPDIR": str(TMP),
        "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "B_MODEL": model,
        "B_PROMPT_FILE": str(pfile),
        "B_BACKEND": backend,
        "B_KERNEL": kernel,
        "B_WORKERS": str(workers),
        "B_BATCH": str(batch),
        "B_CONTEXT": str(ctx),
        "B_MAX_NEW": "2",
        "B_R002": "1",
        "FORTHBRAIN_METAL_WEIGHT_MODE": "nocopy",
        "FORTHBRAIN_METAL_KERNEL": kernel if backend == "metal" else "opt",
        "B_REUSE": "0",
        "B_WARMUP": "0",
    })
    code, out = bench_pids.run_recorded(
        ["/usr/bin/time", "-l", GFORTH, str(EXP / "forth/bench-driver.fs")],
        env=env, cwd=ROOT, pid_dir=PID_DIR, timeout=180, task=f"r003f1-mem-{label}",
    )
    (EVIDENCE / f"mem-{label}.log").write_text(out)
    assert code == 0, f"mem probe {label} failed:\n{out[-1200:]}"
    meta = parse_kv(out, "META ")
    return {
        "label": label,
        "backend": backend,
        "kernel": meta.get("kernel", "none"),
        "context": ctx,
        "batch": batch,
        "file_size_bytes": Path(model).stat().st_size,
        "mapped_nocopy_bytes": meta.get("mapped_bytes", 0),
        "copied_gpu_weight_bytes": meta.get("copied_bytes", 0),
        "mtl_device_current_allocated_bytes": meta.get("dev_alloc_bytes", 0),
        "state_bytes": meta.get("state_bytes", 0),
        "batch_scratch_bytes": meta.get("batch_scratch_bytes", 0),
        "load_us": meta.get("load_us", 0),
        "cpu_peak_rss_bytes": parse_re(out, r"(\d+)\s+maximum resident set size"),
        "peak_footprint_bytes": parse_re(out, r"(\d+)\s+peak memory footprint"),
    }


def main() -> int:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    cases = [
        ("08b-cpu-r002", MODEL_08B, "native", "none", 8, 8, 4096),
        ("08b-metal-b1", MODEL_08B, "metal", "b1", 8, 16, 4096),
        ("08b-metal-opt", MODEL_08B, "metal", "opt", 8, 16, 4096),
        ("27b-cpu-r002", MODEL_27B, "native", "none", 10, 8, 4096),
        ("27b-metal-b1", MODEL_27B, "metal", "b1", 10, 16, 4096),
        ("27b-metal-opt", MODEL_27B, "metal", "opt", 10, 16, 4096),
    ]
    rows = []
    for c in cases:
        print(f"Memory probe: {c[0]} ...", flush=True)
        r = run_probe(*c)
        rows.append(r)
        print(f"  rss={r['cpu_peak_rss_bytes']/1024**2:.1f}MiB  "
              f"fp={r['peak_footprint_bytes']/1024**2:.1f}MiB  "
              f"mtl_alloc={r['mtl_device_current_allocated_bytes']/1024**3:.3f}GiB  "
              f"copied={r['copied_gpu_weight_bytes']}B", flush=True)
    note = (
        "On macOS unified memory, /usr/bin/time -l ru_maxrss counts ONLY CPU-faulted pages. "
        "File-backed Q8_0 mmap pages accessed solely via Metal GPU page tables do NOT appear in "
        "CPU ru_maxrss. Compare MTLDevice.currentAllocatedSize + mapped/copied bytes separately; "
        "do NOT interpret CPU RSS as total physical RAM usage."
    )
    (EVIDENCE / "memory-ownership.json").write_text(json.dumps({"note": note, "probes": rows}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
