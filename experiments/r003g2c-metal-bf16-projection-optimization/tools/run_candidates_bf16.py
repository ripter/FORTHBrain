#!/usr/bin/env python3
"""R003.G.2C — isolated candidate comparison for strict BF16 projections.

Compares the production incumbent kernels (a6 / a6b4) with the R003.G.2C
candidates on identical real GGUF tensor slices and identical activation
buffers, with paired alternating A/B repeated grouped GPU commands and
bitwise output comparison against the CPU incumbent reference.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "tools"))
sys.path.insert(0, str(ROOT / "tests"))
import bf16_harness as H  # noqa: E402
from gguf_ref import parse_gguf_independent  # noqa: E402
import host_conditions  # noqa: E402

SHAPES = {
    "27b": [("attn_q", "blk.3.attn_q.weight", 16), ("attn_k", "blk.3.attn_k.weight", 16),
            ("attn_v", "blk.3.attn_v.weight", 16)],
}


def run(out_path: Path, shapes: list[str], batches: list[int], cands: list[str],
        rounds: int, target_ms: float, check_cpu: bool, quick: bool) -> dict:
    host_before = host_conditions.snapshot()
    ctx = H.MetalContext()
    src = H.PROD_SHADER.read_text() + "\n// === R003.G.2C CANDIDATES ===\n" + H.CAND_SHADER.read_text()
    lib = ctx.library(src)
    pipes = {}

    def pipe(tag):
        if tag not in pipes:
            pipes[tag] = ctx.pipeline(lib, H.KERNELS[tag][0])
        return pipes[tag]

    t27 = {t.name: t for t in parse_gguf_independent(H.MODEL_27B).tensors}
    w27 = ctx.wrap_file(H.MODEL_27B)
    cpu = H.CpuReference()
    maxK = 5120
    maxB = max(batches)
    xbuf = ctx.buffer(maxB * maxK * 4)
    X_all = H.synthetic_x(maxB, maxK)
    ybuf = ctx.buffer(maxB * 248320 * 4)
    stats = ctx.buffer(16)

    def bufs(tag, woff):
        b = [(w27.handle, woff), (xbuf.handle, 0), (ybuf.handle, 0)]
        if tag in H.STATS_TAGS:
            b = b + [(stats.handle, 0)]
        return b

    def measure(tag, label, tname, M, K, B, W_cpu, woff):
        entry, geo, lanes = H.KERNELS[tag]
        g, t = geo(M, B)
        params = H.params_bytes(B, M, K)
        op = {"pipe": pipe(tag), "buffers": bufs(tag, woff), "params": params, "grid": g, "threads": t}
        if tag in H.STATS_TAGS:
            stats.fill(0)
        ctx.dispatch(op["pipe"], op["buffers"], params, g, t)
        dev_l2 = dev_l3 = 0
        if tag in H.STATS_TAGS:
            st = np.frombuffer(stats.read(8), dtype=np.uint32)
            dev_l2, dev_l3 = int(st[0]), int(st[1])
        y = np.frombuffer(ybuf.read(B * M * 4), dtype=np.float32).reshape(B, M).copy()
        d = {"tag": tag, "entry": entry, "grid": list(g), "threads": list(t), "lanes_per_row": lanes,
             "device_l2_rows": dev_l2, "device_l3_rows": dev_l3}
        if check_cpu:
            ref = cpu.run(W_cpu, X_all[:B])
            d.update(H.diff_words(y, ref))
            if d["bit_diffs"] == 0 and B <= 8 and M * K <= 1024 * 5120:
                pref = H.py_ref(W_cpu, X_all[:B])
                d["py_ref_bit_diffs"] = H.diff_words(y, pref)["bit_diffs"]
                d["cpu_vs_py_bit_diffs"] = H.diff_words(ref, pref)["bit_diffs"]
        return y, op, d

    rows = []
    for label, tname, count in SHAPES["27b"]:
        if shapes and label not in shapes:
            continue
        ten = t27[tname]
        M, K = ten.dims[1], ten.dims[0]
        woff = ten.file_offset
        W_cpu = H.read_tensor_u16(H.MODEL_27B, woff, M * K).reshape(M, K)
        for B in batches:
            xbuf.write(X_all[:B].tobytes())
            wbytes = M * K * 2
            ops = {}
            info = {}
            ys = {}
            for tag in cands:
                y, op, d = measure(tag, label, tname, M, K, B, W_cpu, woff)
                ops[tag] = op
                info[tag] = d
                ys[tag] = y
            base = cands[0]
            for tag in cands[1:]:
                info[tag]["bit_diffs_vs_base"] = H.diff_words(ys[tag], ys[base])["bit_diffs"]
            est = ctx.bench(ops[base]["pipe"], ops[base]["buffers"], ops[base]["params"],
                            ops[base]["grid"], ops[base]["threads"], warmup=1, reps=3)["gpu_ms_median"]
            repeats = max(2, min(2000, int(round(target_ms / max(est, 1e-6)))))
            if quick:
                repeats = max(2, repeats // 4)
            rounds_rows = []
            for r in range(rounds):
                order = list(cands)
                if r % 2:
                    order.reverse()
                vals = {}
                for tag in order:
                    gb = ctx.group_bench([ops[tag]], repeats=repeats, barrier_between=True, warmup=1)
                    vals[tag] = gb["gpu_ms_per_repeat"]
                rounds_rows.append({"round": r, "repeats": repeats, **vals})
            sync = {}
            for tag in cands:
                rs = [ctx.dispatch(ops[tag]["pipe"], ops[tag]["buffers"], ops[tag]["params"],
                                   ops[tag]["grid"], ops[tag]["threads"]) for _ in range(5 if not quick else 3)]
                sync[tag] = {"gpu_ms": statistics.median(x["gpu_ms"] for x in rs),
                             "command_ms": statistics.median(x["command_ms"] for x in rs)}
            med = {tag: statistics.median(rr[tag] for rr in rounds_rows) for tag in cands}
            row = {"shape": label, "tensor": tname, "M": M, "K": K, "B": B,
                   "weight_bytes": wbytes, "calls_per_forward": count,
                   "kernels": info, "group_ms": med,
                   "group_gb_s": {tag: (wbytes / 1e9) / (med[tag] / 1e3) for tag in cands},
                   "group_gflops": {tag: (2 * B * M * K / 1e9) / (med[tag] / 1e3) for tag in cands},
                   "speedup_vs_base": {tag: med[base] / med[tag] for tag in cands},
                   "sync": sync, "rounds": rounds_rows}
            rows.append(row)
            s = " ".join(f"{tag}={med[tag]*1000:8.1f}us({row['speedup_vs_base'][tag]:.3f}x)"
                         for tag in cands)
            print(f"[{label:7s} B={B:2d}] {s}  " +
                  " ".join(f"{tag}:cpu_diff={info[tag].get('bit_diffs','-')}" for tag in cands), flush=True)
    doc = {"description": "R003.G.2C isolated BF16 candidate comparison (real GGUF tensors, identical "
                           "activations, paired alternating A/B grouped GPU commands)",
           "host_before": host_before, "host_after": host_conditions.snapshot(),
           "rows": rows}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"wrote {out_path}")
    ctx.close()
    return doc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(EXP / "evidence/candidates-smoke.json"))
    ap.add_argument("--shapes", default="attn_q,attn_k,attn_v")
    ap.add_argument("--batches", default="1")
    ap.add_argument("--cands", default="a6,a7,a7s16")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--target-ms", type=float, default=10.0)
    ap.add_argument("--no-cpu-check", action="store_true")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    run(Path(a.out), [s for s in a.shapes.split(",") if s], [int(b) for b in a.batches.split(",")],
        [c for c in a.cands.split(",") if c], a.rounds, a.target_ms, not a.no_cpu_check, a.quick)
    print(f"elapsed {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
