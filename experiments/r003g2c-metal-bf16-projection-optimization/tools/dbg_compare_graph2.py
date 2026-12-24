#!/usr/bin/env python3
"""R003.G.2C debug — compare the graph=2 engine dump of the first batched BF16
Q projection (`forth/dbg-graph2.fs`) with the CPU incumbent and with isolated
Metal a6b4 / a7 dispatches on the same dumped input bits."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "tools"))
sys.path.insert(0, str(ROOT / "tests"))
import bf16_harness as H  # noqa: E402
from gguf_ref import parse_gguf_independent  # noqa: E402


def main() -> int:
    tmp = ROOT / "build/tmp/r003g2c"
    X = np.fromfile(tmp / "dbg2-x.bin", dtype=np.float32)
    Yg = np.fromfile(tmp / "dbg2-y.bin", dtype=np.float32)
    K, M = 5120, 12288
    B = len(X) // K
    X = X.reshape(B, K)
    Yg = Yg.reshape(B, M)
    t27 = {t.name: t for t in parse_gguf_independent(H.MODEL_27B).tensors}
    t = t27["blk.3.attn_q.weight"]
    W = H.read_tensor_u16(H.MODEL_27B, t.file_offset, M * K).reshape(M, K)
    ref = H.CpuReference().run(W, X)
    print("B", B, "engine Y vs CPU", H.diff_words(Yg, ref))
    ctx = H.MetalContext()
    lib = ctx.library(H.PROD_SHADER.read_text() + "\n" + H.CAND_SHADER.read_text())
    wb = ctx.buffer(M * K * 2, W.tobytes())
    xb = ctx.buffer(B * K * 4, X.tobytes())
    yb = ctx.buffer(B * M * 4)
    sb = ctx.buffer(16)
    params = H.params_bytes(B, M, K)
    for tag in ("a6b4", "a7"):
        p = ctx.pipeline(lib, H.KERNELS[tag][0])
        g, th = H.KERNELS[tag][1](M, B)
        bufs = [(wb.handle, 0), (xb.handle, 0), (yb.handle, 0)]
        if tag in H.STATS_TAGS:
            sb.fill(0)
            bufs += [(sb.handle, 0)]
        ctx.dispatch(p, bufs, params, g, th)
        y = np.frombuffer(yb.read(B * M * 4), dtype=np.float32).reshape(B, M)
        d = y.view(np.uint32) != ref.view(np.uint32)
        rows = np.nonzero(d.any(axis=1))[0]
        cols = np.nonzero(d.any(axis=0))[0]
        print(tag, "isolated vs CPU", H.diff_words(y, ref), "vs engine",
              H.diff_words(y, Yg), "bad token rows", rows[:12], "bad M rows", len(cols),
              "first cols", cols[:12])
        if tag in H.STATS_TAGS:
            print("  counters", np.frombuffer(sb.read(8), dtype=np.uint32))
        if d.any():
            r, c = np.nonzero(d)
            i = r[0] * M + c[0]
            print("  first diff: token", r[0], "row", c[0], "got", y.ravel()[i], "cpu", ref.ravel()[i],
                  "engine", Yg.ravel()[i])
        if tag == "a7":
            ya7 = y
    np.save(tmp / "dbg2-x.npy", X)
    ctx.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
