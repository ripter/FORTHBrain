#!/usr/bin/env python3
"""R003.F.4C.2 — fixture generator / model-vs-device comparison driver.

Subcommands:
  gen   --kind random|hazard|wiring --seed N --out PATH [--B N]
  run   --fixture PATH [--no-device] [--shader PATH] [--pipeline NAME]
  sweep --kind hazard --count N --seed S      (model-only counterexample hunt)

`run` executes the Python model of the incumbent contract, the Python model of
the recovered Metal fast path (with the measured device DAZ/FTZ behaviour), and
the real device harness (GPU + native CPU), then reports:
  * model_incumbent vs device CPU   (validates the model of the contract)
  * model_fastpath  vs device GPU   (measures model fidelity)
  * device GPU     vs device CPU    (the strict-equality result)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))

import struct  # noqa: E402
from fractions import Fraction  # noqa: E402

import delta_model as dm  # noqa: E402

F32 = dm.f2b
U32 = dm.b2f


def lcg(seed: int):
    s = seed & 0xFFFFFFFF
    while True:
        s = (s * 1664525 + 1013904223) & 0xFFFFFFFF
        yield s


def rnd_f32_bits(gen, scale: float) -> int:
    u = next(gen)
    m = u & 0x7FFFFF
    e = ((u >> 23) & 0xFF)
    # keep magnitude O(scale) with a full random mantissa
    bias = int(round(127 + __import__("math").log2(scale)))
    bias = max(1, min(254, bias))
    return (e & 1) << 31 | (bias << 23) | m


def gen_fixture(kind: str, seed: int, B: int = 1, n_v: int = 2, n_k: int = 1,
                s_k: int = 128):
    import math
    gen = lcg(seed * 2654435761 + 12345)
    key_dim = n_k * s_k
    qk_stride = 2 * key_dim
    v_stride = n_v * s_k
    v_col_off = 0
    n_rows = n_v * s_k

    def f32_from(scale):
        u = next(gen)
        mant = u & 0x7FFFFF
        bias = int(round(127 + math.log2(scale)))
        bias = max(1, min(250, bias))
        sign = (next(gen) & 1) << 31
        return sign | (bias << 23) | mant

    qk = [0] * (B * qk_stride)
    v = [0] * (B * v_stride)
    decay = [0] * (B * n_v)
    beta = [0] * (B * n_v)
    state = [0] * (n_v * s_k * s_k)

    if kind == "random":
        for i in range(len(qk)):
            qk[i] = f32_from(0.7)
        for i in range(len(v)):
            v[i] = f32_from(0.5)
        for i in range(len(decay)):
            decay[i] = dm.d2b(math.exp(-abs(U32(f32_from(0.02)))))
        for i in range(len(beta)):
            beta[i] = f32_from(0.5)
        for i in range(len(state)):
            state[i] = f32_from(0.25)
    elif kind == "hazard":
        # values whose products are normal but whose two_prod residues are
        # subnormal (dropped by the device's FTZ) and whose dot products
        # partially cancel; v = 0 and beta large so delta and output are
        # normal and the guards engage.
        e_m = -51
        for h in range(n_v):
            for r in range(s_k):
                base = (h * s_k + r) * s_k
                for c in range(s_k):
                    state[base + c] = f32_from(2.0 ** e_m)
        for t in range(B):
            for i in range(key_dim):
                qk[t * qk_stride + i] = F32(1.0)                     # q
            for i in range(key_dim):
                qk[t * qk_stride + key_dim + i] = f32_from(2.0 ** e_m)  # k
            for i in range(v_stride):
                v[t * v_stride + i] = F32(0.0)
            for h in range(n_v):
                decay[t * n_v + h] = dm.d2b(1.0)
                beta[t * n_v + h] = F32(2.0 ** 40)
    elif kind == "wiring":
        for i in range(len(qk)):
            qk[i] = f32_from(1.0)
        for i in range(len(v)):
            v[i] = f32_from(1.0)
        for i in range(len(decay)):
            decay[i] = dm.d2b(math.exp(-0.3))
        for i in range(len(beta)):
            beta[i] = f32_from(0.5)
        for i in range(len(state)):
            state[i] = f32_from(0.5)
    else:
        raise SystemExit(f"unknown kind {kind}")
    return dict(B=B, n_v=n_v, n_k=n_k, s_k=s_k, v_stride=v_stride,
                v_col_off=v_col_off, qk_stride=qk_stride, qk=qk, v=v,
                decay=decay, beta=beta, state=state)


def write(path, fx):
    dm.write_fixture(path, fx["B"], fx["n_v"], fx["n_k"], fx["s_k"],
                     fx["v_stride"], fx["v_col_off"], fx["qk_stride"],
                     fx["qk"], fx["v"], fx["decay"], fx["beta"], fx["state"])


def run_device(fixture: Path, results: Path, shader: str | None,
               pipeline: str | None, no_debug: bool = False):
    env = dict(os.environ)
    env["R4C2_FIXTURE"] = str(fixture)
    env["R4C2_RESULTS"] = str(results)
    if shader:
        env["R4C2_SHADER"] = shader
    if pipeline:
        env["R4C2_PIPELINE"] = pipeline
    cmd = [sys.executable, str(HERE / "run_qual.py"), f"fixture-{fixture.stem}",
           "600", str(ROOT / "experiments/r003f4c2-metal-deltanet-qualification/"
                           "forth/qualify-delta-fixture.fs")]
    if no_debug:
        cmd.append("--no-debug-layer")
    p = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True,
                       text=True)
    return p.returncode, p.stdout, p.stderr


def cmd_gen(a):
    fx = gen_fixture(a.kind, a.seed, a.B)
    write(a.out, fx)
    print(json.dumps(dict(out=a.out, kind=a.kind, seed=a.seed, B=a.B,
                          n_v=2, n_k=1, s_k=128)))


def cmd_run(a):
    fx = dm.read_fixture(a.fixture)
    model = dm.run_models(fx, device_ftz=not a.no_ftz_model, guard=a.guard)
    res = dict(fixture=str(a.fixture), model_stats=model["stats"])
    # model-only comparison
    out_model_diffs = len(dm.diff(model["out_fa"], model["out_cpu"]))
    st_model_diffs = len(dm.diff(model["st_fa"], model["st_cpu"]))
    res.update(model_out_diffs=out_model_diffs, model_state_diffs=st_model_diffs)

    if not a.no_device:
        results = Path(a.results or "build/tmp/r003f4c2/fixture-results.bin")
        rc, so, se = run_device(Path(a.fixture), results, a.shader, a.pipeline,
                                a.no_debug_layer)
        res["device_rc"] = rc
        if rc == 0 and results.exists():
            r = dm.read_results(results)
            res["device_out_diffs"] = len(dm.diff(r["out_gpu"], r["out_cpu"]))
            res["device_state_diffs"] = len(dm.diff(r["st_gpu"], r["st_cpu"]))
            res["model_incumbent_vs_device_cpu_out"] = len(
                dm.diff(model["out_cpu"], r["out_cpu"]))
            res["model_incumbent_vs_device_cpu_state"] = len(
                dm.diff(model["st_cpu"], r["st_cpu"]))
            res["model_fastpath_vs_device_gpu_out"] = len(
                dm.diff(model["out_fa"], r["out_gpu"]))
            res["guard_mode"] = a.guard
            res["model_fastpath_vs_device_gpu_state"] = len(
                dm.diff(model["st_fa"], r["st_gpu"]))
            res["first_state_diffs"] = [
                (i, hex(r["st_gpu"][i]), hex(r["st_cpu"][i]))
                for i in dm.diff(r["st_gpu"], r["st_cpu"])[:8]]
            res["first_out_diffs"] = [
                (i, hex(r["out_gpu"][i]), hex(r["out_cpu"][i]))
                for i in dm.diff(r["out_gpu"], r["out_cpu"])[:8]]
        else:
            res["device_error"] = (se or so)[-400:]
    print(json.dumps(res, indent=1))


def cmd_sweep(a):
    hits = 0
    for i in range(a.count):
        fx = gen_fixture(a.kind, a.seed + i, a.B)
        model = dm.run_models(fx)
        od = len(dm.diff(model["out_fa"], model["out_cpu"]))
        sd = len(dm.diff(model["st_fa"], model["st_cpu"]))
        if od or sd:
            hits += 1
            if hits <= 5:
                print(f"seed {a.seed + i}: out_diffs={od} state_diffs={sd}")
    print(json.dumps(dict(kind=a.kind, count=a.count, seeds_hit=hits)))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--kind", default="random")
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--B", type=int, default=1)
    g.add_argument("--out", required=True)
    g.set_defaults(fn=cmd_gen)
    r = sub.add_parser("run")
    r.add_argument("--fixture", required=True)
    r.add_argument("--results", default=None)
    r.add_argument("--shader", default=None)
    r.add_argument("--pipeline", default=None)
    r.add_argument("--no-device", action="store_true")
    r.add_argument("--no-debug-layer", action="store_true")
    r.add_argument("--no-ftz-model", action="store_true")
    r.add_argument("--guard", default="corrected", choices=["recovered", "corrected"])
    r.set_defaults(fn=cmd_run)
    s = sub.add_parser("sweep")
    s.add_argument("--kind", default="hazard")
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--count", type=int, default=50)
    s.add_argument("--B", type=int, default=1)
    s.set_defaults(fn=cmd_sweep)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
