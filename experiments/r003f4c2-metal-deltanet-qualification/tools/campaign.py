#!/usr/bin/env python3
"""R003.F.4C.2 — bounded adversarial DeltaNet qualification campaign.

Generates deterministic fixtures covering the qualification categories of the
assignment, runs each through the device harness (GPU vs incumbent native CPU,
GPU-owned persistent state, optional chunk split and repeat), optionally
cross-checks the independent Python model, and writes a JSON summary plus the
raw per-case logs.

Usage:
  campaign.py --out-dir build/tmp/r003f4c2/campaign \
              --json experiments/.../evidence/delta-campaign.json [-j N]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import delta_model as dm  # noqa: E402

F32 = dm.f2b
BAD_UNINIT = 0x7FC0DEAD


class LCG:
    def __init__(self, seed):
        self.s = (seed * 2654435761 + 12345) & 0xFFFFFFFF

    def u(self):
        self.s = (self.s * 1664525 + 1013904223) & 0xFFFFFFFF
        return self.s

    def f(self):
        return (self.u() & 0xFFFFFF) / float(1 << 24)


def val(exp, man, neg=False):
    e = max(1, min(254, exp + 127))
    return (0x80000000 if neg else 0) | (e << 23) | (man & 0x7FFFFF)


def build(name, B, n_v, n_k, s_k, v_stride, v_col_off, state_fn, k_fn, q_fn,
          v_fn, decay_fn, beta_fn, seed):
    """state_fn(rng, h, r, c) -> bits ; k_fn/q_fn(rng, t, c) ; v_fn(rng,t,i)"""
    rng = LCG(seed)
    key_dim = n_k * s_k
    qk_stride = 2 * key_dim
    qk = [0] * (B * qk_stride)
    for t in range(B):
        for c in range(key_dim):
            qk[t * qk_stride + c] = q_fn(rng, t, c)
            qk[t * qk_stride + key_dim + c] = k_fn(rng, t, c)
    v = []
    for t in range(B):
        for i in range(v_stride):
            v.append(v_fn(rng, t, i))
    decay = [decay_fn(rng, t, h) for t in range(B) for h in range(n_v)]
    beta = [beta_fn(rng, t, h) for t in range(B) for h in range(n_v)]
    state = []
    for h in range(n_v):
        for r in range(s_k):
            for c in range(s_k):
                state.append(state_fn(rng, h, r, c))
    return dict(name=name, B=B, n_v=n_v, n_k=n_k, s_k=s_k, v_stride=v_stride,
                v_col_off=v_col_off, qk_stride=qk_stride, qk=qk, v=v,
                decay=decay, beta=beta, state=state)


def rnd_bits(rng, scale_exp, neg_prob=0.5):
    return val(scale_exp, rng.u() & 0x7FFFFF,
               (rng.u() & 0xFFFF) / 65536.0 < neg_prob)


def default_decay(rng, t, h):
    return dm.d2b(math.exp(-abs(rng.f()) * 0.5))


def default_beta(rng, t, h):
    return rnd_bits(rng, -1, neg_prob=0.0)


def cases():
    out = []
    one = dm.d2b(1.0)

    def std(scale=0, sign=0.5):
        return (lambda rng, h, r, c: rnd_bits(rng, scale, sign))

    def kstd(scale=0, sign=0.5):
        return (lambda rng, t, c: rnd_bits(rng, scale, sign))

    def qstd(scale=0):
        return (lambda rng, t, c: rnd_bits(rng, scale, 0.5))

    def vstd(scale=0):
        return (lambda rng, t, i: rnd_bits(rng, scale, 0.5))

    # --- real model dimensions -----------------------------------------
    out.append(dict(
        fx=build("random_27b_b1", 1, 48, 16, 128, 10240, 4096,
                 std(0), kstd(0), qstd(0), vstd(0), default_decay,
                 default_beta, 11), chunk=None, repeat=False, model=False))
    out.append(dict(
        fx=build("random_08b_b1", 1, 16, 16, 128, 6144, 4096,
                 std(0), kstd(0), qstd(0), vstd(0), default_decay,
                 default_beta, 12), chunk=None, repeat=False, model=False))
    out.append(dict(
        fx=build("random_27b_b5_chunked", 5, 48, 16, 128, 10240, 4096,
                 std(-1), kstd(0), qstd(0), vstd(0), default_decay,
                 default_beta, 13), chunk="1 2 2", repeat=True, model=False))
    out.append(dict(
        fx=build("random_08b_b3", 3, 16, 16, 128, 6144, 4096,
                 std(0), kstd(0), qstd(0), vstd(0), default_decay,
                 default_beta, 14), chunk="2 1", repeat=False, model=False))

    # --- odd / tail dimensions (general path) -----------------------
    for sk_, nv_, nk_ in ((127, 3, 1), (129, 3, 1), (6, 3, 1), (7, 2, 2)):
        out.append(dict(
            fx=build(f"tail_sk{sk_}_nv{nv_}_nk{nk_}", 2, nv_, nk_, sk_,
                     nv_ * sk_, 0, std(0), kstd(0), qstd(0), vstd(0),
                     default_decay, default_beta, 20 + sk_),
            chunk="1 1", repeat=False, model=False))

    # --- structural cases on the 2x1x128 shape -----------------------
    base = dict(B=1, n_v=2, n_k=1, s_k=128, v_stride=256, v_col_off=0)

    def small(name, state_fn, k_fn=None, q_fn=None, v_fn=None, decay_fn=None,
              beta_fn=None, seed=100, chunk=None, repeat=True, model=True):
        out.append(dict(
            fx=build(name, base["B"], base["n_v"], base["n_k"], base["s_k"],
                     base["v_stride"], base["v_col_off"],
                     state_fn, k_fn or kstd(0), q_fn or qstd(0),
                     v_fn or vstd(0), decay_fn or default_decay,
                     beta_fn or default_beta, seed),
            chunk=chunk, repeat=repeat, model=model))

    def zero_state(rng, h, r, c):
        return 0

    def ident_state(rng, h, r, c):
        return F32(1.0) if (r == c) else 0

    def sparse_state(rng, h, r, c):
        return rnd_bits(rng, 0) if (rng.u() & 0xFF) < 3 else 0

    def wide_state(rng, h, r, c):
        return val(-40 + (rng.u() % 81), rng.u() & 0x7FFFFF,
                   (rng.u() & 1) == 1)

    def cancel_state(rng, h, r, c):
        # matched +/- pairs across columns so the dot partially cancels
        if (c & 1) == 0:
            b = val(-3, 0x123456, False)
        else:
            b = val(-3, 0x123456, True)
        if (rng.u() & 7) == 0:                       # break a few pairs
            b ^= 0x80000000
        return b

    def boundary_state(rng, h, r, c):
        return F32(1.0 + 2.0 ** -23) if (rng.u() & 3) else F32(1.5)

    def szero_state(rng, h, r, c):
        return 0x80000000 if (rng.u() & 1) else 0

    def subnormal_state(rng, h, r, c):
        return (rng.u() & 0x007FFFFF) | (0x80000000 if (rng.u() & 1) else 0)

    def infnan_state(rng, h, r, c):
        m = rng.u() % 16
        if m == 0:
            return 0x7F800000
        if m == 1:
            return 0xFF800000
        if m == 2:
            return 0x7FC00001
        if m == 3:
            return 0x7F800001
        return rnd_bits(rng, 0)

    small("zero_state", zero_state, seed=101)
    small("identity_state", ident_state, seed=102)
    small("sparse_state", sparse_state, seed=103)
    small("dense_state", std(0), seed=104)
    small("wide_dynamic_range", wide_state, k_fn=kstd(0), seed=105)
    small("cancellation_pairs", cancel_state, k_fn=lambda r, t, c: F32(1.0),
          seed=106)
    small("rounding_boundary", boundary_state,
          v_fn=lambda r, t, i: F32(1.0 + 2.0 ** -23), seed=107)
    small("signed_zero", szero_state,
          v_fn=lambda r, t, i: (0x80000000 if (r.u() & 1) else 0), seed=108)
    small("subnormal_inputs", subnormal_state,
          k_fn=lambda r, t, c: (r.u() & 0x007FFFFF), seed=109)
    small("extreme_finite", lambda r, h, rr, c: (
        F32(3.4e38) if (r.u() & 15) == 0 else rnd_bits(r, 100)), seed=110,
          model=False)
    small("inf_nan", infnan_state,
          k_fn=lambda r, t, c: (0x7F800000 if (r.u() % 16) == 0
                                else rnd_bits(r, 0)), seed=111, model=False)
    small("decay_one", std(0), decay_fn=lambda r, t, h: one, seed=112)
    small("decay_tiny", std(0),
          decay_fn=lambda r, t, h: dm.d2b(2.0 ** -60), seed=113)
    small("decay_out_of_guard", std(0),
          decay_fn=lambda r, t, h: dm.d2b(math.exp(-70.0)), seed=114)
    def beta_mix(rng, t, h):
        m = (t + h) % 5
        return [F32(0.0), 0x00000001, F32(1.0), F32(2.0 ** 56), F32(0.3)][m]
    small("beta_extremes", std(0), beta_fn=beta_mix, seed=115)
    small("state_update_cancel", lambda r, h, rr, c: F32(-1.0),
          k_fn=lambda r, t, c: F32(1.0),
          v_fn=lambda r, t, i: F32(1.0),
          beta_fn=lambda r, t, h: F32(1.0),
          decay_fn=lambda r, t, h: one, seed=116)
    out.append(dict(
        fx=build("multi_token_b3_chunked", 3, 2, 1, 128, 256, 0, std(0),
                 kstd(0), qstd(0), vstd(0), default_decay, default_beta, 117),
        chunk="1 2", repeat=True, model=True))
    small("guard_boundary_2pow_m101",
          lambda r, h, rr, c: val(-76, 0x000000),
          k_fn=lambda r, t, c: val(-25, 0x000000),
          v_fn=lambda r, t, i: 0,
          beta_fn=lambda r, t, h: F32(2.0 ** 50),
          decay_fn=lambda r, t, h: one, seed=118)
    small("guard_boundary_2pow_m99",
          lambda r, h, rr, c: val(-74, 0x000000),
          k_fn=lambda r, t, c: val(-25, 0x000000),
          v_fn=lambda r, t, i: 0,
          beta_fn=lambda r, t, h: F32(2.0 ** 50),
          decay_fn=lambda r, t, h: one, seed=119)
    # archived fast-path counterexample, re-run against the corrected kernel
    cj = HERE.parent / "evidence/counterexample-record.json"
    if cj.exists():
        import make_counterexample as mc
        rec = json.loads(cj.read_text())
        fx = mc.build([tuple(c) for c in rec["cols"]], rec["beta_exp"])
        fx["name"] = "ftz_counterexample_archived"
        out.append(dict(fx=fx, chunk=None, repeat=True, model=True))
    return out


def run_case(c, out_dir: Path, shader: str, debug: bool):
    fx = c["fx"]
    path = out_dir / f"{fx['name']}.bin"
    dm.write_fixture(path, fx["B"], fx["n_v"], fx["n_k"], fx["s_k"],
                     fx["v_stride"], fx["v_col_off"], fx["qk_stride"],
                     fx["qk"], fx["v"], fx["decay"], fx["beta"], fx["state"])
    env = dict(os.environ)
    env["R4C2_FIXTURE"] = str(path)
    env["R4C2_RESULTS"] = str(out_dir / f"{fx['name']}.results.bin")
    env["R4C2_SHADER"] = shader
    if c["chunk"]:
        env["R4C2_CHUNK"] = c["chunk"]
    if c["repeat"]:
        env["R4C2_REPEAT"] = "1"
    cmd = [sys.executable, str(HERE / "run_qual.py"), fx["name"], "900",
           str(ROOT / "experiments/r003f4c2-metal-deltanet-qualification/"
                       "forth/qualify-delta-fixture.fs")]
    if not debug:
        cmd.append("--no-debug-layer")
    t0 = time.time()
    p = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True,
                       text=True)
    wall = time.time() - t0
    log = (ROOT / "build/tmp/r003f4c2/logs" /
           f"qualify-{fx['name']}.log")
    text = log.read_text() if log.exists() else ""
    summ = re.search(r"SUMMARY out_diffs=(\d+) state_diffs=(\d+) "
                     r"repeat_out_diffs=(\d+) repeat_state_diffs=(\d+) "
                     r"out_elems=(\d+) state_elems=(\d+) depth=(-?\d+) "
                     r"fdepth=(-?\d+)", text)
    leak = re.search(r"LEAKS live_bufs=(\d+) live_grps=(\d+)", text)
    row = dict(name=fx["name"], B=fx["B"], n_v=fx["n_v"], n_k=fx["n_k"],
               s_k=fx["s_k"], chunk=c["chunk"], repeat=c["repeat"],
               rc=p.returncode, wall_s=round(wall, 2))
    if summ:
        row.update(out_diffs=int(summ.group(1)), state_diffs=int(summ.group(2)),
                   repeat_out_diffs=int(summ.group(3)),
                   repeat_state_diffs=int(summ.group(4)),
                   out_elems=int(summ.group(5)), state_elems=int(summ.group(6)),
                   depth=int(summ.group(7)), fdepth=int(summ.group(8)))
    if leak:
        row.update(live_bufs=int(leak.group(1)), live_grps=int(leak.group(2)))
    if c["model"] and fx["s_k"] == 128:
        m = dm.run_models(fx, guard="corrected")
        row["model_out_diffs"] = len(dm.diff(m["out_fa"], m["out_cpu"]))
        row["model_state_diffs"] = len(dm.diff(m["st_fa"], m["st_cpu"]))
        row["model_stats"] = m["stats"]
    row["bits_compared"] = 4 * (row.get("out_elems", 0) +
                                row.get("state_elems", 0))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="build/tmp/r003f4c2/campaign")
    ap.add_argument("--json", required=True)
    ap.add_argument("--shader", default=None)
    ap.add_argument("--only", default=None)
    ap.add_argument("--no-debug-layer", action="store_true")
    a = ap.parse_args()
    out_dir = ROOT / a.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    shader = a.shader or str(
        ROOT / "experiments/r003f4c2-metal-deltanet-qualification/metal/"
               "kernels.metal")
    rows = []
    for c in cases():
        if a.only and a.only not in c["fx"]["name"]:
            continue
        row = run_case(c, out_dir, shader, not a.no_debug_layer)
        rows.append(row)
        print(json.dumps(row), flush=True)
    tot = dict(
        cases=len(rows),
        out_elems=sum(r.get("out_elems", 0) for r in rows),
        state_elems=sum(r.get("state_elems", 0) for r in rows),
        bits_compared=sum(r.get("bits_compared", 0) for r in rows),
        out_diffs=sum(r.get("out_diffs", 0) for r in rows),
        state_diffs=sum(r.get("state_diffs", 0) for r in rows),
        repeat_diffs=sum(r.get("repeat_out_diffs", 0) +
                         r.get("repeat_state_diffs", 0) for r in rows),
        stack_failures=sum(1 for r in rows if r.get("depth", 1) != 0
                           or r.get("fdepth", 1) != 0),
        leak_failures=sum(1 for r in rows if r.get("live_bufs", 1) != 0
                          or r.get("live_grps", 1) != 0),
        rc_failures=sum(1 for r in rows if r["rc"] != 0),
    )
    Path(ROOT / a.json).write_text(json.dumps(
        dict(shader=shader, totals=tot, rows=rows), indent=1))
    print(json.dumps(tot, indent=1))


if __name__ == "__main__":
    main()
