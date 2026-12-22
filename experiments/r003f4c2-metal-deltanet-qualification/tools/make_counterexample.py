#!/usr/bin/env python3
"""R003.F.4C.2 — construct and archive the DeltaNet fast-path counterexample.

The device's f32 FTZ/DAZ (measured by metal/probe_ftz.metal) silently drops the
error-free `two_prod` residues of the recovered fast path's double-single dot
products whenever those residues are subnormal.  The recovered guards contain no
absolute-error floor, so a row can be *certified* by the guard while the device
value differs from the incumbent contract by many units in the last place.

This tool searches, with the validated Python model (tools/delta_model.py), for
a deterministic fixture that exhibits the mismatch, then writes:

  * the fixture (binary, consumed by forth/qualify-delta-fixture.fs)
  * a JSON record with the operand bit patterns, the exact residues, the model
    prediction and the guard decisions

`--from-json` rebuilds the same fixture byte-for-byte from an archived record
without repeating the search.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from fractions import Fraction as F
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import delta_model as dm  # noqa: E402


def val(b): return dm.b2f(b)


def mk(exp: int, man: int, neg: bool = False) -> int:
    b = ((exp + 127) << 23) | (man & 0x7FFFFF)
    return b | (0x80000000 if neg else 0)


def analyze(mb: int, kb: int):
    a, b = F(val(mb)), F(val(kb))
    exact = a * b
    p = F(float(np.float32(float(exact))))
    return float(exact - p), float(p), mb, kb


def build(cols, beta_exp, n_v=2, n_k=1, s_k=128, B=1):
    key_dim = n_k * s_k
    qk_stride = 2 * key_dim
    v_stride = n_v * s_k
    cols = list(cols)
    while len(cols) < s_k:
        cols.append((dm.f2b(0.0), dm.f2b(0.0)))
    cols = cols[:s_k]
    qk = [0] * (B * qk_stride)
    v = [0] * (B * v_stride)
    decay = [dm.d2b(1.0)] * (B * n_v)
    bet = [dm.f2b(2.0 ** beta_exp)] * (B * n_v)
    state = []
    for h in range(n_v):
        for r in range(s_k):
            state += [c[0] for c in cols]
    for t in range(B):
        for i in range(key_dim):
            qk[t * qk_stride + i] = dm.f2b(1.0)
            qk[t * qk_stride + key_dim + i] = cols[i][1]
        for i in range(v_stride):
            v[t * v_stride + i] = dm.f2b(0.0)
    return dict(B=B, n_v=n_v, n_k=n_k, s_k=s_k, v_stride=v_stride,
                v_col_off=0, qk_stride=qk_stride, qk=qk, v=v, decay=decay,
                beta=bet, state=state)


def search(seed=20261222, grid=((-77, -30),), beta_exps=(40, 50, 56),
           npos=64, nneg=63, samples=6000):
    random.seed(seed)
    for Mexp, Kexp in grid:
        groups = {}
        for _ in range(samples):
            m1 = mk(Mexp, random.getrandbits(23))
            k1 = mk(Kexp, random.getrandbits(23))
            r, p, *_ = analyze(m1, k1)
            if p == 0 or abs(r) < 2.0 ** -149 or abs(r) >= 2.0 ** -126:
                continue
            groups.setdefault(p, []).append((r, m1, k1))
        for p, lst in groups.items():
            pos = [x for x in lst if x[0] > 0]
            neg = [x for x in lst if x[0] < 0]
            if not pos or not neg:
                continue
            ra, ma, ka = max(pos, key=lambda x: x[0])
            rb, mb_, kb_ = min(neg, key=lambda x: x[0])
            rel = max(ra, -rb) / p
            if rel < 2.0 ** -30:
                continue
            cols = [(ma, ka)] * npos + [(mb_ ^ 0x80000000, kb_)] * nneg
            for Bexp in beta_exps:
                fx = build(cols, Bexp)
                model = dm.run_models(fx)
                od = len(dm.diff(model["out_fa"], model["out_cpu"]))
                sd = len(dm.diff(model["st_fa"], model["st_cpu"]))
                if od or sd:
                    return dict(
                        Mexp=Mexp, Kexp=Kexp, beta_exp=Bexp, npos=npos,
                        nneg=nneg, p_bits=dm.f2b(float(p)),
                        pos_m=ma, pos_k=ka, neg_m=mb_ ^ 0x80000000, neg_k=kb_,
                        residue_pos=ra, residue_neg_signed=-rb,
                        residue_rel=rel, model_out_diffs=od,
                        model_state_diffs=sd, model_stats=model["stats"],
                        cols=cols)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-fixture", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--from-json", default=None)
    a = ap.parse_args()

    if a.from_json:
        rec = json.loads(Path(a.from_json).read_text())
        cols = [tuple(c) for c in rec["cols"]]
        fx = build(cols, rec["beta_exp"])
    else:
        rec = search()
        if rec is None:
            raise SystemExit("no counterexample found in this search grid")
        cols = rec["cols"]
        fx = build(cols, rec["beta_exp"])
    dm.write_fixture(a.out_fixture, fx["B"], fx["n_v"], fx["n_k"], fx["s_k"],
                     fx["v_stride"], fx["v_col_off"], fx["qk_stride"],
                     fx["qk"], fx["v"], fx["decay"], fx["beta"], fx["state"])
    rec = dict(rec)
    rec["fixture_layout"] = dict(B=fx["B"], n_v=fx["n_v"], n_k=fx["n_k"],
                                 s_k=fx["s_k"], v_stride=fx["v_stride"],
                                 v_col_off=fx["v_col_off"],
                                 qk_stride=fx["qk_stride"])
    Path(a.out_json).write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: rec[k] for k in rec if k != "cols"}, indent=1))


if __name__ == "__main__":
    main()
