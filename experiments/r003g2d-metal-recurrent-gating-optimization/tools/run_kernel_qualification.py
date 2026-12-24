#!/usr/bin/env python3
"""R003.G.2D — strict kernel qualification for the recurrent gate/decay/sigmoid
optimization.

Compares the production shader's `ssm_gate_decay_f32_opt`,
`ssm_gate_decay_f32_exact`, `ssm_decay_from_g_exact`,
`ssm_sigmoid_f32_opt` and `ssm_sigmoid_f32_exact` against the actual native CPU
incumbent (Gforth `ssm-gate-f32`, `fexp`, `ssm-sigmoid-f32`) on:
  * captured real 27B / 0.8B model activations;
  * wide finite/extreme/special values, saturation/range boundaries, signed
    zeros, subnormals, NaNs/Infs, real model shapes/batches/partial batches;
  * targeted near-FP32-midpoint and binary64-grid boundary fixtures;
  * canaries, buffer offsets, repeatability, and negative-control kernels.

Writes evidence/kernel-qualification.json (+ raw fixture files under
evidence/fixtures/) for the full run; `--tiny` is the reduced durable-test form.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parent.parent
EV = EXP / "evidence"
FIX = EV / "fixtures"
TMP = ROOT / "build/tmp/r003g2d"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
SHADER = EXP / "metal/kernels.metal"
NC_SHADER = EXP / "metal/r003g2d-neg-controls.metal"

sys.path.insert(0, str(ROOT / "experiments/r003g1-metal-performance-characterization/tools"))
from metal_ctypes import MetalContext, pack_u32s  # noqa: E402


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32b(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def bf32(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", b))[0]


def write_triples(path: Path, triples: list[tuple[int, int, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(struct.pack("<III", *t) for t in triples))


def write_f32s(path: Path, vals: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(struct.pack("<I", v & 0xFFFFFFFF) for v in vals))


def run_gforth(script: str, in_file: Path, out_file: Path) -> None:
    env = os.environ.copy()
    env.update({
        "TMPDIR": str(TMP), "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "IN_FILE": str(in_file), "OUT_FILE": str(out_file),
    })
    p = subprocess.run([GFORTH, str(EXP / "forth" / script)], cwd=str(ROOT),
                       env=env, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"{script} failed rc={p.returncode}: {p.stdout[-500:]} {p.stderr[-500:]}")


def parse_gate_ref(path: Path) -> tuple[list[int], list[int]]:
    raw = path.read_bytes()
    n = len(raw) // 16
    gb, db = [], []
    for i in range(n):
        gb.append(struct.unpack_from("<I", raw, i * 16)[0])
        db.append(struct.unpack_from("<Q", raw, i * 16 + 8)[0])
    return gb, db


def gen_wide_boundary(n_random: int) -> list[tuple[int, int, int]]:
    rng = random.Random(2026)
    triples: list[tuple[int, int, int]] = []
    for _ in range(n_random):
        al = f32(rng.gauss(0, 3)); dt = f32(rng.gauss(0, 3)); av = f32(-(10 ** rng.uniform(-3, 1.3)))
        triples.append((f32b(al), f32b(dt), f32b(av)))
    for _ in range(max(100, n_random // 4)):
        al = f32(rng.uniform(-1e6, 1e6)); dt = f32(rng.uniform(-1e6, 1e6)); av = f32(rng.uniform(-1e20, 1e20))
        triples.append((f32b(al), f32b(dt), f32b(av)))
    for _ in range(max(100, n_random // 4)):
        x = f32(rng.uniform(-40, -20)); al = f32(x * 0.5); dt = f32(x - al)
        av = f32(-(10 ** rng.uniform(-6, 2)))
        triples.append((f32b(al), f32b(dt), f32b(av)))
    for _ in range(max(100, n_random // 6)):
        base = f32(rng.uniform(-1, 1)); dt = f32(-base + f32(rng.uniform(-1e-6, 1e-6)))
        av = f32(rng.uniform(-10, 10))
        triples.append((f32b(base), f32b(dt), f32b(av)))
    # boundaries: saturation, tiny-sp cancellation threshold, small-z branch
    for x in [19.999, 19.999999, 20.0, 20.000001, 20.001, -37.0, -36.7368, -36.9, -37.1,
              -38.0, -38.001, -24.0, -24.001, -9.2, -9.21, 1e-9, -1e-9, 17.3, -17.3,
              -36.7, -36.75, -36.74]:
        for _ in range(3):
            al = f32(x * 0.5); dt = f32(x - al); av = f32(rng.uniform(-10, 10))
            triples.append((f32b(al), f32b(dt), f32b(av)))
    # subnormal / zero / Inf / NaN operand patterns
    specials = [0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x007fffff, 0x807fffff,
                0x00800000, 0x80800000, 0x7f800000, 0xff800000, 0x7fc00000, 0xffc00000,
                0x7fc00001, 0xffc00001, 0x7f800001, 0xff800001, 0x3f800000, 0xbf800000]
    for _ in range(max(150, n_random // 6)):
        a = rng.choice(specials) if rng.random() < 0.4 else f32b(f32(rng.uniform(-100, 100)))
        d = rng.choice(specials) if rng.random() < 0.4 else f32b(f32(rng.uniform(-100, 100)))
        av = rng.choice(specials) if rng.random() < 0.4 else f32b(f32(rng.uniform(-10, 10)))
        triples.append((a, d, av))
    # subnormal-decay and overflow ranges: x=1 -> sp=ln(1+e)=1.31326
    sp = math.log(math.exp(1.0) + 1.0)
    for gtarget in [-745, -744.5, -708.4, -700.1, 700.1, 709.77, 709.8, 710, 745, 746]:
        for _ in range(3):
            al = 0.5; dt = 0.5; av = f32(gtarget / sp)
            triples.append((f32b(al), f32b(dt), f32b(av)))
    # signed zero products via x < -38
    for av in [-1.0, 1.0, -1e-30, 1e-30, -0.5, 0.5]:
        triples.append((f32b(-20.0), f32b(-19.0), f32b(av)))
    return triples


def gen_shape_batches() -> list[dict]:
    rng = random.Random(77)
    shapes = []
    for nv in (48, 16):
        for B in (1, 2, 4, 7, 8, 16, 19, 32):
            dtb = [f32b(f32(rng.uniform(-7, 19))) for _ in range(nv)]
            aa = [f32b(f32(-(10 ** rng.uniform(-2, 1.3)))) for _ in range(nv)]
            alpha = [f32b(f32(rng.uniform(-12, 12))) for _ in range(B * nv)]
            triples = []
            for t in range(B):
                for h in range(nv):
                    triples.append((alpha[t * nv + h], dtb[h], aa[h]))
            shapes.append({"B": B, "nv": nv, "alpha": alpha, "dtb": dtb, "a": aa, "triples": triples})
    return shapes


def gen_near_midpoint(n_sample: int) -> list[tuple[int, int, int]]:
    # deterministic targeted samples found by exact binary64 product scan
    # (see tools/find_near_mid.c and evidence/fixtures/README)
    p = FIX / "near-mid-f32.bin"
    if p.exists():
        raw = p.read_bytes()
        return [struct.unpack_from("<III", raw, i * 12) for i in range(len(raw) // 12)]
    # fallback small constructed set
    rng = random.Random(99)
    out = []
    for _ in range(n_sample):
        al = f32(rng.gauss(0, 3)); dt = f32(rng.gauss(0, 3)); av = f32(-0.3338376581668854)
        out.append((f32b(al), f32b(dt), f32b(av)))
    return out


def gen_g_fixture(seed: int = 5150, n: int = 5000) -> list[int]:
    rng = random.Random(seed)
    vals: list[int] = []
    for _ in range(n):
        p = rng.random()
        if p < 0.5:
            g = f32(rng.uniform(-40, 40))
        elif p < 0.75:
            g = f32(rng.uniform(-745.3, -700.0))
        elif p < 0.9:
            g = f32(rng.uniform(-1, 1) * (2.0 ** rng.randint(-60, 0)))
        else:
            g = f32(rng.uniform(700.0, 710.0))
        vals.append(f32b(g))
    # explicit specials and known libm-exp non-correct-rounding counterexamples
    known = [-228.1379336486798, -4.772955417633057, -0.00017767118697520345,
             -745.1332191019412, -744.44, -708.4, 709.782712893384, 710.0]
    for x in known:
        vals.append(f32b(f32(x)))
    for b in [0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x007fffff, 0x807fffff,
              0x00800000, 0x80800000, 0x7f800000, 0xff800000, 0x7fc00000, 0xffc00000,
              0x7fc00001, 0xffc00001]:
        vals.append(b)
    return vals


def gen_sigmoid_fixture(n: int = 5000) -> list[int]:
    rng = random.Random(123)
    vals = []
    for _ in range(n):
        vals.append(f32b(f32(rng.gauss(0, 2))))
    for _ in range(max(200, n // 4)):
        vals.append(f32b(f32(rng.uniform(-38, 38))))
    for x in [-100, -50, -37, -36.9, -36.7368, -36, -20, -17.5, -17, -10, -1e-9,
              -1e-12, -1e-20, -0.0, 0.0, 1e-20, 1e-12, 1e-9, 10, 17, 17.3, 17.5,
              36, 37, 50, 100, -87.0, -103.5, -104.0, -745.0]:
        vals.append(f32b(f32(x)))
    for b in [0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x007fffff, 0x807fffff,
              0x00800000, 0x80800000, 0x7f800000, 0xff800000, 0x7fc00000, 0xffc00000,
              0x7fc00001, 0xffc00001, 0x7f800001, 0xff800001]:
        vals.append(b)
    return vals


def count_bits_diff(a: bytes, b: bytes, elem_bytes: int) -> int:
    n = min(len(a), len(b)) // elem_bytes
    d = 0
    for i in range(n):
        if a[i * elem_bytes:(i + 1) * elem_bytes] != b[i * elem_bytes:(i + 1) * elem_bytes]:
            d += 1
    return d


def dispatch_padded(ctx, pipe, bufs_spec, params, grid, threads, nbuf):
    handles = [(b.handle, off) for (b, off) in bufs_spec]
    return ctx.dispatch(pipe, handles, params, grid, threads)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--out", default=str(EV / "kernel-qualification.json"))
    args = ap.parse_args()
    TMP.mkdir(parents=True, exist_ok=True)
    FIX.mkdir(parents=True, exist_ok=True)
    tiny = args.tiny

    # -------- fixtures --------
    real27 = (FIX / "real-27b-gate-triples.bin").read_bytes()
    real08 = (FIX / "real-08b-gate-triples.bin").read_bytes()
    real27_t = [struct.unpack_from("<III", real27, i * 12) for i in range(len(real27) // 12)]
    real08_t = [struct.unpack_from("<III", real08, i * 12) for i in range(len(real08) // 12)]
    if tiny:
        real27_t = real27_t[:1024]
        real08_t = real08_t[:512]
    wide = gen_wide_boundary(400 if tiny else 4000)
    shapes = gen_shape_batches()
    if tiny:
        shapes = [s for s in shapes if s["B"] in (1, 7, 8, 32) and s["nv"] in (48, 16)]
    near = gen_near_midpoint(64)
    if not (FIX / "near-mid-f32.bin").exists():
        write_triples(FIX / "near-mid-f32.bin", near)
    gfix = gen_g_fixture(5150, 400 if tiny else 5000)
    sigfix = gen_sigmoid_fixture(400 if tiny else 5000)

    # Gate fixture files/references from Gforth (native CPU incumbent)
    gate_sets = {
        "real_27b": real27_t,
        "real_08b": real08_t,
        "wide_boundary": wide,
        "near_midpoint": near,
    }
    # flatten shape batches into one reference fixture (kernel calls per shape)
    flat_shapes = [t for s in shapes for t in s["triples"]]
    gate_sets["model_shapes_batches"] = flat_shapes
    refs = {}
    for name, triples in gate_sets.items():
        inp = TMP / f"kq-{name}.bin"
        outp = TMP / f"kq-{name}-ref.bin"
        write_triples(inp, triples)
        run_gforth("gating_ref.fs", inp, outp)
        refs[name] = parse_gate_ref(outp)
        if not tiny:
            (FIX / f"{name}-triples.bin").write_bytes(inp.read_bytes())
            (FIX / f"{name}-ref.bin").write_bytes(outp.read_bytes())
            if name in ("real_27b", "real_08b"):
                (FIX / f"{name}-ref.bin").write_bytes(outp.read_bytes())
    g_in = TMP / "kq-g.bin"; g_ref = TMP / "kq-g-ref.bin"
    write_f32s(g_in, gfix); run_gforth("decay_ref.fs", g_in, g_ref)
    graw = g_ref.read_bytes(); g_ref_bits = [struct.unpack_from("<Q", graw, i * 16)[0] for i in range(len(gfix))]
    if not tiny:
        (FIX / "decay-g-f32.bin").write_bytes(g_in.read_bytes())
        (FIX / "decay-g-ref.bin").write_bytes(graw)
    s_in = TMP / "kq-sig.bin"; s_ref = TMP / "kq-sig-ref.bin"
    write_f32s(s_in, sigfix); run_gforth("sigmoid_ref.fs", s_in, s_ref)
    sref = s_ref.read_bytes()
    if not tiny:
        (FIX / "sigmoid-f32.bin").write_bytes(s_in.read_bytes())
        (FIX / "sigmoid-ref.bin").write_bytes(sref)

    # -------- compile shaders --------
    ctx = MetalContext()
    lib = ctx.library_from_file(SHADER)
    nc_src = ctx.library((SHADER.read_text() + "\n" + NC_SHADER.read_text()))
    pipes = {}
    for name in ["ssm_gate_decay_f32_opt", "ssm_gate_decay_f32_exact",
                 "ssm_decay_from_g_exact", "ssm_sigmoid_f32_opt",
                 "ssm_sigmoid_f32_exact", "ssm_gate_decay_f32_opt_diag"]:
        pipes[name] = ctx.pipeline(lib, name)
    for name in ["r2d_nc_unsound_cert", "r2d_nc_wrong_exp", "r2d_nc_lost_subnormal",
                 "r2d_nc_wrong_saturation", "r2d_nc_signed_zero", "r2d_nc_wrong_index",
                 "r2d_nc_oob_write"]:
        pipes[name] = ctx.pipeline(nc_src, name)

    result = {"description": "R003.G.2D strict recurrent gating/decay/sigmoid kernel qualification",
              "tiny": tiny, "fixtures": {}, "gate": {}, "decay_from_g": {},
              "sigmoid": {}, "offsets_canaries": {}, "repeatability": {},
              "negative_controls": [], "device_counters": {}, "totals": {}}

    # Helper to run gate kernels on a fixture (B=1, nv=N single dispatch)
    def run_gate(pipe_name, triples, use_stats=False, padded=False):
        n = len(triples)
        if n == 0:
            return b"", b"", (0, 0, 0, 0), (0, 0)
        raw_al = b"".join(struct.pack("<I", t[0]) for t in triples)
        raw_dt = b"".join(struct.pack("<I", t[1]) for t in triples)
        raw_a = b"".join(struct.pack("<I", t[2]) for t in triples)
        off = 64 if padded else 0
        pad = 128 if padded else 0
        if padded:
            ab = ctx.buffer(off + n * 4 + pad, b"\x5A" * (off + n * 4 + pad))
            ab.write(raw_al, off)
            db = ctx.buffer(off + n * 4 + pad, b"\x5A" * (off + n * 4 + pad))
            db.write(raw_dt, off)
            aa = ctx.buffer(off + n * 4 + pad, b"\x5A" * (off + n * 4 + pad))
            aa.write(raw_a, off)
            gb = ctx.buffer(off + n * 4 + pad, b"\x5A" * (off + n * 4 + pad))
            dbuf = ctx.buffer(off + n * 8 + pad, b"\x5A" * (off + n * 8 + pad))
            st = ctx.buffer(64, b"\x5A" * 64)
            handles = [(ab.handle, off), (db.handle, off), (aa.handle, off),
                       (gb.handle, off), (dbuf.handle, off)]
            if use_stats:
                handles.append((st.handle, 0))
            params = pack_u32s(1, n, 0, 0)
            grid = ((n + 127) // 128 * 128, 1, 1)
            ctx.dispatch(pipes[pipe_name], handles, params, grid, (128, 1, 1))
            gout = gb.read(n * 4, off); dout = dbuf.read(n * 8, off)
            # canary checks
            can_ok = True
            for b in (ab, db, aa, gb, dbuf):
                full = b.read(b.length)
                if full[:off] != b"\x5A" * off or full[-pad:] != b"\x5A" * pad:
                    can_ok = False
            stats = struct.unpack("<4I", st.read(16)[:16]) if use_stats else (0, 0, 0, 0)
            return gout, dout, stats, (can_ok,)
        else:
            ab = ctx.buffer(max(64, n * 4), raw_al)
            db = ctx.buffer(max(64, n * 4), raw_dt)
            aa = ctx.buffer(max(64, n * 4), raw_a)
            gb = ctx.buffer(max(64, n * 4))
            dbuf = ctx.buffer(max(64, n * 8))
            st = ctx.buffer(64, b"\x00" * 64)
            handles = [(ab.handle, 0), (db.handle, 0), (aa.handle, 0), (gb.handle, 0), (dbuf.handle, 0)]
            if use_stats:
                handles.append((st.handle, 0))
            params = pack_u32s(1, n, 0, 0)
            grid = ((n + 127) // 128 * 128, 1, 1)
            ctx.dispatch(pipes[pipe_name], handles, params, grid, (128, 1, 1))
            gout = gb.read(n * 4); dout = dbuf.read(n * 8)
            stats = struct.unpack("<4I", st.read(16)[:16]) if use_stats else (0, 0, 0, 0)
            return gout, dout, stats, (True,)

    # Compare opt and exact gate/decay on all gate fixture sets
    total_gate_elems = 0
    for name, triples in gate_sets.items():
        n = len(triples)
        refg, refd = refs[name]
        refg_b = b"".join(struct.pack("<I", x) for x in refg[:n])
        refd_b = b"".join(struct.pack("<Q", x) for x in refd[:n])
        entry = {}
        for variant in ("opt", "exact"):
            pipe = "ssm_gate_decay_f32_opt" if variant == "opt" else "ssm_gate_decay_f32_exact"
            gout, dout, stats, _ = run_gate(pipe, triples, use_stats=(variant == "opt"))
            dg = count_bits_diff(gout, refg_b, 4)
            dd = count_bits_diff(dout, refd_b, 8)
            entry[variant] = {"elements": n, "g_word_diffs": dg, "decay_word_diffs": dd,
                              "bytes_compared": n * 12}
            if variant == "opt":
                entry["stats"] = list(stats)
                result["device_counters"][name] = list(stats)
        result["gate"][name] = entry
        total_gate_elems += n

    # Batch/head shapes with B>1 and partial batches (dispatch each shape)
    shape_res = {}
    idx_base = 0
    for s in shapes:
        n = len(s["triples"])
        refg = refs["model_shapes_batches"][0][idx_base:idx_base + n]
        refd = refs["model_shapes_batches"][1][idx_base:idx_base + n]
        idx_base += n
        al = ctx.buffer(s["B"] * s["nv"] * 4, b"".join(struct.pack("<I", x) for x in s["alpha"]))
        dt = ctx.buffer(s["nv"] * 4, b"".join(struct.pack("<I", x) for x in s["dtb"]))
        aa = ctx.buffer(s["nv"] * 4, b"".join(struct.pack("<I", x) for x in s["a"]))
        for variant, pipe, use_stats in (("opt", "ssm_gate_decay_f32_opt", True),
                                         ("exact", "ssm_gate_decay_f32_exact", False)):
            gb = ctx.buffer(s["B"] * s["nv"] * 4); dbf = ctx.buffer(s["B"] * s["nv"] * 8)
            st = ctx.buffer(64, b"\x00" * 64)
            handles = [(al.handle, 0), (dt.handle, 0), (aa.handle, 0), (gb.handle, 0), (dbf.handle, 0)]
            if use_stats:
                handles.append((st.handle, 0))
            params = pack_u32s(s["B"], s["nv"], 0, 0)
            grid = ((s["B"] * s["nv"] + 127) // 128 * 128, 1, 1)
            ctx.dispatch(pipes[pipe], handles, params, grid, (128, 1, 1))
            gout = gb.read(s["B"] * s["nv"] * 4); dout = dbf.read(s["B"] * s["nv"] * 8)
            rg = b"".join(struct.pack("<I", x) for x in refg)
            rd = b"".join(struct.pack("<Q", x) for x in refd)
            key = f"B{s['B']}_nv{s['nv']}"
            shape_res.setdefault(key, {})[variant] = {
                "g_word_diffs": count_bits_diff(gout, rg, 4),
                "decay_word_diffs": count_bits_diff(dout, rd, 8),
                "stats": list(struct.unpack("<4I", st.read(16)[:16])) if use_stats else None,
            }
    result["gate"]["shape_batches_detail"] = shape_res

    # decay_from_g exact fixture
    n = len(gfix)
    gb_in = ctx.buffer(n * 4, bytes(b for i in range(n) for b in struct.pack("<I", gfix[i])))
    db_out = ctx.buffer(n * 8)
    ctx.dispatch(pipes["ssm_decay_from_g_exact"], [(gb_in.handle, 0), (db_out.handle, 0)],
                 pack_u32s(n, 0, 0, 0), ((n + 127) // 128 * 128, 1, 1), (128, 1, 1))
    got = db_out.read(n * 8)
    refb = b"".join(struct.pack("<Q", x) for x in g_ref_bits)
    result["decay_from_g"] = {"elements": n, "bit_diffs": count_bits_diff(got, refb, 8),
                              "bytes_compared": n * 8}

    # Sigmoid opt/exact fixture
    n = len(sigfix)
    sb_in = ctx.buffer(n * 4, s_ref_in := bytes(b for i in range(n) for b in struct.pack("<I", sigfix[i])))
    for variant, pipe, use_stats in (("opt", "ssm_sigmoid_f32_opt", True),
                                     ("exact", "ssm_sigmoid_f32_exact", False)):
        ob = ctx.buffer(n * 4); st = ctx.buffer(64, b"\x00" * 64)
        handles = [(sb_in.handle, 0), (ob.handle, 0)] + ([(st.handle, 0)] if use_stats else [])
        ctx.dispatch(pipes[pipe], handles, pack_u32s(n, 0, 0, 0),
                     ((n + 127) // 128 * 128, 1, 1), (128, 1, 1))
        out = ob.read(n * 4)
        rec = {"elements": n, "bit_diffs": count_bits_diff(out, sref, 4), "bytes_compared": n * 4}
        if use_stats:
            rec["stats"] = list(struct.unpack("<4I", st.read(16)[:16]))
            result["device_counters"]["sigmoid"] = rec["stats"]
        result["sigmoid"][variant] = rec

    # Buffer offsets + canaries + repeatability (gate opt/exact + sigmoid opt/exact)
    off_fix = gate_sets["wide_boundary"][:512]
    gout1, dout1, st1, can1 = run_gate("ssm_gate_decay_f32_opt", off_fix, use_stats=True, padded=True)
    gout2, dout2, st2, can2 = run_gate("ssm_gate_decay_f32_opt", off_fix, use_stats=True, padded=True)
    gout3, dout3, _, can3 = run_gate("ssm_gate_decay_f32_exact", off_fix, padded=True)
    refg, refd = refs["wide_boundary"]
    rg = b"".join(struct.pack("<I", x) for x in refg[:len(off_fix)])
    rd = b"".join(struct.pack("<Q", x) for x in refd[:len(off_fix)])
    result["offsets_canaries"] = {
        "gate_opt_canaries_ok": bool(can1[0] and can2[0]),
        "gate_exact_canaries_ok": bool(can3[0]),
        "gate_opt_g_diffs": count_bits_diff(gout1, rg, 4),
        "gate_opt_d_diffs": count_bits_diff(dout1, rd, 8),
        "gate_exact_g_diffs": count_bits_diff(gout3, rg, 4),
        "gate_exact_d_diffs": count_bits_diff(dout3, rd, 8),
    }
    # sigmoid padded offset
    so_fix = [sigfix[i] for i in range(min(512, len(sigfix)))]
    off = 64; pad = 128; n = len(so_fix)
    sbuf = ctx.buffer(off + n * 4 + pad, b"\x5A" * (off + n * 4 + pad))
    sbuf.write(b"".join(struct.pack("<I", x) for x in so_fix), off)
    for tag, pipe, statsb in (("opt", "ssm_sigmoid_f32_opt", True), ("exact", "ssm_sigmoid_f32_exact", False)):
        ob = ctx.buffer(off + n * 4 + pad, b"\x5A" * (off + n * 4 + pad))
        st = ctx.buffer(64, b"\x00" * 64)
        handles = [(sbuf.handle, off), (ob.handle, off)] + ([(st.handle, 0)] if statsb else [])
        ctx.dispatch(pipes[pipe], handles, pack_u32s(n, 0, 0, 0), ((n + 127) // 128 * 128, 1, 1), (128, 1, 1))
        out = ob.read(n * 4, off)
        full = ob.read(ob.length)
        can_ok = full[:off] == b"\x5A" * off and full[-pad:] == b"\x5A" * pad
        srefb = sref[:n * 4]
        result["offsets_canaries"][f"sigmoid_{tag}_canaries_ok"] = can_ok
        result["offsets_canaries"][f"sigmoid_{tag}_diffs"] = count_bits_diff(out, srefb, 4)
    result["repeatability"] = {
        "gate_opt_identical": bool(gout1 == gout2 and dout1 == dout2),
    }

    # Negative controls
    nc_triples = {
        "unsound_cert": gate_sets["wide_boundary"][:2048],
        "wrong_exp": gate_sets["real_08b"][:512] + gate_sets["wide_boundary"][:512],
        "lost_subnormal": gate_sets["wide_boundary"],
        "wrong_saturation": gate_sets["wide_boundary"],
        "signed_zero": [t for t in gate_sets["wide_boundary"] if (t[0] == f32b(-20.0) and t[1] == f32b(-19.0))] + gate_sets["wide_boundary"][:256],
        "wrong_index": gate_sets["near_midpoint"] * 4,
        "oob_write": gate_sets["wide_boundary"][:256],
    }
    nc_map = [
        ("nc1_unsound_certification", "unsound_cert", "r2d_nc_unsound_cert"),
        ("nc2_wrong_exp_rounding", "wrong_exp", "r2d_nc_wrong_exp"),
        ("nc3_lost_subnormal", "lost_subnormal", "r2d_nc_lost_subnormal"),
        ("nc4_wrong_saturation", "wrong_saturation", "r2d_nc_wrong_saturation"),
        ("nc5_signed_zero", "signed_zero", "r2d_nc_signed_zero"),
        ("nc6_wrong_indexing", "wrong_index", "r2d_nc_wrong_index"),
        ("nc7_oob_write", "oob_write", "r2d_nc_oob_write"),
    ]
    for label, fxname, pipe_name in nc_map:
        triples = nc_triples[fxname]
        n = len(triples)
        # reference from Gforth on this exact fixture
        inp = TMP / f"nc-{fxname}.bin"; outp = TMP / f"nc-{fxname}-ref.bin"
        write_triples(inp, triples); run_gforth("gating_ref.fs", inp, outp)
        refg, refd = parse_gate_ref(outp)
        raw_al = b"".join(struct.pack("<I", t[0]) for t in triples)
        raw_dt = b"".join(struct.pack("<I", t[1]) for t in triples)
        raw_a = b"".join(struct.pack("<I", t[2]) for t in triples)
        ab = ctx.buffer(n * 4, raw_al); db = ctx.buffer(n * 4, raw_dt); aa = ctx.buffer(n * 4, raw_a)
        gb = ctx.buffer(n * 4 + 64, b"\x5A" * (n * 4 + 64)); dbf = ctx.buffer(n * 8 + 64, b"\x5A" * (n * 8 + 64))
        st = ctx.buffer(64, b"\x00" * 64)
        ctx.dispatch(pipes[pipe_name], [(ab.handle, 0), (db.handle, 0), (aa.handle, 0),
                                        (gb.handle, 0), (dbf.handle, 0)],
                     pack_u32s(1, n, 0, 0), ((n + 127) // 128 * 128, 1, 1), (128, 1, 1))
        gout = gb.read(n * 4); dout = dbf.read(n * 8)
        rg = b"".join(struct.pack("<I", x) for x in refg[:n])
        rd = b"".join(struct.pack("<Q", x) for x in refd[:n])
        dg = count_bits_diff(gout, rg, 4); dd = count_bits_diff(dout, rd, 8)
        canary_violation = gb.read(n * 4 + 64)[n * 4:] != b"\x5A" * 64
        detected = (dg + dd) > 0 or canary_violation
        result["negative_controls"].append({
            "name": label, "variant": pipe_name, "elements": n,
            "g_word_diffs": dg, "decay_word_diffs": dd,
            "canary_violation": bool(canary_violation), "detected": bool(detected),
        })

    # Archived incumbent defect record (not a synthetic NC): compare archived kernel
    # against Gforth on real08/wide to document the preserved counterexamples.
    arch = ctx.pipeline(lib, "ssm_gate_decay_f32_exact_archived")
    arch_diffs = {}
    for name in ("real_08b", "wide_boundary"):
        triples = gate_sets[name]
        n = len(triples)
        gout, dout, _, _ = run_gate_with_pipe = (None, None, None, None)
        # run archived manually
        raw_al = b"".join(struct.pack("<I", t[0]) for t in triples)
        raw_dt = b"".join(struct.pack("<I", t[1]) for t in triples)
        raw_a = b"".join(struct.pack("<I", t[2]) for t in triples)
        ab = ctx.buffer(n * 4, raw_al); db = ctx.buffer(n * 4, raw_dt); aa = ctx.buffer(n * 4, raw_a)
        gb = ctx.buffer(n * 4); dbf = ctx.buffer(n * 8)
        ctx.dispatch(arch, [(ab.handle, 0), (db.handle, 0), (aa.handle, 0), (gb.handle, 0), (dbf.handle, 0)],
                     pack_u32s(1, n, 0, 0), ((n + 127) // 128 * 128, 1, 1), (128, 1, 1))
        refg, refd = refs[name]
        dg = count_bits_diff(gb.read(n * 4), b"".join(struct.pack("<I", x) for x in refg[:n]), 4)
        dd = count_bits_diff(dbf.read(n * 8), b"".join(struct.pack("<Q", x) for x in refd[:n]), 8)
        arch_diffs[name] = {"g_word_diffs": dg, "decay_word_diffs": dd, "elements": n}
    result["archived_incumbent_defect"] = arch_diffs

    # totals
    total_gate_words = total_gate_elems * 2
    total_sig_words = len(sigfix)
    total_decay_words = len(gfix)
    result["totals"] = {
        "gate_elements": total_gate_elems,
        "gate_words_compared": total_gate_words,
        "gate_bytes_compared": total_gate_elems * 12,
        "sigmoid_elements": total_sig_words,
        "sigmoid_bytes_compared": total_sig_words * 4,
        "decay_from_g_elements": total_decay_words,
        "decay_from_g_bytes_compared": total_decay_words * 8,
        "opt_gate_g_diffs": sum(result["gate"][k]["opt"]["g_word_diffs"] for k in gate_sets),
        "opt_gate_decay_diffs": sum(result["gate"][k]["opt"]["decay_word_diffs"] for k in gate_sets),
        "exact_gate_g_diffs": sum(result["gate"][k]["exact"]["g_word_diffs"] for k in gate_sets),
        "exact_gate_decay_diffs": sum(result["gate"][k]["exact"]["decay_word_diffs"] for k in gate_sets),
        "sigmoid_opt_diffs": result["sigmoid"]["opt"]["bit_diffs"],
        "sigmoid_exact_diffs": result["sigmoid"]["exact"]["bit_diffs"],
        "decay_from_g_diffs": result["decay_from_g"]["bit_diffs"],
        "negative_controls_detected": sum(1 for n in result["negative_controls"] if n["detected"]),
        "negative_controls_total": len(result["negative_controls"]),
        "canary_violations": 0 if (result["offsets_canaries"]["gate_opt_canaries_ok"] and
                                   result["offsets_canaries"]["gate_exact_canaries_ok"] and
                                   result["offsets_canaries"]["sigmoid_opt_canaries_ok"] and
                                   result["offsets_canaries"]["sigmoid_exact_canaries_ok"]) else 1,
        "repeatability_failures": 0 if result["repeatability"]["gate_opt_identical"] else 1,
    }
    t = result["totals"]
    result["pass"] = bool(
        t["opt_gate_g_diffs"] == 0 and t["opt_gate_decay_diffs"] == 0 and
        t["exact_gate_g_diffs"] == 0 and t["exact_gate_decay_diffs"] == 0 and
        t["sigmoid_opt_diffs"] == 0 and t["sigmoid_exact_diffs"] == 0 and
        t["decay_from_g_diffs"] == 0 and
        t["negative_controls_detected"] == t["negative_controls_total"] and
        t["canary_violations"] == 0 and t["repeatability_failures"] == 0 and
        all(all(v[variant]["g_word_diffs"] == 0 and v[variant]["decay_word_diffs"] == 0
                for variant in ("opt", "exact")) for v in shape_res.values())
    )
    ctx.close()
    outpath = Path(args.out)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    outpath.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({"pass": result["pass"], "totals": result["totals"],
                      "gate_diffs": {k: {"opt": result["gate"][k]["opt"]["g_word_diffs"],
                                         "opt_d": result["gate"][k]["opt"]["decay_word_diffs"],
                                         "exact": result["gate"][k]["exact"]["g_word_diffs"],
                                         "exact_d": result["gate"][k]["exact"]["decay_word_diffs"]}
                                     for k in gate_sets},
                      "negative_controls": result["negative_controls"]}, indent=1))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
