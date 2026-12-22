#!/usr/bin/env python3
"""R003.F.4C.3 Milestone 1 — DeltaNet exact-fallback NaN/Inf fidelity.

Writes adversarial fixtures (NaN payloads/signs in state, q, k, v, beta and
binary64 decay, including sNaN and combinations), runs the corrected
ssm_delta_f32_exact kernel through the R003.F.4C.2 fixture harness (GPU-owned
persistent state, strict u32 comparison against the native NEON incumbent),
and archives raw fixtures/logs + a structured summary under evidence/delta-nan/.
"""
from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EV = EXP / "evidence" / "delta-nan"
ASG = ROOT / "build/tmp/r003f4c3"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
SHADER = EXP / "metal/kernels.metal"
FIX_FORTH = ROOT / "experiments/r003f4c2-metal-deltanet-qualification/forth/qualify-delta-fixture.fs"


def f32(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def d2b(x: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def build(out: Path, name: str) -> None:
    B, nv, nk, sk = 1, 2, 1, 128
    vstr, vco, qks = nv * sk, 0, 2 * nk * sk
    qk = [f32(0.5)] * qks
    v = [f32(0.5)] * vstr
    dec = [d2b(0.9)] * nv
    bet = [f32(0.5)] * nv
    st = [f32(0.1)] * (nv * sk * sk)
    if name == "dec_nan_pos":
        dec[0] = 0x7FF8000020000000
    elif name == "dec_nan_neg":
        dec[0] = 0xFFF8000020000000
    elif name == "dec_nan_payload":
        dec[0] = 0x7FF8000020000007
    elif name == "dec_nan_lowbit_only":
        dec[0] = 0x7FF0000000000001
    elif name == "dec_snan":
        dec[0] = 0x7FF0000020000001
    elif name == "dec_nan_plus_multi_f32":
        dec[0] = 0x7FF8000020000000
        qk[0] = 0x7FC00001; qk[128] = 0xFFC00002; qk[qks // 2] = 0x7FC00003
        st[0] = 0x7FC00004; st[1] = 0xFFC00005; st[sk] = 0x7FC00006
        v[0] = 0xFFC00007; bet[0] = 0x7FC00008; bet[1] = 0xFFC00009
    elif name == "dec_nan_and_state_nan":
        dec[0] = 0x7FF8000020000001
        st[0] = 0xFFC0000A; st[1] = 0x7FC0000B
    elif name == "dec_nan_and_qk_nan":
        dec[0] = 0xFFF8000020000002
        qk[0] = 0xFFC0000C; qk[128] = 0x7FC0000D
    elif name == "multi_nan_finite_decay":
        qk[0] = 0x7FC00001; qk[128] = 0xFFC00002; qk[qks // 2] = 0x7FC00003
        st[0] = 0x7FC00004; st[1] = 0xFFC00005; st[sk] = 0x7FC00006
        v[0] = 0xFFC00007; bet[0] = 0x7FC00008; bet[1] = 0xFFC00009
    elif name == "inf_zero":
        qk[0] = 0x7F800000; qk[128] = 0x00000000; v[0] = 0x7F800000
        bet[0] = 0; st[0] = 0x7F800000
    elif name == "snan_state":
        qk[0] = 0x7F800001; st[0] = 0xFF800001
    else:
        raise ValueError(name)
    with out.open("wb") as f:
        f.write(struct.pack("<IIIIIIII", 0x32433446, B, nv, nk, sk, vstr, vco, qks))
        f.write(struct.pack(f"<{len(qk)}I", *qk))
        f.write(struct.pack(f"<{len(v)}I", *v))
        f.write(struct.pack(f"<{len(dec)}Q", *dec))
        f.write(struct.pack(f"<{len(bet)}I", *bet))
        f.write(struct.pack(f"<{len(st)}I", *st))


def main() -> int:
    EV.mkdir(parents=True, exist_ok=True)
    (ASG / "delta-nan").mkdir(parents=True, exist_ok=True)
    names = [
        "dec_nan_pos", "dec_nan_neg", "dec_nan_payload", "dec_nan_lowbit_only",
        "dec_snan", "dec_nan_plus_multi_f32", "dec_nan_and_state_nan",
        "dec_nan_and_qk_nan", "multi_nan_finite_decay", "inf_zero", "snan_state",
    ]
    rows = []
    all_ok = True
    for name in names:
        fx = ASG / "delta-nan" / f"{name}.bin"
        build(fx, name)
        res = ASG / "delta-nan" / f"{name}-results.bin"
        env = os.environ.copy()
        env["FORTHBRAIN_LIBDIR"] = str(ROOT / "build")
        env["XDG_CACHE_HOME"] = str(ROOT / "build/cache")
        env["TMPDIR"] = str(ASG)
        env["R4C2_FIXTURE"] = str(fx)
        env["R4C2_RESULTS"] = str(res)
        env["R4C2_SHADER"] = str(SHADER)
        proc = subprocess.run([GFORTH, str(FIX_FORTH)], cwd=str(ROOT), env=env,
                              capture_output=True, text=True, timeout=180, check=False)
        out = proc.stdout + ("\n--- STDERR ---\n" + proc.stderr if proc.stderr else "")
        log = EV / f"{name}.log"
        log.write_text(out)
        shutil.copy2(fx, EV / f"{name}.bin")
        shutil.copy2(res, EV / f"{name}-results.bin")
        summary = {}
        for line in proc.stdout.splitlines():
            if line.startswith("SUMMARY "):
                for tok in line.split()[1:]:
                    if "=" in tok:
                        k, v = tok.split("=", 1)
                        try:
                            summary[k] = int(v)
                        except ValueError:
                            summary[k] = v
        ok = (proc.returncode == 0 and summary.get("out_diffs") == 0 and
              summary.get("state_diffs") == 0 and summary.get("repeat_out_diffs") == 0 and
              summary.get("repeat_state_diffs") == 0 and summary.get("depth") == 0 and
              summary.get("fdepth") == 0)
        all_ok = all_ok and ok
        rows.append({"name": name, "ok": bool(ok), "rc": proc.returncode, **summary})
        print(f"[delta-nan] {name:26s} ok={ok} out_diffs={summary.get('out_diffs')} "
              f"state_diffs={summary.get('state_diffs')}", flush=True)
    (EV / "summary.json").write_text(json.dumps({"all_pass": bool(all_ok), "cases": rows}, indent=2) + "\n")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
