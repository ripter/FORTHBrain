#!/usr/bin/env python3
"""R003.F.4C.3 Milestone 1 — RMSNorm (full-row + head-wise) qualification campaign.

Generates fixtures, runs the strict Metal kernels under MTL_DEBUG_LAYER=1
against the incumbent binary64 L->R CPU reference (portable + NEON), writes
raw logs/results and a structured summary under experiments/r003f4c3-.../evidence.

Also reproduces the R003.F.4B / R003.F.4C production RMSNorm FTZ counterexamples
against the archived pre-fix shaders for before/after evidence.
"""
from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EV = EXP / "evidence"
ASG = ROOT / "build/tmp/r003f4c3"
TOOL = EXP / "tools/rmsnorm_fixture_tool.py"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
SHADER_FIXED = EXP / "metal/kernels.metal"
SHADER_R4B = ROOT / "experiments/r003f4b-metal-residual-rmsnorm/metal/kernels.metal"
SHADER_R4C2 = ROOT / "experiments/r003f4c2-metal-deltanet-qualification/metal/kernels.metal"


def run(cmd: list[str], log_path: Path | None = None, timeout: float = 300.0) -> tuple[int, str]:
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                          timeout=timeout, check=False)
    out = proc.stdout + ("\n--- STDERR ---\n" + proc.stderr if proc.stderr else "")
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(out)
    return proc.returncode, out


def parse_summary(out: str) -> dict:
    res = {}
    for line in out.splitlines():
        if line.startswith("SUMMARY "):
            for tok in line[len("SUMMARY "):].split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    if k == "pipeline":
                        res[k] = v
                    else:
                        try:
                            res[k] = int(v)
                        except ValueError:
                            res[k] = v
        if line.startswith("LIVE "):
            for tok in line[len("LIVE "):].split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    try:
                        res[k] = int(v)
                    except ValueError:
                        res[k] = v
    return res


def main() -> int:
    EV.mkdir(parents=True, exist_ok=True)
    qual_dir = ASG / "rmsnorm-qual"
    log_dir = qual_dir / "logs"
    qual_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    cases = []
    # (name, kind, rows, cols, seed, extra-gen-args)
    head_cases = [
        ("head_random_27b_b1", "random", 48, 128, 201, []),
        ("head_random_08b_b1", "random", 16, 128, 202, []),
        ("head_random_27b_b32", "random", 1536, 128, 203, []),
        ("head_random_08b_b32", "random", 512, 128, 204, []),
        ("head_irregular_1", "random", 1, 128, 205, []),
        ("head_irregular_3", "random", 3, 128, 206, []),
        ("head_irregular_17", "random", 17, 128, 207, []),
        ("head_irregular_127", "random", 127, 128, 208, []),
        ("head_edge_48", "edge", 48, 128, 209, []),
        ("head_edge_1536", "edge", 1536, 128, 210, []),
        ("head_wide_48", "adversarial_wide", 48, 128, 211, []),
        ("head_wide_1536", "adversarial_wide", 1536, 128, 212, []),
        ("head_ftz_256", "ftz_boundary", 256, 128, 214, []),
        ("head_nan_48", "nan_payload", 48, 128, 215, []),
        ("head_nan_16", "nan_payload", 16, 128, 216, []),
        ("head_round_48", "rounding_boundary", 48, 128, 217, []),
        ("head_round_512", "rounding_boundary", 512, 128, 218, []),
        ("head_sqftz_256", "square_ftz", 256, 128, 219, []),
        ("head_eps0_48", "random", 48, 128, 220, ["--eps-bits", "0"]),
        ("head_eps_tiny_48", "random", 48, 128, 221, ["--eps-bits", str(struct.unpack("<Q", struct.pack("<d", struct.unpack("<f", struct.pack("<I", 1))[0]))[0])]),
        ("head_eps_large_48", "random", 48, 128, 222, ["--eps-bits", str(struct.unpack("<Q", struct.pack("<d", struct.unpack("<f", struct.pack("<I", 0x70000000))[0]))[0])]),
        ("head_eps_nan_48", "random", 48, 128, 223, ["--eps-bits", "9221120237041090561"]),
    ]
    full_cases = [
        ("full_random_27b_b1", "random", 1, 5120, 301, []),
        ("full_random_27b_b7", "random", 7, 5120, 302, []),
        ("full_random_27b_b32", "random", 32, 5120, 303, []),
        ("full_random_08b_b1", "random", 1, 1024, 304, []),
        ("full_random_08b_b32", "random", 32, 1024, 305, []),
        ("full_edge_8x5120", "edge", 8, 5120, 306, []),
        ("full_edge_16x1024", "edge", 16, 1024, 307, []),
        ("full_wide_32x5120", "adversarial_wide", 32, 5120, 308, []),
        ("full_wide_32x1024", "adversarial_wide", 32, 1024, 309, []),
        ("full_ftz_32x5120", "ftz_boundary", 32, 5120, 310, []),
        ("full_nan_8x5120", "nan_payload", 8, 5120, 311, []),
        ("full_nan_16x1024", "nan_payload", 16, 1024, 312, []),
        ("full_round_32x5120", "rounding_boundary", 32, 5120, 313, []),
        ("full_sqftz_32x5120", "square_ftz", 32, 5120, 314, []),
        ("full_eps0_8x5120", "random", 8, 5120, 315, ["--eps-bits", "0"]),
        ("full_eps_large_8x5120", "random", 8, 5120, 316, ["--eps-bits", str(struct.unpack("<Q", struct.pack("<d", struct.unpack("<f", struct.pack("<I", 0x70000000))[0]))[0])]),
        ("full_eps_nan_8x5120", "random", 8, 5120, 317, ["--eps-bits", "9221120237041090561"]),
    ]

    all_ok = True
    records = []

    def add_case(name, kind, rows, cols, seed, extra, pipeline):
        nonlocal all_ok
        fx = qual_dir / f"{name}.bin"
        rc, out = run([sys.executable, str(TOOL), "gen", "--kind", kind, "--rows", str(rows),
                       "--cols", str(cols), "--seed", str(seed), "--out", str(fx)] + extra,
                      log_path=log_dir / f"{name}.gen.log")
        if rc != 0:
            all_ok = False
            records.append({"name": name, "pipeline": pipeline, "error": "gen failed", "rc": rc})
            return
        rc, out = run([sys.executable, str(TOOL), "run", "--fixture", str(fx),
                       "--pipeline", pipeline, "--shader", str(SHADER_FIXED),
                       "--debug-layer", "--log", str(log_dir / f"{name}.run.log"),
                       "--json", str(qual_dir / f"{name}.json")],
                      log_path=log_dir / f"{name}.driver.log", timeout=600.0)
        summ = parse_summary((log_dir / f"{name}.run.log").read_text()) if (log_dir / f"{name}.run.log").exists() else {}
        # Incumbent native CPU reference = rms-norm-f32-forth-neon.  GPU must
        # match it bit-for-bit on every case (including NaN payloads).  The
        # portable Gforth rms-norm-f32 differs from the native NEON incumbent
        # only in NaN payload propagation (recorded as cpu_neon diffs); for
        # non-NaN cases cpu_neon==0 and gpu_cpu must also be 0.
        native_exact = (summ.get("diffs_gpu_neon") == 0)
        portable_ok = (summ.get("diffs_cpu_neon", 1) != 0) or (summ.get("diffs_gpu_cpu") == 0)
        ok = (rc == 0 and native_exact and portable_ok and summ.get("live_bufs") == 0
              and summ.get("live_grps") == 0 and summ.get("depth") == 0 and summ.get("fdepth") == 0)
        all_ok = all_ok and ok
        rec = {"name": name, "pipeline": pipeline, "kind": kind, "rows": rows, "cols": cols,
               "seed": seed, "ok": bool(ok), "rc": rc,
               "incumbent_native": "rms-norm-f32-forth-neon", **summ}
        records.append(rec)
        print(f"[{pipeline:24s}] {name:26s} ok={ok} gpu_neon={summ.get('diffs_gpu_neon')} "
              f"gpu_cpu={summ.get('diffs_gpu_cpu')} live_bufs={summ.get('live_bufs')} "
              f"depth={summ.get('depth')}", flush=True)

    for (name, kind, rows, cols, seed, extra) in head_cases:
        add_case(name, kind, rows, cols, seed, extra, "rmsnorm_head_f32_exact")
    for (name, kind, rows, cols, seed, extra) in full_cases:
        add_case(name, kind, rows, cols, seed, extra, "rmsnorm_f32_exact")

    # Repeatability: run one head fixture and one full fixture twice and compare results
    repeat_results = {}
    for nm, pipe in [("head_random_27b_b32", "rmsnorm_head_f32_exact"),
                     ("full_random_27b_b7", "rmsnorm_f32_exact")]:
        res1 = qual_dir / f"{nm}.bin"
        fx = qual_dir / f"{nm}.bin.fixture"
        # fixture file is named <name>.bin; results default would overwrite name;
        # just re-run the same fixture into distinct results files.
        r1 = qual_dir / f"{nm}.res1.bin"
        r2 = qual_dir / f"{nm}.res2.bin"
        for r in (r1, r2):
            rc, _ = run([sys.executable, str(TOOL), "run", "--fixture", str(res1),
                         "--pipeline", pipe, "--shader", str(SHADER_FIXED),
                         "--results", str(r), "--debug-layer"],
                        log_path=log_dir / f"{nm}.{r.stem}.log")
            repeat_results[f"{nm}:{r.stem}:rc"] = rc
        same = r1.read_bytes() == r2.read_bytes() if r1.exists() and r2.exists() else False
        repeat_results[f"{nm}:repeat_bit_identical"] = bool(same)
        all_ok = all_ok and bool(same)

    # Before/after production counterexamples against archived pre-fix shaders.
    befores = []
    for label, shader, pipe, fx in [
        ("ftz_min_full_r4b_archived", SHADER_R4B, "rmsnorm_f32_exact", qual_dir / "head_ftz_256.bin"),
    ]:
        pass
    # use the dedicated minimal fixtures generated below (copied into evidence)
    min_full = qual_dir / "ftz_min_full.bin"
    min_head = qual_dir / "ftz_min_head.bin"
    # Extract exact counterexample rows from the deterministic search fixture seed 7
    # (reproducible with rmsnorm_fixture_tool.py gen --kind ftz_boundary --rows 4096 --cols 128 --seed 7).
    # Rebuild here to avoid relying on the untracked temp copy if absent.
    search_fx = qual_dir / "ftz_search_4096.bin"
    rc, _ = run([sys.executable, str(TOOL), "gen", "--kind", "ftz_boundary", "--rows", "4096",
                 "--cols", "128", "--seed", "7", "--out", str(search_fx)],
                log_path=log_dir / "ftz_search_4096.gen.log")
    full_min_rec = {"ok": False}
    head_min_rec = {"ok": False}
    if rc == 0:
        data = search_fx.read_bytes()
        rows, cols = struct.unpack_from("<II", data, 4)
        eps = struct.unpack_from("<Q", data, 16)[0]
        w = list(struct.unpack_from(f"<{cols}I", data, 32 + rows * cols * 4))
        row0 = list(struct.unpack_from(f"<{cols}I", data, 32))
        x = [0] * cols; x[0] = row0[0]; x[1] = row0[1]
        wm = [0] * cols; wm[0] = struct.unpack("<I", struct.pack("<f", 1.0))[0]; wm[1] = w[1]
        sys.path.insert(0, str(EXP / "tools"))
        import rmsnorm_fixture_tool as rft
        rft.write_fixture(min_full, 1, cols, x, wm, eps)
        # head counterexample row is row 279 of the same deterministic grid
        row279 = list(struct.unpack_from(f"<{cols}I", data, 32 + 279 * cols * 4))
        xh = [0] * cols; xh[0] = row279[0]; xh[1] = row279[1]
        rft.write_fixture(min_head, 1, cols, xh, wm, eps)
        shutil.copy2(min_full, EV / "ftz-counterexample-full-row0.bin")
        shutil.copy2(min_head, EV / "ftz-counterexample-head-row279.bin")

    for label, shader, pipe, fx, dest_log in [
        ("full_before_r4b", SHADER_R4B, "rmsnorm_f32_exact", min_full, EV / "ftz-counterexample-full-before.log"),
        ("full_after_r4c3", SHADER_FIXED, "rmsnorm_f32_exact", min_full, EV / "ftz-counterexample-full-after.log"),
        ("head_before_r4c2", SHADER_R4C2, "rmsnorm_head_f32_exact", min_head, EV / "ftz-counterexample-head-before.log"),
        ("head_after_r4c3", SHADER_FIXED, "rmsnorm_head_f32_exact", min_head, EV / "ftz-counterexample-head-after.log"),
    ]:
        rc, out = run([sys.executable, str(TOOL), "run", "--fixture", str(fx),
                       "--pipeline", pipe, "--shader", str(shader), "--debug-layer",
                       "--log", str(dest_log)], log_path=log_dir / f"{label}.driver.log")
        summ = parse_summary(Path(dest_log).read_text()) if Path(dest_log).exists() else {}
        rec = {"label": label, "pipeline": pipe, "rc": rc, **summ}
        befores.append(rec)
        print(f"[before/after] {label:22s} diffs={summ.get('diffs_gpu_cpu')}", flush=True)
    all_ok = all_ok and all(
        (r.get("diffs_gpu_cpu") == 0) for r in befores if "after" in r["label"])
    all_ok = all_ok and all(
        (r.get("diffs_gpu_cpu", 0) > 0) for r in befores if "before" in r["label"])

    summary = {
        "all_pass": bool(all_ok),
        "cases": records,
        "repeatability": repeat_results,
        "counterexamples": befores,
        "pre_fix_defects": {
            "full_rmsnorm": "1 ulp difference at row/col 1 (he=25, p~2^-102): DAZ/FTZ flushed both "
                            "the dd_mul_f32 FMA residual and t.lo*w; guard's relative-only err was "
                            "itself subnormal; Stage 1 certified the wrong rounding.",
            "head_rmsnorm": "1 ulp difference at row/col 1 (he=26) on the R003.F.4C kernel: same "
                            "guard defect class.",
        },
        "post_fix_domain": {
            "stage1_pass1_x_biased_exp": [88, 174],
            "stage1_ve_biased_exp": [48, 214],
            "stage1_result_he": [27, 252],
            "guard_floor": "2^-112 added to fabs(r.hi)*delta_dd",
            "fallback": "Stage 2 (parallel exact positive-only Sd) / Stage 3 (exact L->R binary64 Sd)",
        },
    }
    (EV / "rmsnorm-qualification.json").write_text(json.dumps(summary, indent=2) + "\n")

    # Archive selected structured/raw logs for the qualification matrix (keep evidence bounded).
    (EV / "rmsnorm-qualification.log").write_text(
        "\n".join(
            f"[{r.get('pipeline','')}] {r.get('name','')} ok={r.get('ok')} "
            f"rows={r.get('rows')} cols={r.get('cols')} diffs={r.get('diffs_gpu_cpu')} "
            f"live_bufs={r.get('live_bufs')} live_grps={r.get('live_grps')} "
            f"depth={r.get('depth')} fdepth={r.get('fdepth')}"
            for r in records
        ) + "\n")
    # copy compact per-case result JSONs (no huge fixtures)
    ev_cases = EV / "rmsnorm-cases"
    ev_cases.mkdir(exist_ok=True)
    for p in sorted(qual_dir.glob("*.json")):
        shutil.copy2(p, ev_cases / p.name)
    # copy raw per-case runner logs (required primary evidence)
    ev_logs = EV / "rmsnorm-logs"
    ev_logs.mkdir(exist_ok=True)
    for p in sorted(log_dir.glob("*.run.log")):
        shutil.copy2(p, ev_logs / p.name)

    print(f"RMSNORM_QUALIFICATION all_pass={all_ok} cases={len(records)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
