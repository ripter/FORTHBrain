#!/usr/bin/env python3
"""Independent recomputation of the R001.1 local-accuracy ratio claims.

Reads the archived raw measurements in
experiments/r001-numerical-fidelity/r001_1_oracle/r001_1_results.json and
recomputes, for every (operation, workload, regime) comparison that has both a
FORTHBrain precision-preserving ("default") result and a pinned-GGML result
against the independent exact oracle:

  ratio = ggml_rmse / forth_default_rmse

It then checks the two published statements:

  (a) "lower local numerical error on every evaluated operation family"
  (b) "by factors from about 1.96x to 43,300x"

This verifies the arithmetic of the published factors and the coverage of the
"every family" statement against the archived data. It does not re-execute the
oracle harness, so it does not independently re-derive the underlying
measurements; that limitation is reported by the caller.

Read-only: writes nothing outside stdout.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "experiments/r001-numerical-fidelity/r001_1_oracle/r001_1_results.json"

# Sections that hold "vs exact oracle" comparisons.
ORACLE_SECTIONS = (
    "vs_exact_oracle",
    "regime_A_vs_exact_unquantized_x",
    "regime_B_vs_exact_quantized_dot",
    "regime_A_vs_exact_f32_x",
    "regime_B_vs_exact_bf16_x",
    "output_vs_exact_oracle",
    "state_vs_exact_oracle",
    "vs_exact_regime_A",
)

# FORTHBrain precision-preserving ("default") result keys.
FORTH_DEFAULT = {
    "forth_rms_norm_f32",
    "forth_scalar_fp64",
    "forth_native_fused2",
    "forth_preserve_portable",
    "forth_preserve_native_fused2",
    "forth_portable_fp64",
    "forth_native_fp64",
    "forth_default_fp64",
    "forth_silu_mul_f32_fp64",
    "forth_dot_f32_fp64",
    "forth_default_pipeline",
}

# Pinned-GGML result keys.
GGML = {
    "ggml_fused",
    "ggml_unfused",
    "ggml_unrepacked",
    "ggml_repacked_4x8",
    "ggml_mul_mat_bf16",
    "ggml_fp32",
    "ggml_rms_plus_neon_silu",
    "ggml_swiglu_neon_poly_expf",
    "ggml_vec_dot_f32_neon_fp32",
    "ggml_pipeline",
}

METRIC = "rmse"


def metric_of(entry: dict) -> float | None:
    for key in (METRIC, "normalized_l2", "max_abs"):
        value = entry.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    return None


def main() -> int:
    data = json.loads(RESULTS.read_text())
    rows = []
    for op, workloads in data["operations"].items():
        for workload, sections in workloads.items():
            if not isinstance(sections, dict):
                continue
            for section, entries in sections.items():
                if section not in ORACLE_SECTIONS or not isinstance(entries, dict):
                    continue
                forth = {k: v for k, v in entries.items() if k in FORTH_DEFAULT}
                ggml = {k: v for k, v in entries.items() if k in GGML}
                if not forth or not ggml:
                    continue
                for fkey, fval in sorted(forth.items()):
                    fmetric = metric_of(fval) if isinstance(fval, dict) else None
                    if fmetric is None:
                        continue
                    for gkey, gval in sorted(ggml.items()):
                        gmetric = metric_of(gval) if isinstance(gval, dict) else None
                        if gmetric is None:
                            continue
                        if fmetric == 0.0 and gmetric == 0.0:
                            ratio, verdict = 1.0, "tie-zero"
                        elif fmetric == 0.0:
                            ratio, verdict = float("inf"), "forth-exact"
                        else:
                            ratio = gmetric / fmetric
                            # A 1% band keeps quantization-dominated Regime-A rows
                            # (where every implementation carries the same
                            # activation-quantization error) out of the win/loss
                            # buckets while still reporting the exact ratio.
                            if abs(ratio - 1.0) <= 0.01:
                                verdict = "tie-within-1pct"
                            elif ratio > 1.0:
                                verdict = "forth-lower-error"
                            else:
                                verdict = "ggml-lower-error"
                        rows.append({
                            "operation": op,
                            "workload": workload,
                            "section": section,
                            "forth": fkey,
                            "ggml": gkey,
                            "forth_rmse": fmetric,
                            "ggml_rmse": gmetric,
                            "ratio_ggml_over_forth": ratio,
                            "verdict": verdict,
                        })

    if not rows:
        print("no comparable rows found", file=sys.stderr)
        return 2

    wins = [r for r in rows if r["verdict"] in ("forth-lower-error", "forth-exact")]
    ties = [r for r in rows if r["verdict"] in ("tie", "tie-zero", "tie-within-1pct")]
    losses = [r for r in rows if r["verdict"] == "ggml-lower-error"]
    finite = [r["ratio_ggml_over_forth"] for r in wins if r["ratio_ggml_over_forth"] != float("inf")]

    print(f"comparable rows: {len(rows)}")
    print(f"  forth lower error : {len(wins)}")
    print(f"  ties              : {len(ties)}")
    print(f"  ggml lower error  : {len(losses)}")
    if finite:
        print(f"  win ratio min     : {min(finite):.4f}x")
        print(f"  win ratio max     : {max(finite):.4f}x")

    print("\nper-row detail (rmse; ratio = ggml/forth):")
    for r in rows:
        ratio = r["ratio_ggml_over_forth"]
        shown = "inf" if ratio == float("inf") else f"{ratio:.4f}x"
        print(f"  {r['verdict']:<19} {r['operation']:<22} {r['workload']:<42} "
              f"{r['section']:<32} forth={r['forth']:<28} ggml={r['ggml']:<28} "
              f"f={r['forth_rmse']:.6g} g={r['ggml_rmse']:.6g} ratio={shown}")

    print("\nties:")
    for r in ties:
        print(f"  {r['operation']} / {r['workload']} / {r['section']} "
              f"({r['forth']} vs {r['ggml']}, rmse {r['forth_rmse']:.6g})")

    print("\nlosses (ggml closer to the exact oracle):")
    for r in losses:
        print(f"  {r['operation']} / {r['workload']} / {r['section']} "
              f"({r['forth']} vs {r['ggml']}): forth={r['forth_rmse']:.6g} "
              f"ggml={r['ggml_rmse']:.6g} ratio={r['ratio_ggml_over_forth']:.4f}x")

    # Published statement checks.
    claim_min, claim_max = 1.96, 43300.0
    print("\npublished-claim checks:")
    print(f"  (a) 'lower error on every evaluated family': "
          f"{'HOLDS' if not losses else 'DOES NOT HOLD'} "
          f"({len(losses)} losses, {len(ties)} ties out of {len(rows)} comparisons)")
    if finite:
        below = [r for r in wins if r["ratio_ggml_over_forth"] < claim_min * 0.98]
        above = [r for r in wins if r["ratio_ggml_over_forth"] > claim_max * 1.02]
        print(f"  (b) 'factors from about {claim_min}x to {claim_max:,.0f}x': "
              f"observed win range {min(finite):.2f}x..{max(finite):.2f}x")
        print(f"      wins below the published minimum: {len(below)}")
        for r in below:
            print(f"        {r['operation']} / {r['workload']} / {r['section']} "
                  f"({r['forth']} vs {r['ggml']}) = {r['ratio_ggml_over_forth']:.4f}x")
        print(f"      wins above the published maximum: {len(above)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
