#!/usr/bin/env python3
"""Run R003.F.4B Milestone 5 multi-tap activation observation & intervention on 0.8B and 27B."""
from __future__ import annotations
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
SCRIPT = EXP / "forth" / "act-intervention-r003f4b.fs"
EV = EXP / "evidence"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))

CASES = [
    ("08b", "/Users/chrisrichards/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf", "8", "5"),
    ("27b", "/Users/chrisrichards/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf", "10", "9"),
]


def parse_kv(line: str) -> dict:
    out = {}
    for m in re.finditer(r"(\w+)=([^\s]+)", line):
        k, v = m.group(1), m.group(2)
        if re.fullmatch(r"-?\d+", v):
            out[k] = int(v)
        else:
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    return out


def main() -> int:
    EV.mkdir(parents=True, exist_ok=True)
    results = {}
    log_parts = []
    all_pass = True

    for tag, model, workers, blk in CASES:
        env = os.environ.copy()
        env["XDG_CACHE_HOME"] = str(ROOT / "build" / "cache")
        env["FORTHBRAIN_LIBDIR"] = str(ROOT / "build")
        env["AI_MODEL"] = model
        env["AI_WORKERS"] = workers
        env["AI_BLK"] = blk
        proc = subprocess.run(
            [GFORTH, str(SCRIPT)],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        log_parts.append(f"=== {tag} rc={proc.returncode} ===\n{proc.stdout}\n{proc.stderr}")
        if proc.returncode != 0:
            print(f"[{tag}] FAILED rc={proc.returncode}\n{proc.stdout[-1200:]}\n{proc.stderr[-1200:]}")
            all_pass = False
            continue

        lines = proc.stdout.splitlines()
        base = parse_kv(next((ln for ln in lines if ln.startswith("BASELINE ")), ""))
        hooks = parse_kv(next((ln for ln in lines if ln.startswith("HOOKS_SIG ")), ""))
        closed = parse_kv(next((ln for ln in lines if ln.startswith("LIVE_BUFS_CLOSED=")), ""))
        taps = [parse_kv(ln) for ln in lines if ln.startswith("TAP ")]

        tap_checks = {}
        for t in taps:
            name = t["name"]
            wb = t["waits_base"]
            # On 0.8B linear blk=5, ssm_out is CPU F16 (0 GPU ops before PRE_RES1)
            # and output.weight is CPU F16 (OUTPUT_NORM already syncs): +0 extra waits.
            # All active mid-GPU-chain splits insert exactly +1 targeted wait.
            expected_obs_waits = wb if (tag == "08b" and name in ("PRE_RES1", "OUTPUT_NORM")) else wb + 1
            c = {
                "waits_obs_exact": t["waits_obs"] == expected_obs_waits,
                "waits_int_exact": t["waits_int"] == expected_obs_waits,
                "waits_res_eq_base": t["waits_res"] == wb,
                "obs_diffs_zero": t["obs_diffs"] == 0,
                "obs_logit_diffs_zero": t["obs_logit_diffs"] == 0,
                "int_effect_nonzero": t["int_effect_diffs"] > 0,
                "int_vs_ref_zero": t["int_vs_ref_diffs"] == 0,
                "resume_diffs_zero": t["resume_diffs"] == 0,
            }
            t["expected_obs_waits"] = expected_obs_waits
            t["checks"] = c
            t["passed"] = all(c.values())
            tap_checks[name] = t["passed"]

        global_checks = {
            "base_vs_g0_zero": base.get("base_vs_g0_diffs") == 0,
            "all_8_taps_present": len(taps) == 8,
            "all_8_taps_pass": all(tap_checks.values()) and len(tap_checks) == 8,
            "ffn_leg_g2_vs_g0_zero": hooks.get("ffn_leg_g2_vs_g0") == 0,
            "layer_leg_g2_vs_g0_zero": hooks.get("layer_leg_g2_vs_g0") == 0,
            "sig_valid_before": hooks.get("sig_before") == 1,
            "sig_invalid_after_set": hooks.get("sig_after_set") == 0,
            "sig_invalid_after_clr": hooks.get("sig_after_clr") == 0,
            "live_bufs_closed_zero": closed.get("LIVE_BUFS_CLOSED") == 0,
            "live_grps_closed_zero": closed.get("LIVE_GRPS_CLOSED") == 0,
            "stack_balanced": closed.get("DEPTH") == 0 and closed.get("FDEPTH") == 0,
        }
        passed = all(global_checks.values())
        all_pass = all_pass and passed
        results[tag] = {
            "model": tag,
            "model_path": model,
            "baseline": base,
            "taps": taps,
            "hooks_sig": hooks,
            "closed": closed,
            "checks": global_checks,
            "passed": passed,
        }
        print(f"[{tag}] passed={passed} waits_base={base.get('waits_base')} base_diffs={base.get('base_vs_g0_diffs')} "
              f"taps={sum(tap_checks.values())}/8 hooks=({hooks.get('ffn_leg_g2_vs_g0')},{hooks.get('layer_leg_g2_vs_g0')}) "
              f"sig=({hooks.get('sig_before')}->{hooks.get('sig_after_set')}->{hooks.get('sig_after_clr')})")
        for t in taps:
            print(f"   {t['name']:11s} pass={t['passed']} waits={t['waits_base']}->{t['waits_obs']}->{t['waits_res']} "
                  f"obs_d={t['obs_diffs']} obs_ld={t['obs_logit_diffs']} eff={t['int_effect_diffs']} ref_d={t['int_vs_ref_diffs']}")

    (EV / "activation-intervention.log").write_text("\n".join(log_parts) + "\n")
    (EV / "activation-intervention.json").write_text(json.dumps({
        "all_pass": all_pass,
        "results": results,
    }, indent=2) + "\n")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
