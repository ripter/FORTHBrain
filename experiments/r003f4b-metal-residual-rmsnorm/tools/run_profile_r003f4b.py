#!/usr/bin/env python3
"""R003.F.4B Milestone 6 — Production-path eff_b=32 profiling across graph=0, 1, 2."""
from __future__ import annotations
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVID = EXP / "evidence"
TMP = ROOT / "build/tmp/r003f4b"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL_27B = str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf")
MODEL_08B = str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf")


def parse_kv(line: str) -> dict:
    out = {}
    for tok in line.strip().split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            try:
                out[k] = int(v)
            except ValueError:
                out[k] = v
    return out


def net_decode16(rows: dict) -> dict:
    d = rows["p16_plus_d16"]
    p0 = rows["p16_only"]
    keys = [
        "wall_us", "c_cmds", "c_disp", "c_bar", "c_enc_us", "c_com_us",
        "c_wait_us", "c_gpu_us", "c_drv_us", "c_qdelay_us", "c_postw_us",
        "c_ovl_cpu_us", "c_use_wait_us", "c_true_sync_us", "c_idle_gap_us",
        "c_ul_us", "c_ul_b", "c_dl_us", "c_dl_b", "cmd_bufs", "sync_waits",
        "dispatches", "gx_chains", "gx_saved", "gx_barriers",
        "q35_norm_us", "q35_proj_us", "q35_rope_us", "q35_attn_us",
        "q35_gate_us", "q35_ffn_us", "q35_kv_us", "q35_elem_us",
        "q35r_norm_us", "q35r_proj_us", "q35r_conv_us", "q35r_gate_us",
        "q35r_delta_us", "q35r_onorm_us", "q35r_outp_us", "q35r_ffn_us",
        "q35r_state_us", "q35r_elem_us",
    ]
    net = {k: d.get(k, 0) - p0.get(k, 0) for k in keys}
    net["steps"] = 16
    net["waits_per_tok"] = round(net["sync_waits"] / 16.0, 2)
    net["cmds_per_tok"] = round(net["c_cmds"] / 16.0, 2)
    net["disp_per_tok"] = round(net["c_disp"] / 16.0, 2)
    net["bar_per_tok"] = round(net["c_bar"] / 16.0, 2)
    net["gx_arena_b"] = d.get("gx_arena_b", 0)
    return net


def main() -> int:
    TMP.mkdir(parents=True, exist_ok=True)
    EVID.mkdir(parents=True, exist_ok=True)
    wl = json.loads((ROOT / "experiments/r003e-metal-qwen27b/evidence/workloads.json").read_text())
    card_ids = wl["workloads"]["card185"]["token_ids"]
    pfile = TMP / "card185.ids"
    pfile.write_text(" ".join(str(x) for x in card_ids) + "\n")

    env_base = os.environ.copy()
    env_base.update({
        "TMPDIR": str(TMP),
        "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
    })

    # 1. Verify profiler invariance on 27B under graph=2
    print("=== Profiler invariance check (27B graph=2 eff_b=32) ===", flush=True)
    pv = subprocess.run(
        [GFORTH, str(EXP / "forth/profile-verify-r003f4b.fs")],
        cwd=ROOT, env={**env_base, "PV_MODEL": MODEL_27B},
        capture_output=True, text=True, timeout=300,
    )
    (EVID / "profile-verify-27b.log").write_text(pv.stdout + "\n--- STDERR ---\n" + pv.stderr)
    if pv.returncode != 0 or "PROF_VERIFY_PASS" not in pv.stdout:
        print("PROF_VERIFY FAILED:\n", pv.stdout[-800:], pv.stderr[-800:])
        return 1
    pv_line = next(ln[ln.index("PROF_VERIFY_PASS"):] for ln in pv.stdout.splitlines() if "PROF_VERIFY_PASS" in ln)
    print(" ", pv_line, flush=True)

    # 2. Profile 27B (auto & strict) across graph=0, 1, 2 and 0.8B (auto) across graph=0, 1, 2
    configs = [
        ("27b", MODEL_27B, "10", "auto", "0"),
        ("27b", MODEL_27B, "10", "auto", "1"),
        ("27b", MODEL_27B, "10", "auto", "2"),
        ("27b", MODEL_27B, "10", "strict", "0"),
        ("27b", MODEL_27B, "10", "strict", "1"),
        ("27b", MODEL_27B, "10", "strict", "2"),
        ("08b", MODEL_08B, "8", "auto", "0"),
        ("08b", MODEL_08B, "8", "auto", "1"),
        ("08b", MODEL_08B, "8", "auto", "2"),
    ]
    results = {"verify": parse_kv(pv_line), "profiles": {}}
    for mtag, mpath, nw, bf16, gmode in configs:
        key = f"{mtag}_{bf16}_g{gmode}"
        print(f"=== Profile {key} (eff_b=32) ===", flush=True)
        csv_path = TMP / f"trace-{key}.csv"
        env = {
            **env_base,
            "PF_MODEL": mpath,
            "PF_WORKERS": nw,
            "PF_PROMPT_FILE": str(pfile),
            "PF_BF16": bf16,
            "PF_GRP": "1",
            "PF_BATCH": "32",
            "PF_GRAPH": gmode,
            "PF_SUITE": "baseline",
            "PF_CSV": str(csv_path),
        }
        p = subprocess.run(
            [GFORTH, str(EXP / "forth/profile-r003f4b.fs")],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=600,
        )
        log = p.stdout + "\n--- STDERR ---\n" + p.stderr
        (EVID / f"profile-{key}.log").write_text(log)
        if p.returncode != 0:
            print(f"FAILED {key}:\n{log[-1000:]}")
            return 1
        rows = {}
        for ln in p.stdout.splitlines():
            if ln.startswith("PROF "):
                kv = parse_kv(ln[5:])
                rows[kv["label"]] = kv
        d16 = net_decode16(rows)
        results["profiles"][key] = {"raw": rows, "decode16_net": d16}
        pf = rows["prefill_prompt"]
        print(
            f"  prefill(166t) wall={pf['wall_us']/1e3:.1f}ms waits={pf['sync_waits']} "
            f"gpu={pf['c_gpu_us']/1e3:.1f}ms sync={pf['c_true_sync_us']/1e3:.1f}ms "
            f"ul={pf['c_ul_b']/1e6:.2f}MB dl={pf['c_dl_b']/1e6:.2f}MB | "
            f"d16_net wall={d16['wall_us']/1e3:.1f}ms waits/tok={d16['waits_per_tok']} "
            f"disp/tok={d16['disp_per_tok']} bar/tok={d16['bar_per_tok']} "
            f"gpu={d16['c_gpu_us']/1e3:.1f}ms sync={d16['c_true_sync_us']/1e3:.1f}ms "
            f"ul={d16['c_ul_b']/1e6:.2f}MB dl={d16['c_dl_b']/1e6:.2f}MB arena={pf.get('gx_arena_b',0)/1e6:.2f}MB",
            flush=True,
        )

    (EVID / "profile-r003f4b.json").write_text(json.dumps(results, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
