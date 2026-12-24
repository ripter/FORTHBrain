#!/usr/bin/env python3
"""R003.G.2D — generate the production Metal backend and graph=4 modules from
the archived R003.G.2C modules with the strict recurrent gating/decay/sigmoid
selector `opt`/`inc` integration. Archived sources are read-only; generated
files are checked in under this experiment and `--check` verifies freshness.

Selector: FORTHBRAIN_METAL_REC_KERNEL = inc | opt  (default opt; opt falls back
to the exact kernels if an opt pipeline is unavailable).
  inc : exact strict kernels (`ssm_gate_decay_f32_exact`,
        `ssm_sigmoid_f32_exact`, `ssm_decay_from_g_exact`; corrected
        contract implementation with bit-exact libm exp/log ports).
  opt : certified fast-path gate/decay (`ssm_gate_decay_f32_opt`) and
        optimized sigmoid (`ssm_sigmoid_f32_opt`) with exact fallback; device
        counters reported per request.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "experiments/r003g2d-metal-recurrent-gating-optimization"
BASE_BACKEND = ROOT / "experiments/r003g2c-metal-bf16-projection-optimization/forth/metal-backend-bf16opt.fs"
BASE_G4 = ROOT / "experiments/r003g2c-metal-bf16-projection-optimization/forth/metal-full-attention-bf16opt.fs"
OUT_BACKEND = EXP / "forth/metal-backend-recgating.fs"
OUT_G4 = EXP / "forth/metal-full-attention-recgating.fs"
SHADER_REL = "experiments/r003g2d-metal-recurrent-gating-optimization/metal/kernels.metal"
OLD_SHADER_REL = "experiments/r003g2c-metal-bf16-projection-optimization/metal/kernels.metal"
DEFAULT_REC = "MT-RECK-OPT"


def rep(s: str, old: str, new: str, label: str, count: int = 1) -> str:
    c = s.count(old)
    if c != count:
        raise RuntimeError(f"{label}: anchor count {c} != {count}")
    return s.replace(old, new, count)


def build_backend() -> str:
    s = BASE_BACKEND.read_text()
    s = ("\\ R003.G.2D generated production Metal backend module; do not edit by hand.\n"
         "\\ Regenerate with experiments/r003g2d-metal-recurrent-gating-optimization/tools/assemble_production.py\n" + s)

    s = rep(s, "2 constant MT-BF16K-A7ALL\n",
            "2 constant MT-BF16K-A7ALL\n"
            "\n\\ Recurrent gating/decay/sigmoid kernel selectors (R003.G.2D)\n"
            "0 constant MT-RECK-INC\n"
            "1 constant MT-RECK-OPT\n", "rec constants")

    s = rep(s, "0 Value mt-pipe-ssm-gate\n",
            "0 Value mt-pipe-ssm-gate\n"
            "0 Value mt-pipe-ssm-gate-opt\n"
            "0 Value mt-pipe-ssm-sigmoid-opt\n", "opt pipeline values")

    s = rep(s, "0 Value mt-entry-ssm-gate-z\n",
            "0 Value mt-entry-ssm-gate-z\n"
            "0 Value mt-entry-ssm-gate-opt-z\n"
            "0 Value mt-entry-ssm-sigmoid-opt-z\n", "opt entry values")

    s = rep(s, "Variable mt-bf16-kernel-id MT-BF16K-A7 mt-bf16-kernel-id !\n",
            "Variable mt-bf16-kernel-id MT-BF16K-A7 mt-bf16-kernel-id !\n"
            f"Variable mt-rec-kernel-id {DEFAULT_REC} mt-rec-kernel-id !\n"
            "0 Value mt-rec-stats\n"
            "Variable mt-rec-gate-total 0 mt-rec-gate-total !\n"
            "Variable mt-rec-gate-fallback 0 mt-rec-gate-fallback !\n"
            "Variable mt-rec-gate-guard 0 mt-rec-gate-guard !\n"
            "Variable mt-rec-gate-cert 0 mt-rec-gate-cert !\n"
            "Variable mt-rec-sig-total 0 mt-rec-sig-total !\n"
            "Variable mt-rec-sig-fallback 0 mt-rec-sig-fallback !\n"
            "Variable mt-base-rec-gate-total 0 mt-base-rec-gate-total !\n"
            "Variable mt-base-rec-gate-fallback 0 mt-base-rec-gate-fallback !\n"
            "Variable mt-base-rec-gate-guard 0 mt-base-rec-gate-guard !\n"
            "Variable mt-base-rec-gate-cert 0 mt-base-rec-gate-cert !\n"
            "Variable mt-base-rec-sig-total 0 mt-base-rec-sig-total !\n"
            "Variable mt-base-rec-sig-fallback 0 mt-base-rec-sig-fallback !\n"
            "Variable mt-req-rec-gate-total 0 mt-req-rec-gate-total !\n"
            "Variable mt-req-rec-gate-fallback 0 mt-req-rec-gate-fallback !\n"
            "Variable mt-req-rec-gate-guard 0 mt-req-rec-gate-guard !\n"
            "Variable mt-req-rec-gate-cert 0 mt-req-rec-gate-cert !\n"
            "Variable mt-req-rec-sig-total 0 mt-req-rec-sig-total !\n"
            "Variable mt-req-rec-sig-fallback 0 mt-req-rec-sig-fallback !\n"
            "Variable mt-rec-gate-opt-calls 0 mt-rec-gate-opt-calls !\n"
            "Variable mt-rec-gate-host-fallbacks 0 mt-rec-gate-host-fallbacks !\n"
            "Variable mt-rec-sig-opt-calls 0 mt-rec-sig-opt-calls !\n"
            "Variable mt-rec-sig-host-fallbacks 0 mt-rec-sig-host-fallbacks !\n", "rec variables")

    s = rep(s, "Variable mt-bf16-l3-total 0 mt-bf16-l3-total !\n"
               "Variable mt-base-bf16-l2-rows 0 mt-base-bf16-l2-rows !\n"
               "Variable mt-base-bf16-l3-rows 0 mt-base-bf16-l3-rows !\n"
               "Variable mt-req-bf16-l2-rows 0 mt-req-bf16-l2-rows !\n"
               "Variable mt-req-bf16-l3-rows 0 mt-req-bf16-l3-rows !\n",
            "Variable mt-bf16-l3-total 0 mt-bf16-l3-total !\n"
            "Variable mt-base-bf16-l2-rows 0 mt-base-bf16-l2-rows !\n"
            "Variable mt-base-bf16-l3-rows 0 mt-base-bf16-l3-rows !\n"
            "Variable mt-req-bf16-l2-rows 0 mt-req-bf16-l2-rows !\n"
            "Variable mt-req-bf16-l3-rows 0 mt-req-bf16-l3-rows !\n", "noop")

    # Device stats refresh after bf16 stats helper.
    s = rep(s, ": mt-bf16-stats-refresh ( -- )\n"
               "  mt-bf16-stats-read mt-bf16-l3-total ! mt-bf16-l2-total ! ;\n",
            ": mt-bf16-stats-refresh ( -- )\n"
            "  mt-bf16-stats-read mt-bf16-l3-total ! mt-bf16-l2-total ! ;\n"
            "\n\\ R003.G.2D recurrent gate/decay + sigmoid device counters.\n"
            "\\ Layout (u32): [0..3] gate total/fallback/guard/cert,\n"
            "\\                [4..5] sigmoid total/fallback.\n"
            ": mt-rec-stats-refresh ( -- )\n"
            "  mt-rec-stats 0= if exit then\n"
            "  gx-default-ctx ?dup if dup GX-OFF-STATE + @ GX-IDLE = 0= if gx-sync else drop then then\n"
            "  mt-rec-stats fbm-buffer-contents { p }\n"
            "  p l@ $ffffffff and mt-rec-gate-total !\n"
            "  p 4 + l@ $ffffffff and mt-rec-gate-fallback !\n"
            "  p 8 + l@ $ffffffff and mt-rec-gate-guard !\n"
            "  p 12 + l@ $ffffffff and mt-rec-gate-cert !\n"
            "  p 16 + l@ $ffffffff and mt-rec-sig-total !\n"
            "  p 20 + l@ $ffffffff and mt-rec-sig-fallback ! ;\n", "rec stats functions")

    # Env parsing.
    s = rep(s, '  s" FORTHBRAIN_METAL_BF16_KERNEL" getenv dup 0= if 2drop else\n'
               '    2dup s" inc"   str= if 2drop MT-BF16K-INC   mt-bf16-kernel-id ! else\n'
               '    2dup s" a6"    str= if 2drop MT-BF16K-INC   mt-bf16-kernel-id ! else\n'
               '    2dup s" a7"    str= if 2drop MT-BF16K-A7    mt-bf16-kernel-id ! else\n'
               '    2dup s" a7all" str= if 2drop MT-BF16K-A7ALL mt-bf16-kernel-id ! else\n'
               '    2drop then then then then\n'
               '  then\n',
            '  s" FORTHBRAIN_METAL_BF16_KERNEL" getenv dup 0= if 2drop else\n'
            '    2dup s" inc"   str= if 2drop MT-BF16K-INC   mt-bf16-kernel-id ! else\n'
            '    2dup s" a6"    str= if 2drop MT-BF16K-INC   mt-bf16-kernel-id ! else\n'
            '    2dup s" a7"    str= if 2drop MT-BF16K-A7    mt-bf16-kernel-id ! else\n'
            '    2dup s" a7all" str= if 2drop MT-BF16K-A7ALL mt-bf16-kernel-id ! else\n'
            '    2drop then then then then\n'
            '  then\n'
            '  s" FORTHBRAIN_METAL_REC_KERNEL" getenv dup 0= if 2drop else\n'
            '    2dup s" inc"       str= if 2drop MT-RECK-INC mt-rec-kernel-id ! else\n'
            '    2dup s" exact"     str= if 2drop MT-RECK-INC mt-rec-kernel-id ! else\n'
            '    2dup s" opt"       str= if 2drop MT-RECK-OPT mt-rec-kernel-id ! else\n'
            '    2dup s" optimized" str= if 2drop MT-RECK-OPT mt-rec-kernel-id ! else\n'
            '    2drop then then then then\n'
            '  then\n', "rec env")

    s = rep(s, ": metal-bf16-kernel$ ( -- a u )\n"
               "  mt-bf16-kernel-id @\n"
               "  dup MT-BF16K-INC   = if drop s\" inc\"   exit then\n"
               "  dup MT-BF16K-A7    = if drop s\" a7\"    exit then\n"
               "  MT-BF16K-A7ALL     = if      s\" a7all\" exit then\n"
               "  s\" unknown\" ;\n",
            ": metal-bf16-kernel$ ( -- a u )\n"
            "  mt-bf16-kernel-id @\n"
            "  dup MT-BF16K-INC   = if drop s\" inc\"   exit then\n"
            "  dup MT-BF16K-A7    = if drop s\" a7\"    exit then\n"
            "  MT-BF16K-A7ALL     = if      s\" a7all\" exit then\n"
            "  s\" unknown\" ;\n"
            "\n: metal-rec-kernel$ ( -- a u )\n"
            "  mt-rec-kernel-id @ MT-RECK-INC = if s\" inc\" exit then\n"
            "  s\" opt\" ;\n", "rec kernel label")

    s = rep(s, "  mt-bf16-kernel-id @ mt-hash-step\n  mt-pipe-bf16-a7 mt-hash-step\n",
            "  mt-bf16-kernel-id @ mt-hash-step\n  mt-pipe-bf16-a7 mt-hash-step\n"
            "  mt-rec-kernel-id @ mt-hash-step\n"
            "  mt-pipe-ssm-gate-opt mt-hash-step\n"
            "  mt-pipe-ssm-sigmoid-opt mt-hash-step\n", "exec-id rec")

    s = rep(s, "  0 mt-req-bf16-gemm-calls ! 0 mt-req-bf16-cpu-calls ! 0 mt-req-bf16-exec-us !\n",
            "  0 mt-req-bf16-gemm-calls ! 0 mt-req-bf16-cpu-calls ! 0 mt-req-bf16-exec-us !\n"
            "  0 mt-req-rec-gate-total ! 0 mt-req-rec-gate-fallback !\n"
            "  0 mt-req-rec-gate-guard ! 0 mt-req-rec-gate-cert !\n"
            "  0 mt-req-rec-sig-total ! 0 mt-req-rec-sig-fallback !\n", "req clear rec")

    s = rep(s, ": mt-req-begin ( -- )\n  mt-req-clear\n  mt-bf16-stats-refresh\n"
               "  mt-bf16-l2-total @ mt-base-bf16-l2-rows !\n"
               "  mt-bf16-l3-total @ mt-base-bf16-l3-rows !\n",
            ": mt-req-begin ( -- )\n  mt-req-clear\n  mt-bf16-stats-refresh\n"
            "  mt-bf16-l2-total @ mt-base-bf16-l2-rows !\n"
            "  mt-bf16-l3-total @ mt-base-bf16-l3-rows !\n"
            "  mt-rec-stats-refresh\n"
            "  mt-rec-gate-total @ mt-base-rec-gate-total !\n"
            "  mt-rec-gate-fallback @ mt-base-rec-gate-fallback !\n"
            "  mt-rec-gate-guard @ mt-base-rec-gate-guard !\n"
            "  mt-rec-gate-cert @ mt-base-rec-gate-cert !\n"
            "  mt-rec-sig-total @ mt-base-rec-sig-total !\n"
            "  mt-rec-sig-fallback @ mt-base-rec-sig-fallback !\n", "req begin rec")

    s = rep(s, "  mt-bf16-stats-refresh\n"
               "  mt-bf16-l2-total @ mt-base-bf16-l2-rows @ - 0 max mt-req-bf16-l2-rows !\n"
               "  mt-bf16-l3-total @ mt-base-bf16-l3-rows @ - 0 max mt-req-bf16-l3-rows ! ;\n",
            "  mt-bf16-stats-refresh\n"
            "  mt-bf16-l2-total @ mt-base-bf16-l2-rows @ - 0 max mt-req-bf16-l2-rows !\n"
            "  mt-bf16-l3-total @ mt-base-bf16-l3-rows @ - 0 max mt-req-bf16-l3-rows !\n"
            "  mt-rec-stats-refresh\n"
            "  mt-rec-gate-total @ mt-base-rec-gate-total @ - 0 max mt-req-rec-gate-total !\n"
            "  mt-rec-gate-fallback @ mt-base-rec-gate-fallback @ - 0 max mt-req-rec-gate-fallback !\n"
            "  mt-rec-gate-guard @ mt-base-rec-gate-guard @ - 0 max mt-req-rec-gate-guard !\n"
            "  mt-rec-gate-cert @ mt-base-rec-gate-cert @ - 0 max mt-req-rec-gate-cert !\n"
            "  mt-rec-sig-total @ mt-base-rec-sig-total @ - 0 max mt-req-rec-sig-total !\n"
            "  mt-rec-sig-fallback @ mt-base-rec-sig-fallback @ - 0 max mt-req-rec-sig-fallback ! ;\n", "req end rec")

    s = rep(s, "  mt-pipe-ssm-sigmoid mt-release    0 to mt-pipe-ssm-sigmoid\n"
               "  mt-pipe-ssm-gate mt-release       0 to mt-pipe-ssm-gate\n",
            "  mt-pipe-ssm-sigmoid-opt ['] mt-release catch if drop then 0 to mt-pipe-ssm-sigmoid-opt\n"
            "  mt-pipe-ssm-gate-opt ['] mt-release catch if drop then 0 to mt-pipe-ssm-gate-opt\n"
            "  mt-rec-stats mt-release-buffer    0 to mt-rec-stats\n"
            "  mt-pipe-ssm-sigmoid mt-release    0 to mt-pipe-ssm-sigmoid\n"
            "  mt-pipe-ssm-gate mt-release       0 to mt-pipe-ssm-gate\n", "release rec")

    s = rep(s, "  mt-entry-ssm-sigmoid-z mt-free    0 to mt-entry-ssm-sigmoid-z\n"
               "  mt-entry-ssm-gate-z mt-free       0 to mt-entry-ssm-gate-z\n",
            "  mt-entry-ssm-sigmoid-opt-z mt-free 0 to mt-entry-ssm-sigmoid-opt-z\n"
            "  mt-entry-ssm-gate-opt-z mt-free   0 to mt-entry-ssm-gate-opt-z\n"
            "  mt-entry-ssm-sigmoid-z mt-free    0 to mt-entry-ssm-sigmoid-z\n"
            "  mt-entry-ssm-gate-z mt-free       0 to mt-entry-ssm-gate-z\n", "free rec entries")

    s = rep(s, "  0 mt-bf16-gpu-calls ! 0 mt-bf16-gemv-calls !\n"
               "  0 mt-bf16-gemm-calls ! 0 mt-bf16-cpu-calls ! 0 mt-bf16-exec-us !\n"
               "  0 mt-gx-chains ! 0 mt-gx-saved-waits ! 0 mt-gx-barriers ! 0 mt-gx-sync-splits !\n",
            "  0 mt-bf16-gpu-calls ! 0 mt-bf16-gemv-calls !\n"
            "  0 mt-bf16-gemm-calls ! 0 mt-bf16-cpu-calls ! 0 mt-bf16-exec-us !\n"
            "  0 mt-rec-gate-total ! 0 mt-rec-gate-fallback !\n"
            "  0 mt-rec-gate-guard ! 0 mt-rec-gate-cert !\n"
            "  0 mt-rec-sig-total ! 0 mt-rec-sig-fallback !\n"
            "  0 mt-base-rec-gate-total ! 0 mt-base-rec-gate-fallback !\n"
            "  0 mt-base-rec-gate-guard ! 0 mt-base-rec-gate-cert !\n"
            "  0 mt-base-rec-sig-total ! 0 mt-base-rec-sig-fallback !\n"
            "  0 mt-req-rec-gate-total ! 0 mt-req-rec-gate-fallback !\n"
            "  0 mt-req-rec-gate-guard ! 0 mt-req-rec-gate-cert !\n"
            "  0 mt-req-rec-sig-total ! 0 mt-req-rec-sig-fallback !\n"
            "  0 mt-rec-gate-opt-calls ! 0 mt-rec-gate-host-fallbacks !\n"
            "  0 mt-rec-sig-opt-calls ! 0 mt-rec-sig-host-fallbacks !\n"
            "  mt-rec-stats 0<> if mt-rec-stats fbm-buffer-contents 32 0 fill then\n"
            "  0 mt-gx-chains ! 0 mt-gx-saved-waits ! 0 mt-gx-barriers ! 0 mt-gx-sync-splits !\n", "stats reset rec")

    s = rep(s, '  mt-device 16 metal-buffer to mt-bf16-stats\n'
               '  mt-bf16-stats fbm-buffer-contents 16 0 fill\n'
               f'  s" {OLD_SHADER_REL}"\n',
            '  mt-device 16 metal-buffer to mt-bf16-stats\n'
            '  mt-bf16-stats fbm-buffer-contents 16 0 fill\n'
            '  mt-device 32 metal-buffer to mt-rec-stats\n'
            '  mt-rec-stats fbm-buffer-contents 32 0 fill\n'
            f'  s" {SHADER_REL}"\n', "open stats shader")

    s = rep(s, '  s" ssm_gate_decay_f32_exact"        >z to mt-entry-ssm-gate-z\n',
            '  s" ssm_gate_decay_f32_exact"        >z to mt-entry-ssm-gate-z\n'
            '  s" ssm_gate_decay_f32_opt"          >z to mt-entry-ssm-gate-opt-z\n'
            '  s" ssm_sigmoid_f32_opt"             >z to mt-entry-ssm-sigmoid-opt-z\n', "open entries opt")

    s = rep(s, "  mt-device mt-library mt-entry-ssm-gate-z    metal-pipeline to mt-pipe-ssm-gate\n",
            "  mt-device mt-library mt-entry-ssm-gate-z    metal-pipeline to mt-pipe-ssm-gate\n"
            "  mt-device mt-library mt-entry-ssm-gate-opt-z ['] metal-pipeline catch if 0 then to mt-pipe-ssm-gate-opt\n"
            "  mt-device mt-library mt-entry-ssm-sigmoid-opt-z ['] metal-pipeline catch if 0 then to mt-pipe-ssm-sigmoid-opt\n", "open pipelines opt")

    # Recorder + selector words before mt-rec-encode-core.
    rec_code = (
        "\\ R003.G.2D optimized recurrent recorders (stats bindings).\n"
        "Variable gxrso-ctx Variable gxrso-pipe Variable gxrso-rs Variable gxrso-os Variable gxrso-count Variable gxrso-stats Variable gxrso-soff\n"
        ": gx-rec-ssm-sigmoid-opt ( ctx pipe raw-slot out-slot count stats stats-off -- )\n"
        "  gxrso-soff ! gxrso-stats ! gxrso-count ! gxrso-os ! gxrso-rs ! gxrso-pipe ! gxrso-ctx !\n"
        "  gxrso-count @ 0<= if exit then\n"
        "  gxrso-ctx @ gxrso-rs @ gx-check-slot  gxrso-ctx @ gxrso-os @ gx-check-slot\n"
        "  gxrso-ctx @ gxrso-rs @ gx-bit gxrso-os @ gx-bit gx-hazard-check\n"
        "  gxrso-ctx @ GX-OP-SSM-SIGMOID gxrso-rs @ gx-bit gxrso-os @ gx-bit TIER-SCALAR 1 gxrso-count @ 1 gx-log-op\n"
        "  gxrso-ctx @ gxrso-rs @ gx-slot-buf gx-handles 0 cells + !\n"
        "  gxrso-ctx @ gxrso-os @ gx-slot-buf gx-handles 1 cells + !\n"
        "  gxrso-stats @ gx-handles 2 cells + !\n"
        "  0 gx-offsets 0 cells + !\n  0 gx-offsets 1 cells + !\n  gxrso-soff @ gx-offsets 2 cells + !\n"
        "  gx-params 16 0 fill  gxrso-count @ gx-params l!\n"
        "  gxrso-count @ 127 + 128 / 128 * { gx }\n"
        "  gxrso-ctx @ GX-OFF-GROUP + @ gxrso-pipe @ gx-handles gx-offsets 3 gx-params 16\n"
        "  gx 1 1 128 1 1 ['] metal-group-encode catch ?dup if\n"
        "    >r gxrso-ctx @ gx-abort r> throw\n"
        "  then\n"
        "  1 gxrso-ctx @ GX-OFF-DISPATCHES + +! ;\n"
        "\n"
        "Variable gxrgo-ctx Variable gxrgo-pipe Variable gxrgo-al Variable gxrgo-db Variable gxrgo-do\n"
        "Variable gxrgo-ab Variable gxrgo-ao Variable gxrgo-gs Variable gxrgo-ds Variable gxrgo-b Variable gxrgo-nv Variable gxrgo-stats\n"
        ": gx-rec-ssm-gate-decay-opt ( ctx pipe alpha-slot dtb-buf dtb-off a-buf a-off g-slot dec-slot B n-v stats -- )\n"
        "  gxrgo-stats ! gxrgo-nv ! gxrgo-b ! gxrgo-ds ! gxrgo-gs ! gxrgo-ao ! gxrgo-ab ! gxrgo-do ! gxrgo-db ! gxrgo-al ! gxrgo-pipe ! gxrgo-ctx !\n"
        "  gxrgo-b @ gxrgo-nv @ * { tot }\n"
        "  tot 0<= if exit then\n"
        "  gxrgo-ctx @ gxrgo-al @ gx-check-slot\n"
        "  gxrgo-ctx @ gxrgo-gs @ gx-check-slot\n"
        "  gxrgo-ctx @ gxrgo-ds @ gx-check-slot\n"
        "  gxrgo-ctx @ gxrgo-al @ gx-bit gxrgo-gs @ gx-bit gxrgo-ds @ gx-bit or gx-hazard-check\n"
        "  gxrgo-ctx @ GX-OP-SSM-GATE gxrgo-al @ gx-bit gxrgo-gs @ gx-bit gxrgo-ds @ gx-bit or\n"
        "  TIER-SCALAR gxrgo-b @ gxrgo-nv @ 1 gx-log-op\n"
        "  gxrgo-ctx @ gxrgo-al @ gx-slot-buf gx-handles 0 cells + !\n"
        "  gxrgo-db @ gx-handles 1 cells + !\n"
        "  gxrgo-ab @ gx-handles 2 cells + !\n"
        "  gxrgo-ctx @ gxrgo-gs @ gx-slot-buf gx-handles 3 cells + !\n"
        "  gxrgo-ctx @ gxrgo-ds @ gx-slot-buf gx-handles 4 cells + !\n"
        "  gxrgo-stats @ gx-handles 5 cells + !\n"
        "  0 gx-offsets 0 cells + !\n"
        "  gxrgo-do @ gx-offsets 1 cells + !\n"
        "  gxrgo-ao @ gx-offsets 2 cells + !\n"
        "  0 gx-offsets 3 cells + !\n"
        "  0 gx-offsets 4 cells + !\n"
        "  0 gx-offsets 5 cells + !\n"
        "  gx-params 16 0 fill\n"
        "  gxrgo-b @ gx-params l!  gxrgo-nv @ gx-params 4 + l!\n"
        "  gxrgo-ctx @ GX-OFF-GROUP + @ gxrgo-pipe @ gx-handles gx-offsets 6 gx-params 16\n"
        "  tot 127 + 128 / 128 * 1 1 128 1 1 ['] metal-group-encode catch ?dup if\n"
        "    >r gxrgo-ctx @ gx-abort r> throw\n"
        "  then\n"
        "  1 gxrgo-ctx @ GX-OFF-DISPATCHES + +! ;\n"
        "\n"
        ": mt-rec-opt-wanted? ( -- flag ) mt-rec-kernel-id @ MT-RECK-OPT = ;\n"
        ": mt-rec-gate-use-opt? ( -- flag ) mt-rec-opt-wanted? mt-pipe-ssm-gate-opt 0<> and ;\n"
        ": mt-rec-sig-use-opt? ( -- flag ) mt-rec-opt-wanted? mt-pipe-ssm-sigmoid-opt 0<> and ;\n"
        "\n"
    )
    s = rep(s, ": mt-rec-encode-core ( -- )\n", rec_code + ": mt-rec-encode-core ( -- )\n", "insert recorders")

    s = rep(s, "  \\ 1. beta = sigmoid(beta_pre); tap BETA\n"
               "  ctx mt-pipe-ssm-sigmoid GX-SLOT-PRE2 GX-SLOT-BETA B nv * gx-rec-ssm-sigmoid\n",
            "  \\ 1. beta = sigmoid(beta_pre); tap BETA\n"
            "  mt-rec-sig-use-opt? if\n"
            "    1 mt-rec-sig-opt-calls +!\n"
            "    ctx mt-pipe-ssm-sigmoid-opt GX-SLOT-PRE2 GX-SLOT-BETA B nv * mt-rec-stats 16 gx-rec-ssm-sigmoid-opt\n"
            "  else\n"
            "    mt-rec-opt-wanted? if 1 mt-rec-sig-host-fallbacks +! then\n"
            "    ctx mt-pipe-ssm-sigmoid GX-SLOT-PRE2 GX-SLOT-BETA B nv * gx-rec-ssm-sigmoid\n"
            "  then\n", "encode sigmoid rec")

    s = rep(s, "  \\ 2. gate/decay; tap G (recompute decay after a G intervention)\n"
               "  ctx mt-pipe-ssm-gate GX-SLOT-PRE3\n"
               "    mlc-dt-wbuf @ mlc-dt-woff @ mlc-a-wbuf @ mlc-a-woff @\n"
               "    GX-SLOT-G GX-SLOT-DECAY B nv gx-rec-ssm-gate-decay\n",
            "  \\ 2. gate/decay; tap G (recompute decay after a G intervention)\n"
            "  mt-rec-gate-use-opt? if\n"
            "    1 mt-rec-gate-opt-calls +!\n"
            "    ctx mt-pipe-ssm-gate-opt GX-SLOT-PRE3\n"
            "      mlc-dt-wbuf @ mlc-dt-woff @ mlc-a-wbuf @ mlc-a-woff @\n"
            "      GX-SLOT-G GX-SLOT-DECAY B nv mt-rec-stats gx-rec-ssm-gate-decay-opt\n"
            "  else\n"
            "    mt-rec-opt-wanted? if 1 mt-rec-gate-host-fallbacks +! then\n"
            "    ctx mt-pipe-ssm-gate GX-SLOT-PRE3\n"
            "      mlc-dt-wbuf @ mlc-dt-woff @ mlc-a-wbuf @ mlc-a-woff @\n"
            "      GX-SLOT-G GX-SLOT-DECAY B nv gx-rec-ssm-gate-decay\n"
            "  then\n", "encode gate rec")

    s = rep(s, ": metal-use-bf16-a7all ( -- ) MT-BF16K-A7ALL mt-bf16-kernel-id ! ;\n",
            ": metal-use-bf16-a7all ( -- ) MT-BF16K-A7ALL mt-bf16-kernel-id ! ;\n"
            ": metal-use-rec-inc    ( -- ) MT-RECK-INC mt-rec-kernel-id ! ;\n"
            ": metal-use-rec-opt    ( -- ) MT-RECK-OPT mt-rec-kernel-id ! ;\n", "metal-use rec words")

    s = rep(s, '  ."   BF16 kernel: " metal-bf16-kernel$ type\n'
               '  ."  a7_calls=" mt-bf16-a7-calls @ .\n'
               '  ."  a7_fallbacks=" mt-bf16-a7-fallbacks @ .\n'
               '  ."  l2_rows=" mt-bf16-l2-total @ .\n'
               '  ."  l3_rows=" mt-bf16-l3-total @ . cr\n',
            '  ."   BF16 kernel: " metal-bf16-kernel$ type\n'
            '  ."  a7_calls=" mt-bf16-a7-calls @ .\n'
            '  ."  a7_fallbacks=" mt-bf16-a7-fallbacks @ .\n'
            '  ."  l2_rows=" mt-bf16-l2-total @ .\n'
            '  ."  l3_rows=" mt-bf16-l3-total @ . cr\n'
            '  ."   REC kernel: " metal-rec-kernel$ type\n'
            '  ."  gate_opt_calls=" mt-rec-gate-opt-calls @ .\n'
            '  ."  gate_host_fallbacks=" mt-rec-gate-host-fallbacks @ .\n'
            '  ."  gate_total=" mt-rec-gate-total @ .\n'
            '  ."  gate_fallback=" mt-rec-gate-fallback @ .\n'
            '  ."  gate_guard=" mt-rec-gate-guard @ .\n'
            '  ."  gate_cert=" mt-rec-gate-cert @ .\n'
            '  ."  sig_opt_calls=" mt-rec-sig-opt-calls @ .\n'
            '  ."  sig_total=" mt-rec-sig-total @ .\n'
            '  ."  sig_fallback=" mt-rec-sig-fallback @ . cr\n', "metal-stats rec")
    return s


def build_g4() -> str:
    s = BASE_G4.read_text()
    s = ("\\ R003.G.2D generated production graph=4 module; do not edit by hand.\n"
         "\\ Regenerate with experiments/r003g2d-metal-recurrent-gating-optimization/tools/assemble_production.py\n" + s)
    s = rep(s, f'  s" {OLD_SHADER_REL}" load-shader\n',
            f'  s" {SHADER_REL}" load-shader\n', "g4 shader path")
    return s


def main() -> int:
    for path, text in ((OUT_BACKEND, build_backend()), (OUT_G4, build_g4())):
        digest = hashlib.sha256(text.encode()).hexdigest()
        if "--check" in sys.argv:
            if not path.exists() or path.read_text() != text:
                print(f"STALE {path}")
                return 1
            print(f"OK {path} ({len(text)} bytes) sha256={digest}")
        else:
            path.write_text(text)
            print(f"wrote {path} ({len(text)} bytes) sha256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
