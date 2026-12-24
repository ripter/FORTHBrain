#!/usr/bin/env python3
"""R003.G.2C — generate the production Metal backend and graph=4 modules from
the archived R003.G.2B modules with the strict BF16 kernel selector `a7`
(`bf16_a7_strict_dd_cert_s8_v4`) integration.

Archived sources are read-only. Generated files are checked in:
  forth/metal-backend-bf16opt.fs
  forth/metal-full-attention-bf16opt.fs
`--check` verifies they match fresh generation.

Selector: FORTHBRAIN_METAL_BF16_KERNEL = inc | a7 | a7all  (default below).
  inc    every BF16 projection uses the incumbent a6 / a6b4 dispatch.
  a7     a7 for M < 65536 (Q/K/V) except B=1 with M > 2048 (the Q decode
         shape), where isolated measurements showed no gain and a slightly
         slower median than the incumbent; incumbent elsewhere.
  a7all  a7 for every M < 65536 BF16 projection including Q at B=1 (diagnostic
         / measured-candidate selector for the Q decode shape).
The `output.weight` projection (M >= 65536) always uses the incumbent.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "experiments/r003g2c-metal-bf16-projection-optimization"
BASE_BACKEND = ROOT / "experiments/r003g2b-metal-q8-projection-optimization/forth/metal-backend-q8opt.fs"
BASE_G4 = ROOT / "experiments/r003g2b-metal-q8-projection-optimization/forth/metal-full-attention-q8opt.fs"
OUT_BACKEND = EXP / "forth/metal-backend-bf16opt.fs"
OUT_G4 = EXP / "forth/metal-full-attention-bf16opt.fs"
SHADER_REL = "experiments/r003g2c-metal-bf16-projection-optimization/metal/kernels.metal"
# Set to MT-BF16K-A7 after all mandatory qualification/performance gates pass.
DEFAULT_BF16K = "MT-BF16K-A7"


def replace_once(text: str, old: str, new: str, label: str) -> str:
    c = text.count(old)
    if c != 1:
        raise RuntimeError(f"{label}: anchor count {c} != 1")
    return text.replace(old, new, 1)


def build_backend() -> str:
    s = BASE_BACKEND.read_text()
    s = ("\\ R003.G.2C generated production Metal backend module; do not edit by hand.\n"
         "\\ Regenerate with experiments/r003g2c-metal-bf16-projection-optimization/tools/assemble_production.py\n" + s)

    s = replace_once(s, "6 constant MT-BF16-F32-EXP\n",
                     "6 constant MT-BF16-F32-EXP\n"
                     "\n\\ BF16 kernel selectors (R003.G.2C)\n"
                     "0 constant MT-BF16K-INC\n"
                     "1 constant MT-BF16K-A7\n"
                     "2 constant MT-BF16K-A7ALL\n", "bf16k constants")

    s = replace_once(s, "0 Value mt-pipe-bf16-f32m\n",
                     "0 Value mt-pipe-bf16-f32m\n"
                     "0 Value mt-pipe-bf16-a7\n", "a7 pipeline value")

    s = replace_once(s, "0 Value mt-entry-bf16-f32m-z\n",
                     "0 Value mt-entry-bf16-f32m-z\n"
                     "0 Value mt-entry-bf16-a7-z\n", "a7 entry string")

    s = replace_once(s, "Variable mt-bf16-group-enabled 1 mt-bf16-group-enabled !\n",
                     "Variable mt-bf16-group-enabled 1 mt-bf16-group-enabled !\n"
                     f"Variable mt-bf16-kernel-id {DEFAULT_BF16K} mt-bf16-kernel-id !\n"
                     "Variable mt-bf16-nbuf 3 mt-bf16-nbuf !\n"
                     "0 Value mt-bf16-stats\n"
                     "Create mt-b16-handles 4 cells allot\n"
                     "Create mt-b16-offsets 4 cells allot\n", "bf16k variables")

    s = replace_once(s, "Variable mt-bf16-exec-us 0 mt-bf16-exec-us !\n",
                     "Variable mt-bf16-exec-us 0 mt-bf16-exec-us !\n"
                     "Variable mt-bf16-a7-calls 0 mt-bf16-a7-calls !\n"
                     "Variable mt-bf16-a7-fallbacks 0 mt-bf16-a7-fallbacks !\n"
                     "Variable mt-bf16-l2-total 0 mt-bf16-l2-total !\n"
                     "Variable mt-bf16-l3-total 0 mt-bf16-l3-total !\n"
                     "Variable mt-base-bf16-l2-rows 0 mt-base-bf16-l2-rows !\n"
                     "Variable mt-base-bf16-l3-rows 0 mt-base-bf16-l3-rows !\n"
                     "Variable mt-req-bf16-l2-rows 0 mt-req-bf16-l2-rows !\n"
                     "Variable mt-req-bf16-l3-rows 0 mt-req-bf16-l3-rows !\n"
                     "\n"
                     "\\ Device-side cascade counters (L2 entries / L3 exact rows). Request\n"
                     "\\ boundaries are quiescent (the last wait of a request has completed).\n"
                     ": mt-bf16-stats-read ( -- l2 l3 )\n"
                     "  mt-bf16-stats 0= if 0 0 exit then\n"
                     "  gx-default-ctx ?dup if dup GX-OFF-STATE + @ GX-IDLE = 0= if gx-sync else drop then then\n"
                     "  mt-bf16-stats fbm-buffer-contents { p }\n"
                     "  p l@ p 4 + l@ ;\n"
                     "\n"
                     ": mt-bf16-stats-refresh ( -- )\n"
                     "  mt-bf16-stats-read mt-bf16-l3-total ! mt-bf16-l2-total ! ;\n"
                     "\n", "a7 counters")

    s = replace_once(s, '  s" FORTHBRAIN_METAL_KERNEL" getenv dup 0= if 2drop exit then\n',
                     '  s" FORTHBRAIN_METAL_BF16_KERNEL" getenv dup 0= if 2drop else\n'
                     '    2dup s" inc"   str= if 2drop MT-BF16K-INC   mt-bf16-kernel-id ! else\n'
                     '    2dup s" a6"    str= if 2drop MT-BF16K-INC   mt-bf16-kernel-id ! else\n'
                     '    2dup s" a7"    str= if 2drop MT-BF16K-A7    mt-bf16-kernel-id ! else\n'
                     '    2dup s" a7all" str= if 2drop MT-BF16K-A7ALL mt-bf16-kernel-id ! else\n'
                     '    2drop then then then then\n'
                     '  then\n'
                     '  s" FORTHBRAIN_METAL_KERNEL" getenv dup 0= if 2drop exit then\n', "bf16k env")

    s = replace_once(s, ": metal-bf16-mode$ ( -- a u )\n",
                     ": metal-bf16-kernel$ ( -- a u )\n"
                     "  mt-bf16-kernel-id @\n"
                     "  dup MT-BF16K-INC   = if drop s\" inc\"   exit then\n"
                     "  dup MT-BF16K-A7    = if drop s\" a7\"    exit then\n"
                     "  MT-BF16K-A7ALL     = if      s\" a7all\" exit then\n"
                     "  s\" unknown\" ;\n"
                     "\n"
                     ": metal-bf16-mode$ ( -- a u )\n", "bf16k label")

    s = replace_once(s, "  mt-bf16-mode @ mt-hash-step\n  mt-bf16-group-enabled @ 0<> 1 and mt-hash-step\n",
                     "  mt-bf16-mode @ mt-hash-step\n  mt-bf16-group-enabled @ 0<> 1 and mt-hash-step\n"
                     "  mt-bf16-kernel-id @ mt-hash-step\n  mt-pipe-bf16-a7 mt-hash-step\n", "exec-id bf16k")

    s = replace_once(s, ": mt-req-begin ( -- )\n  mt-req-clear\n",
                     ": mt-req-begin ( -- )\n  mt-req-clear\n"
                     "  mt-bf16-stats-refresh\n"
                     "  mt-bf16-l2-total @ mt-base-bf16-l2-rows !\n"
                     "  mt-bf16-l3-total @ mt-base-bf16-l3-rows !\n", "req-begin stats")

    s = replace_once(s, "  mt-gpu-exec-us @           mt-base-exec-us @ -          0 max mt-req-exec-us ! ;\n",
                     "  mt-gpu-exec-us @           mt-base-exec-us @ -      0 max mt-req-exec-us !\n"
                     "  mt-bf16-stats-refresh\n"
                     "  mt-bf16-l2-total @ mt-base-bf16-l2-rows @ - 0 max mt-req-bf16-l2-rows !\n"
                     "  mt-bf16-l3-total @ mt-base-bf16-l3-rows @ - 0 max mt-req-bf16-l3-rows ! ;\n", "req-end stats")

    s = replace_once(s, "  mt-pipe-bf16-f32m mt-release      0 to mt-pipe-bf16-f32m\n",
                     "  mt-pipe-bf16-a7 ['] mt-release catch if drop then  0 to mt-pipe-bf16-a7\n"
                     "  mt-bf16-stats mt-release-buffer 0 to mt-bf16-stats\n"
                     "  mt-pipe-bf16-f32m mt-release      0 to mt-pipe-bf16-f32m\n", "release a7")

    s = replace_once(s, "  mt-entry-bf16-f32m-z mt-free      0 to mt-entry-bf16-f32m-z\n",
                     "  mt-entry-bf16-a7-z mt-free        0 to mt-entry-bf16-a7-z\n"
                     "  mt-entry-bf16-f32m-z mt-free      0 to mt-entry-bf16-f32m-z\n", "free a7 entry")

    s = replace_once(s, "  0 mt-q8opt-r4b4-calls ! 0 mt-q8opt-r4b8-calls ! 0 mt-q8opt-fallbacks !\n",
                     "  0 mt-q8opt-r4b4-calls ! 0 mt-q8opt-r4b8-calls ! 0 mt-q8opt-fallbacks !\n"
                     "  0 mt-bf16-a7-calls ! 0 mt-bf16-a7-fallbacks !\n"
                     "  0 mt-bf16-l2-total ! 0 mt-bf16-l3-total !\n"
                     "  0 mt-base-bf16-l2-rows ! 0 mt-base-bf16-l3-rows !\n"
                     "  0 mt-req-bf16-l2-rows ! 0 mt-req-bf16-l3-rows !\n", "reset a7 counters")

    s = replace_once(s, '  s" experiments/r003g2b-metal-q8-projection-optimization/metal/kernels.metal"\n',
                     f'  s" {SHADER_REL}"\n', "backend shader path")

    s = replace_once(s, "  metal-open to mt-queue to mt-device\n",
                     "  metal-open to mt-queue to mt-device\n"
                     "  mt-device 16 metal-buffer to mt-bf16-stats\n"
                     "  mt-bf16-stats fbm-buffer-contents 16 0 fill\n", "stats buffer")

    s = replace_once(s, '  s" bf16_a6_strict_dd_cert_s8"       >z to mt-entry-bf16-a6-z\n',
                     '  s" bf16_a6_strict_dd_cert_s8"       >z to mt-entry-bf16-a6-z\n'
                     '  s" bf16_a7_strict_dd_cert_s8_v4"    >z to mt-entry-bf16-a7-z\n', "a7 entry string create")

    s = replace_once(s, "  mt-device mt-library mt-entry-bf16-a6-z   metal-pipeline to mt-pipe-bf16-a6\n",
                     "  mt-device mt-library mt-entry-bf16-a6-z   metal-pipeline to mt-pipe-bf16-a6\n"
                     "  mt-device mt-library mt-entry-bf16-a7-z ['] metal-pipeline catch if 0 then to mt-pipe-bf16-a7\n",
                     "a7 pipeline create")

    s = replace_once(s, "\n\\ BF16 dispatch selector.\n: mt-select-dispatch-bf16 ( B M -- pipeline gx gy tx )\n"
                        "  { B M | bm }\n  mt-bf16-mode @ to bm\n",
                     "\n\\ R003.G.2C BF16 kernel selector: a7 domain (Q/K/V, M < 65536); the\n"
                     "\\ incumbent dispatch is used for every other shape and whenever the\n"
                     "\\ optimized pipeline is unavailable (counted as a7 fallback).\n"
                     ": mt-bf16-a7-wanted? ( B M -- flag )\n"
                     "  { B M | k }\n"
                     "  mt-bf16-kernel-id @ to k\n"
                     "  k MT-BF16K-A7 <> k MT-BF16K-A7ALL <> and if false exit then\n"
                     "  M 65536 < if\n"
                     "    k MT-BF16K-A7ALL = if true exit then\n"
                     "    M 2048 <= if true exit then\n"
                     "    B 1 <> if true exit then\n"
                     "    false exit\n"
                     "  then\n"
                     "  false ;\n"
                     "\n"
                     ": mt-bf16-a7-use? ( B M -- flag )\n"
                     "  mt-bf16-a7-wanted? mt-pipe-bf16-a7 0<> and ;\n"
                     "\n"
                     "\\ BF16 dispatch selector.\n"
                     ": mt-select-dispatch-bf16 ( B M -- pipeline gx gy tx )\n"
                     "  { B M | bm }\n"
                     "  3 mt-bf16-nbuf !\n"
                     "  B M mt-bf16-a7-use? if\n"
                     "    4 mt-bf16-nbuf !\n"
                     "    1 mt-bf16-a7-calls +!\n"
                     "    mt-pipe-bf16-a7  M 15 + 16 / 128 *  B  128\n"
                     "    exit\n"
                     "  then\n"
                     "  B M mt-bf16-a7-wanted? if 1 mt-bf16-a7-fallbacks +! then\n"
                     "  mt-bf16-mode @ to bm\n", "bf16 selector")

    s = replace_once(s, "  mbs-weight mt-handles 0 cells + !\n  mt-input   mt-handles 1 cells + !\n"
                        "  mt-output  mt-handles 2 cells + !\n  mbs-woff @ mt-offsets 0 cells + !\n"
                        "  0          mt-offsets 1 cells + !\n  0          mt-offsets 2 cells + !\n",
                     "  mbs-weight mt-b16-handles 0 cells + !\n  mt-input   mt-b16-handles 1 cells + !\n"
                     "  mt-output  mt-b16-handles 2 cells + !\n  mt-bf16-stats mt-b16-handles 3 cells + !\n"
                     "  mbs-woff @ mt-b16-offsets 0 cells + !\n  0          mt-b16-offsets 1 cells + !\n"
                     "  0          mt-b16-offsets 2 cells + !\n  0          mt-b16-offsets 3 cells + !\n", "sync handles")

    s = replace_once(s, "  mbg-weight mt-handles 0 cells + !\n  mt-input   mt-handles 1 cells + !\n"
                        "  mt-output  mt-handles 2 cells + !\n  mbg-woff @ mt-offsets 0 cells + !\n"
                        "  mbg-ioff @ mt-offsets 1 cells + !\n  mbg-ooff @ mt-offsets 2 cells + !\n",
                     "  mbg-weight mt-b16-handles 0 cells + !\n  mt-input   mt-b16-handles 1 cells + !\n"
                     "  mt-output  mt-b16-handles 2 cells + !\n  mt-bf16-stats mt-b16-handles 3 cells + !\n"
                     "  mbg-woff @ mt-b16-offsets 0 cells + !\n  mbg-ioff @ mt-b16-offsets 1 cells + !\n"
                     "  mbg-ooff @ mt-b16-offsets 2 cells + !\n  0          mt-b16-offsets 3 cells + !\n", "grouped handles")

    s = replace_once(s, "  mt-queue mbs-pipe mt-handles mt-offsets 3 mt-params 16\n",
                     "  mt-queue mbs-pipe mt-b16-handles mt-b16-offsets mt-bf16-nbuf @ mt-params 16\n", "sync dispatch")

    s = replace_once(s, "  mt-grp-handle mbg-pipe mt-handles mt-offsets 3 mt-params 16\n",
                     "  mt-grp-handle mbg-pipe mt-b16-handles mt-b16-offsets mt-bf16-nbuf @ mt-params 16\n", "grouped dispatch")

    s = replace_once(s, ": metal-use-q8opt    ( -- ) mt-group-abort MT-KERN-Q8OPT    mt-kernel-id ! ;\n",
                     ": metal-use-q8opt    ( -- ) mt-group-abort MT-KERN-Q8OPT    mt-kernel-id ! ;\n"
                     ": metal-use-bf16-inc   ( -- ) MT-BF16K-INC   mt-bf16-kernel-id ! ;\n"
                     ": metal-use-bf16-a7    ( -- ) MT-BF16K-A7    mt-bf16-kernel-id ! ;\n"
                     ": metal-use-bf16-a7all ( -- ) MT-BF16K-A7ALL mt-bf16-kernel-id ! ;\n", "metal-use-bf16 words")

    # graph=2/3 pre-projection slots encode BF16 projections into the per-context
    # graph; the a7 kernel needs the 4-bound-buffer encoder there as well. (This
    # defect caused wrong graph=2 B>=2 results in the first whole-model run.)
    a7_gx_body = (
        "\\ R003.G.2C: graph BF16 projection with the a7 kernel (4-bound-buffer\n"
        "\\ form: weights, input slot, output slot, device cascade counters).\n"
        ": mt-gx-rec-bf16-proj-a7 ( ctx pipe gx gy tx wbuf woff is os B M K -- )\n"
        "  gxq-k ! gxq-m ! gxq-b ! gxq-os ! gxq-is ! gxq-woff ! gxq-wb !\n"
        "  gxq-tx ! gxq-gy ! gxq-gx ! gxq-pipe ! gxq-ctx !\n"
        "  gxq-b @ 0= gxq-m @ 0= or if exit then\n"
        "  gxq-ctx @ gxq-is @ gx-check-slot  gxq-ctx @ gxq-os @ gx-check-slot\n"
        "  gxq-ctx @ gxq-is @ gx-bit gxq-os @ gx-bit gx-hazard-check\n"
        "  gxq-ctx @ GX-OP-BF16-PROJ gxq-is @ gx-bit gxq-os @ gx-bit\n"
        "  TIER-FUSED2 gxq-b @ gxq-m @ gxq-k @ gx-log-op\n"
        "  gxq-wb @                          gx-handles 0 cells + !\n"
        "  gxq-ctx @ gxq-is @ gx-slot-buf    gx-handles 1 cells + !\n"
        "  gxq-ctx @ gxq-os @ gx-slot-buf    gx-handles 2 cells + !\n"
        "  mt-bf16-stats                     gx-handles 3 cells + !\n"
        "  gxq-woff @                        gx-offsets 0 cells + !\n"
        "  0                                 gx-offsets 1 cells + !\n"
        "  0                                 gx-offsets 2 cells + !\n"
        "  0                                 gx-offsets 3 cells + !\n"
        "  gx-params 16 0 fill\n"
        "  gxq-b @ gx-params l!  gxq-m @ gx-params 4 + l!  gxq-k @ gx-params 8 + l!  gxq-m @ gx-params 12 + l!\n"
        "  gxq-ctx @ GX-OFF-GROUP + @ gxq-pipe @ gx-handles gx-offsets 4 gx-params 16\n"
        "  gxq-gx @ gxq-gy @ 1 gxq-tx @ 1 1 ['] metal-group-encode catch ?dup if\n"
        "    >r gxq-ctx @ gx-abort r> throw\n"
        "  then\n"
        "  1 gxq-ctx @ GX-OFF-DISPATCHES + +! ;\n"
        "\n"
        "\\ Encode one pre-projection slot j (0..3) onto open `ctx`.\n"
        ": mt-encode-pre-slot ( ctx j -- )\n")
    s = replace_once(s, "\\ Encode one pre-projection slot j (0..3) onto open `ctx`.\n"
                        ": mt-encode-pre-slot ( ctx j -- )\n", a7_gx_body, "backend a7 gx encoder")
    s = replace_once(s,
                     "    mlp-b @ M mt-select-dispatch-bf16 mlp-tx ! mlp-gy ! mlp-gx ! to mlp-pipe\n"
                     "    ctx mlp-pipe mlp-gx @ mlp-gy @ mlp-tx @\n"
                     "    mlp-wb mlp-wo @ GX-SLOT-NORM oslot mlp-b @ M K gx-rec-bf16-proj\n"
                     "    1 mt-bf16-gpu-calls +!\n",
                     "    mlp-b @ M mt-select-dispatch-bf16 mlp-tx ! mlp-gy ! mlp-gx ! to mlp-pipe\n"
                     "    mt-bf16-nbuf @ 4 = if\n"
                     "      ctx mlp-pipe mlp-gx @ mlp-gy @ mlp-tx @\n"
                     "      mlp-wb mlp-wo @ GX-SLOT-NORM oslot mlp-b @ M K mt-gx-rec-bf16-proj-a7\n"
                     "    else\n"
                     "      ctx mlp-pipe mlp-gx @ mlp-gy @ mlp-tx @\n"
                     "      mlp-wb mlp-wo @ GX-SLOT-NORM oslot mlp-b @ M K gx-rec-bf16-proj\n"
                     "    then\n"
                     "    1 mt-bf16-gpu-calls +!\n", "pre-slot a7 branch")

    s = replace_once(s, '  ."  fallbacks=" mt-q8opt-fallbacks @ . cr',
                     '  ."  fallbacks=" mt-q8opt-fallbacks @ . cr\n'
                     '  ."   BF16 kernel: " metal-bf16-kernel$ type\n'
                     '  ."  a7_calls=" mt-bf16-a7-calls @ .\n'
                     '  ."  a7_fallbacks=" mt-bf16-a7-fallbacks @ .\n'
                     '  ."  l2_rows=" mt-bf16-l2-total @ .\n'
                     '  ."  l3_rows=" mt-bf16-l3-total @ . cr\n', "metal-stats bf16")
    return s


def build_g4() -> str:
    s = BASE_G4.read_text()
    s = ("\\ R003.G.2C generated production graph=4 module; do not edit by hand.\n"
         "\\ Regenerate with experiments/r003g2c-metal-bf16-projection-optimization/tools/assemble_production.py\n" + s)
    s = replace_once(s, '  s" experiments/r003g2b-metal-q8-projection-optimization/metal/kernels.metal" load-shader\n',
                     f'  s" {SHADER_REL}" load-shader\n', "graph4 shader path")
    s = replace_once(s, ": m4-proj ( ctx tid M K q8slot bf16slot oslot -- )\n",
                     "\\ R003.G.2C: graph=4 BF16 projection with the a7 kernel (4-bound-buffer\n"
                     "\\ form). The encoder lives in the backend module and is shared with the\n"
                     "\\ graph=2/3 pre-projection slots.\n"
                     ": g4-rec-bf16-proj-a7 ( ctx pipe gx gy tx wbuf woff is os B M K -- )\n"
                     "  mt-gx-rec-bf16-proj-a7 ;\n"
                     "\n"
                     ": m4-proj ( ctx tid M K q8slot bf16slot oslot -- )\n", "g4 a7 word")
    s = replace_once(s,
                     "      B M mt-select-dispatch-bf16 to tx to gy to gx to pipe\n"
                     "      ctx pipe gx gy tx wb wo bs os B M K gx-rec-bf16-proj\n"
                     "      1 mt-bf16-gpu-calls +!\n",
                     "      B M mt-select-dispatch-bf16 to tx to gy to gx to pipe\n"
                     "      mt-bf16-nbuf @ 4 = if\n"
                     "        ctx pipe gx gy tx wb wo bs os B M K g4-rec-bf16-proj-a7\n"
                     "      else\n"
                     "        ctx pipe gx gy tx wb wo bs os B M K gx-rec-bf16-proj\n"
                     "      then\n"
                     "      1 mt-bf16-gpu-calls +!\n", "g4 m4-proj branch")
    return s


def main() -> int:
    files = {OUT_BACKEND: build_backend(), OUT_G4: build_g4()}
    check = "--check" in sys.argv
    rc = 0
    for path, text in files.items():
        digest = hashlib.sha256(text.encode()).hexdigest()
        if check:
            if not path.exists() or path.read_text() != text:
                print(f"STALE {path}")
                rc = 1
            else:
                print(f"OK {path} ({len(text)} bytes) sha256={digest}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            print(f"wrote {path} ({len(text)} bytes) sha256={digest}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
