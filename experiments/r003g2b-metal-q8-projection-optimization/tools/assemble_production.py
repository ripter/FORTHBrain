#!/usr/bin/env python3
"""R003.G.2B — generate production Metal backend and graph=4 modules from the
archived R003.F.4C.3 backend and R003.G.2A graph=4 module with strict Q8_0
projection selector `q8opt` integration.

Archived sources are read-only. Generated files are checked in:
  forth/metal-backend-q8opt.fs
  forth/metal-full-attention-q8opt.fs
`--check` verifies they match fresh generation.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "experiments/r003g2b-metal-q8-projection-optimization"
BASE_BACKEND = ROOT / "experiments/r003f4c3-metal-deltanet-integration/forth/metal-backend.fs"
BASE_G4 = ROOT / "experiments/r003g2a-metal-parallel-vsum/forth/metal-full-attention-parallel.fs"
OUT_BACKEND = EXP / "forth/metal-backend-q8opt.fs"
OUT_G4 = EXP / "forth/metal-full-attention-q8opt.fs"
SHADER_REL = "experiments/r003g2b-metal-q8-projection-optimization/metal/kernels.metal"
# Set to MT-KERN-Q8OPT after all mandatory qualification/performance gates pass.
DEFAULT_KERNEL = "MT-KERN-Q8OPT"


def replace_once(text: str, old: str, new: str, label: str) -> str:
    c = text.count(old)
    if c != 1:
        raise RuntimeError(f"{label}: anchor count {c} != 1")
    return text.replace(old, new, 1)


def replace_all(text: str, old: str, new: str, label: str, expected: int) -> str:
    c = text.count(old)
    if c != expected:
        raise RuntimeError(f"{label}: anchor count {c} != {expected}")
    return text.replace(old, new)


def build_backend() -> str:
    s = BASE_BACKEND.read_text()
    s = "\\ R003.G.2B generated production Metal backend module; do not edit by hand.\n" \
        "\\ Regenerate with experiments/r003g2b-metal-q8-projection-optimization/tools/assemble_production.py\n" + s

    s = replace_once(s, "5 constant MT-KERN-SGMM-EXP\n",
                     "5 constant MT-KERN-SGMM-EXP\n"
                     "6 constant MT-KERN-Q8OPT\n", "q8opt constant")

    s = replace_once(s, "0 Value mt-pipeline-sgmm-exp\n",
                     "0 Value mt-pipeline-sgmm-exp\n"
                     "0 Value mt-pipeline-opt-mv16\n"
                     "0 Value mt-pipeline-opt-mm8\n", "pipeline values")

    s = replace_once(s, "0 Value mt-entry-sgmm-exp-z\n",
                     "0 Value mt-entry-sgmm-exp-z\n"
                     "0 Value mt-entry-opt-mv16-z\n"
                     "0 Value mt-entry-opt-mm8-z\n", "entry strings")

    s = replace_once(s, "Variable mt-cpu-q8-calls 0 mt-cpu-q8-calls !\n",
                     "Variable mt-cpu-q8-calls 0 mt-cpu-q8-calls !\n"
                     "Variable mt-q8opt-decode-calls 0 mt-q8opt-decode-calls !\n"
                     "Variable mt-q8opt-r2b8-calls 0 mt-q8opt-r2b8-calls !\n"
                     "Variable mt-q8opt-r4b4-calls 0 mt-q8opt-r4b4-calls !\n"
                     "Variable mt-q8opt-r4b8-calls 0 mt-q8opt-r4b8-calls !\n"
                     "Variable mt-q8opt-fallbacks 0 mt-q8opt-fallbacks !\n",
                     "q8opt counters")

    s = replace_once(s, "Variable mt-kernel-id MT-KERN-OPT mt-kernel-id !\n",
                     f"Variable mt-kernel-id {DEFAULT_KERNEL} mt-kernel-id !\n",
                     "default kernel")

    s = replace_once(
        s,
        '  2dup s" sgmm_exp" str= if 2drop MT-KERN-SGMM-EXP mt-kernel-id ! exit then\n'
        '  2drop ;\n',
        '  2dup s" sgmm_exp" str= if 2drop MT-KERN-SGMM-EXP mt-kernel-id ! exit then\n'
        '  2dup s" q8opt" str= if 2drop MT-KERN-Q8OPT mt-kernel-id ! exit then\n'
        '  2dup s" q8_opt" str= if 2drop MT-KERN-Q8OPT mt-kernel-id ! exit then\n'
        '  2dup s" q8proj" str= if 2drop MT-KERN-Q8OPT mt-kernel-id ! exit then\n'
        '  2drop ;\n',
        "env q8opt selector")

    s = replace_once(
        s,
        "  dup MT-KERN-OPT      = if drop s\" opt\"      exit then\n",
        "  dup MT-KERN-OPT      = if drop s\" opt\"      exit then\n"
        "  dup MT-KERN-Q8OPT    = if drop s\" q8opt\"    exit then\n",
        "metal-kernel$ label")

    s = replace_once(
        s,
        "  MT-KERN-SGMM-EXP     = if      s\" sgmm_exp\" exit then\n"
        "  s\" unknown\" ;\n",
        "  MT-KERN-SGMM-EXP     = if      s\" sgmm_exp\" exit then\n"
        "  s\" unknown\" ;\n"
        "\n"
        ": metal-q8-decode$ ( -- a u )\n"
        "  mt-ready @ 0= if s\" none\" exit then\n"
        "  mt-kernel-id @ MT-KERN-Q8OPT = if\n"
        "    mt-pipeline-opt-mv16 0<> if s\" s32_r1_u16\" else s\" s32_r1(fallback)\" then\n"
        "  else\n"
        "    metal-kernel$ s\" b1\" str= if s\" b1\" else s\" incumbent-opt-dispatch\" then\n"
        "  then ;\n"
        "\n"
        ": metal-q8-gemm$ ( -- a u )\n"
        "  mt-ready @ 0= if s\" none\" exit then\n"
        "  mt-kernel-id @ MT-KERN-Q8OPT = if\n"
        "    mt-pipeline-opt-mm8 0<> if\n"
        "      s\" r4_b8(B32,M>=1024,K>=4096)/r2_b8/r4_b4\"\n"
        "    else s\" r2_b8/r4_b4(fallback)\" then\n"
        "  else\n"
        "    metal-kernel$ s\" b1\" str= if s\" b1\" else s\" r2_b8/r4_b4(opt-dispatch)\" then\n"
        "  then ;\n",
        "effective kernel strings")

    s = replace_once(s, "  mt-pipeline-opt-mm4 mt-hash-step\n",
                     "  mt-pipeline-opt-mm4 mt-hash-step\n"
                     "  mt-pipeline-opt-mv16 mt-hash-step\n"
                     "  mt-pipeline-opt-mm8 mt-hash-step\n",
                     "exec-id pipelines")

    s = replace_once(
        s,
        "  kid MT-KERN-OPT <>\n"
        "  kid MT-KERN-OPT-F1 <> and\n"
        "  kid MT-KERN-B1 <> and if false exit then\n",
        "  kid MT-KERN-OPT <>\n"
        "  kid MT-KERN-OPT-F1 <> and\n"
        "  kid MT-KERN-B1 <> and\n"
        "  kid MT-KERN-Q8OPT <> and if false exit then\n",
        "reuse qualified q8opt")

    # Eligibility predicates (ffn chain and layer graph in backend).
    s = replace_all(
        s,
        "  kid MT-KERN-OPT <> kid MT-KERN-OPT-F1 <> and kid MT-KERN-B1 <> and if false exit then\n",
        "  kid MT-KERN-OPT <> kid MT-KERN-OPT-F1 <> and kid MT-KERN-B1 <> and "
        "kid MT-KERN-Q8OPT <> and if false exit then\n",
        "eligibility q8opt", 2)

    s = replace_once(
        s,
        "  mt-pipeline-opt-mm4 mt-release    0 to mt-pipeline-opt-mm4\n",
        "  mt-pipeline-opt-mm8 mt-release    0 to mt-pipeline-opt-mm8\n"
        "  mt-pipeline-opt-mv16 mt-release   0 to mt-pipeline-opt-mv16\n"
        "  mt-pipeline-opt-mm4 mt-release    0 to mt-pipeline-opt-mm4\n",
        "release pipelines")

    s = replace_once(
        s,
        "  mt-entry-opt-mm4-z mt-free        0 to mt-entry-opt-mm4-z\n",
        "  mt-entry-opt-mm8-z mt-free        0 to mt-entry-opt-mm8-z\n"
        "  mt-entry-opt-mv16-z mt-free       0 to mt-entry-opt-mv16-z\n"
        "  mt-entry-opt-mm4-z mt-free        0 to mt-entry-opt-mm4-z\n",
        "free entry strings")

    s = replace_once(
        s,
        '  s" experiments/r003f4c3-metal-deltanet-integration/metal/kernels.metal"\n',
        f'  s" {SHADER_REL}"\n',
        "backend shader path")

    s = replace_once(
        s,
        '  s" q8_0_projection_fused2_t8_r4_b4" >z to mt-entry-opt-mm4-z\n',
        '  s" q8_0_projection_fused2_t8_r4_b4" >z to mt-entry-opt-mm4-z\n'
        '  s" q8_0_projection_fused2_s32_r1_u16" >z to mt-entry-opt-mv16-z\n'
        '  s" q8_0_projection_fused2_t8_r4_b8"   >z to mt-entry-opt-mm8-z\n',
        "entry q8opt strings")

    s = replace_once(
        s,
        "  mt-device mt-library mt-entry-opt-mm4-z   metal-pipeline to mt-pipeline-opt-mm4\n",
        "  mt-device mt-library mt-entry-opt-mm4-z   metal-pipeline to mt-pipeline-opt-mm4\n"
        "  mt-device mt-library mt-entry-opt-mv16-z ['] metal-pipeline catch if 0 then to mt-pipeline-opt-mv16\n"
        "  mt-device mt-library mt-entry-opt-mm8-z   ['] metal-pipeline catch if 0 then to mt-pipeline-opt-mm8\n",
        "pipeline creation")

    s = replace_once(
        s,
        ": mt-select-dispatch ( B M -- pipeline gx gy tx )\n"
        "  { B M | kid }\n"
        "  mt-kernel-id @ to kid\n",
        ": mt-select-dispatch ( B M -- pipeline gx gy tx )\n"
        "  { B M | kid }\n"
        "  mt-kernel-id @ to kid\n"
        "  kid MT-KERN-Q8OPT = if\n"
        "    B 1 = mt-pipeline-opt-mv16 0<> and if\n"
        "      mt-pipeline-opt-mv16   M 32 *              1               128\n"
        "      exit\n"
        "    then\n"
        "    MT-KERN-OPT to kid\n"
        "  then\n",
        "2-arg q8opt dispatch")

    s = replace_once(
        s,
        "  mt-pipeline              M                   B                64 ;\n",
        "  mt-pipeline              M                   B                64 ;\n"
        "\n"
        "\\ R003.G.2B shape/batch-aware Q8_0 dispatch (q8opt selector).\n"
        "\\ Decode: strict 16-block unroll s32_r1_u16. Prefill B=32 large-M/K:\n"
        "\\ existing qualified r4_b8; B=2..3 r2_b8; other B r4_b4. Missing\n"
        "\\ optimized pipelines fall back to the incumbent dispatch and count.\n"
        ": mt-select-dispatch-k ( B M K -- pipeline gx gy tx )\n"
        "  { B M K | kid }\n"
        "  mt-kernel-id @ to kid\n"
        "  kid MT-KERN-Q8OPT = if\n"
        "    B 1 = if\n"
        "      mt-pipeline-opt-mv16 0<> if\n"
        "        1 mt-q8opt-decode-calls +!\n"
        "        mt-pipeline-opt-mv16   M 32 *              1               128 exit\n"
        "      then\n"
        "      1 mt-q8opt-fallbacks +!\n"
        "      mt-pipeline-opt-mv     M 32 *              1               128 exit\n"
        "    then\n"
        "    B 4 < if\n"
        "      1 mt-q8opt-r2b8-calls +!\n"
        "      mt-pipeline-opt-mm2  M 15 + 16 / 64 *  B 7 + 8 /        64 exit\n"
        "    then\n"
        "    B 32 = M 1024 >= and K 4096 >= and if\n"
        "      mt-pipeline-opt-mm8 0<> if\n"
        "        1 mt-q8opt-r4b8-calls +!\n"
        "        mt-pipeline-opt-mm8  M 31 + 32 / 64 *  B 7 + 8 /      64 exit\n"
        "      then\n"
        "      1 mt-q8opt-fallbacks +!\n"
        "    then\n"
        "    1 mt-q8opt-r4b4-calls +!\n"
        "    mt-pipeline-opt-mm4  M 31 + 32 / 64 *  B 3 + 4 /        64 exit\n"
        "  then\n"
        "  B M mt-select-dispatch ;\n",
        "k-aware dispatch")

    # Runtime call sites now pass K.
    s = replace_once(s, "  mt-queue  B M mt-select-dispatch  { pipe gx gy tx }\n",
                     "  mt-queue  B M K mt-select-dispatch-k  { pipe gx gy tx }\n", "sync call")
    s = replace_once(s, "  mt-grp-handle  B M mt-select-dispatch { pipe gx gy tx }\n",
                     "  mt-grp-handle  B M K mt-select-dispatch-k { pipe gx gy tx }\n", "grouped call")
    s = replace_once(s, "  mfc-b @ mfc-ff @ mt-select-dispatch mfc-tx ! mfc-gy ! mfc-gx ! to mfc-pipe\n",
                     "  mfc-b @ mfc-ff @ mfc-d @ mt-select-dispatch-k mfc-tx ! mfc-gy ! mfc-gx ! to mfc-pipe\n",
                     "ffn up/gate call")
    s = replace_once(s, "  mfc-b @ mfc-d @ mt-select-dispatch mfc-tx ! mfc-gy ! mfc-gx ! to mfc-pipe\n",
                     "  mfc-b @ mfc-d @ mfc-ff @ mt-select-dispatch-k mfc-tx ! mfc-gy ! mfc-gx ! to mfc-pipe\n",
                     "ffn down call")
    s = replace_once(s, "    mlp-b @ M mt-select-dispatch mlp-tx ! mlp-gy ! mlp-gx ! to mlp-pipe\n",
                     "    mlp-b @ M K mt-select-dispatch-k mlp-tx ! mlp-gy ! mlp-gx ! to mlp-pipe\n",
                     "pre-slot call")
    s = replace_once(
        s,
        "    mpo-tout @ brain-tensor-data drop d kout mt-resolve-weight mpo-wo ! to mpo-wb\n"
        "    mpo-b @ d mt-select-dispatch mpo-tx ! mpo-gy ! mpo-gx ! to mpo-pipe\n",
        "    mpo-tout @ brain-tensor-data drop d kout mt-resolve-weight mpo-wo ! to mpo-wb\n"
        "    mpo-b @ d kout mt-select-dispatch-k mpo-tx ! mpo-gy ! mpo-gx ! to mpo-pipe\n",
        "mpo out call")
    s = replace_once(
        s,
        "  mpo-b @ ff mt-select-dispatch mpo-tx ! mpo-gy ! mpo-gx ! to mpo-pipe\n",
        "  mpo-b @ ff d mt-select-dispatch-k mpo-tx ! mpo-gy ! mpo-gx ! to mpo-pipe\n",
        "mpo ffn up/gate call")
    s = replace_once(
        s,
        "  mpo-b @ d mt-select-dispatch mpo-tx ! mpo-gy ! mpo-gx ! to mpo-pipe\n"
        "  mpo-tdn @ brain-tensor-data drop d ff mt-resolve-weight mpo-wo ! to mpo-wb\n",
        "  mpo-b @ d ff mt-select-dispatch-k mpo-tx ! mpo-gy ! mpo-gx ! to mpo-pipe\n"
        "  mpo-tdn @ brain-tensor-data drop d ff mt-resolve-weight mpo-wo ! to mpo-wb\n",
        "mpo ffn down call")
    s = replace_once(
        s,
        "    1 vocab mt-select-dispatch to tx to gy to gx to pipe\n",
        "    1 vocab d mt-select-dispatch-k to tx to gy to gx to pipe\n",
        "final logits call")

    s = replace_once(
        s,
        ": metal-use-opt      ( -- ) mt-group-abort MT-KERN-OPT      mt-kernel-id ! ;\n",
        ": metal-use-opt      ( -- ) mt-group-abort MT-KERN-OPT      mt-kernel-id ! ;\n"
        ": metal-use-q8opt    ( -- ) mt-group-abort MT-KERN-Q8OPT    mt-kernel-id ! ;\n",
        "metal-use-q8opt")

    s = replace_once(
        s,
        "  0 mt-cpu-q8-calls !\n",
        "  0 mt-cpu-q8-calls !\n"
        "  0 mt-q8opt-decode-calls ! 0 mt-q8opt-r2b8-calls !\n"
        "  0 mt-q8opt-r4b4-calls ! 0 mt-q8opt-r4b8-calls ! 0 mt-q8opt-fallbacks !\n",
        "reset q8opt counters")

    s = replace_once(
        s,
        '  ."  dispatches: " mt-gpu-dispatches @ . cr\n',
        '  ."  dispatches: " mt-gpu-dispatches @ . cr\n'
        '  ."   Q8 opt dispatch: decode=" mt-q8opt-decode-calls @ .\n'
        '  ."  r2b8=" mt-q8opt-r2b8-calls @ .\n'
        '  ."  r4b4=" mt-q8opt-r4b4-calls @ .\n'
        '  ."  r4b8=" mt-q8opt-r4b8-calls @ .\n'
        '  ."  fallbacks=" mt-q8opt-fallbacks @ . cr\n',
        "metal-stats q8opt line")

    return s


def build_g4() -> str:
    s = BASE_G4.read_text()
    s = "\\ R003.G.2B generated production graph=4 module; do not edit by hand.\n" \
        "\\ Regenerate with experiments/r003g2b-metal-q8-projection-optimization/tools/assemble_production.py\n" + s
    s = replace_once(
        s,
        '  s" experiments/r003g2a-metal-parallel-vsum/metal/kernels.metal" load-shader\n',
        f'  s" {SHADER_REL}" load-shader\n',
        "graph4 shader path")
    s = replace_once(
        s,
        "  kid MT-KERN-OPT <> kid MT-KERN-OPT-F1 <> and kid MT-KERN-B1 <> and if false exit then\n",
        "  kid MT-KERN-OPT <> kid MT-KERN-OPT-F1 <> and kid MT-KERN-B1 <> and "
        "kid MT-KERN-Q8OPT <> and if false exit then\n",
        "graph4 eligibility")
    s = replace_once(
        s,
        "    B M mt-select-dispatch to tx to gy to gx to pipe\n",
        "    B M K mt-select-dispatch-k to tx to gy to gx to pipe\n",
        "graph4 dispatch call")
    return s


def main() -> int:
    files = {
        OUT_BACKEND: build_backend(),
        OUT_G4: build_g4(),
    }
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
