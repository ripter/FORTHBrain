#!/usr/bin/env python3
"""R003.G.2A — generate the production graph=4 attention Forth module from the
archived R003.F.4D module with the output-parallel strict vsum integration.

The archived R003.F.4D source is read-only. The generated file
`forth/metal-full-attention-parallel.fs` is checked in; `--check` verifies it
matches a fresh generation. `DEFAULT_VSUM_MODE` is 1 (optimized) after all mandatory
qualification/performance gates passed; 2 (incumbent) remains selectable.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "experiments/r003g2a-metal-parallel-vsum"
BASE = ROOT / "experiments/r003f4d-metal-full-attention/forth/metal-full-attention.fs"
OUT = EXP / "forth/metal-full-attention-parallel.fs"
DEFAULT_VSUM_MODE = "1"  # M5 gates passed: optimized default for graph=4 (incumbent remain selectable)


def replace_once(text: str, old: str, new: str, label: str) -> str:
    if text.count(old) != 1:
        raise RuntimeError(f"{label}: anchor count {text.count(old)} != 1")
    return text.replace(old, new, 1)


def build() -> str:
    s = BASE.read_text()
    s = "\\ R003.G.2A generated production graph=4 module; do not edit by hand.\n" \
        "\\ Regenerate with experiments/r003g2a-metal-parallel-vsum/tools/assemble_production.py\n" + s

    # 1. New selector/statistics variables and helpers.
    anchor = "Variable mt4-tap-splits 0 mt4-tap-splits !\n"
    new_block = anchor + f"""
Variable mt4-pipe-vsum-opt 0 mt4-pipe-vsum-opt !
Variable mt4-vsum-selector {DEFAULT_VSUM_MODE} mt4-vsum-selector !
Variable mt4-vsum-effective {DEFAULT_VSUM_MODE} mt4-vsum-effective !
Variable mt4-vsum-fallbacks 0 mt4-vsum-fallbacks !
Variable mt4-vsum-opt-calls 0 mt4-vsum-opt-calls !
Variable mt4-vsum-inc-calls 0 mt4-vsum-inc-calls !

1 constant MT4-VSUM-OPT
2 constant MT4-VSUM-INC
{DEFAULT_VSUM_MODE} constant MT4-VSUM-DEFAULT-MODE

: mt4-vsum-refresh-effective ( -- )
  mt4-vsum-selector @ MT4-VSUM-OPT = mt4-pipe-vsum-opt @ 0<> and
  if MT4-VSUM-OPT else MT4-VSUM-INC then mt4-vsum-effective ! ;

: mt4-vsum-opt-supported? ( B nh nkv hd -- flag )
  {{ B nh nkv hd }}
  hd 0> hd 65535 <= and
  B 0> and nh 0> and nkv 0> and
  nh nkv mod 0= and ;

: mt4-vsum-parse-env ( a u -- mode )
  {{ a u }}
  a u s" optimized" str= a u s" opt" str= or a u s" parallel" str= or
  a u s" perdim" str= or a u s" 1" str= or if MT4-VSUM-OPT exit then
  a u s" incumbent" str= a u s" inc" str= or a u s" original" str= or
  a u s" orig" str= or a u s" exact" str= or a u s" 0" str= or if MT4-VSUM-INC exit then
  a u s" auto" str= a u s" default" str= or if MT4-VSUM-DEFAULT-MODE exit then
  MT4-VSUM-DEFAULT-MODE ;

: mt4-vsum-env-init ( -- )
  MT4-VSUM-DEFAULT-MODE mt4-vsum-selector !
  s" FORTHBRAIN_METAL_VSUM" getenv dup 0= if
    2drop
  else
    mt4-vsum-parse-env mt4-vsum-selector !
  then
  mt4-vsum-selector @ mt4-vsum-effective ! ;

mt4-vsum-env-init

: metal-set-vsum-selector ( mode -- )
  {{ mode }}
  mode MT4-VSUM-OPT = mode MT4-VSUM-INC = or 0= if
    s" invalid vsum selector" exception throw
  then
  mode mt4-vsum-selector @ = if exit then
  mt-group-abort
  s" fb-invalidate" find-name ?dup if name>interpret catch drop then
  mode mt4-vsum-selector !
  mt4-vsum-refresh-effective ;

: metal-use-vsum-optimized ( -- ) MT4-VSUM-OPT metal-set-vsum-selector ;
: metal-use-vsum-incumbent ( -- ) MT4-VSUM-INC metal-set-vsum-selector ;
: metal-use-vsum-auto ( -- ) MT4-VSUM-DEFAULT-MODE metal-set-vsum-selector ;

: metal-vsum-selector$ ( -- a u )
  mt4-vsum-selector @ MT4-VSUM-OPT = if s" optimized" else s" incumbent" then ;

: metal-vsum-mode$ ( -- a u )
  mt4-enabled @ 0= if s" none" exit then
  mt4-vsum-effective @ MT4-VSUM-OPT = if s" optimized" else s" incumbent" then ;
"""
    s = replace_once(s, anchor, new_block, "vars/selector")

    # 2. Release new pipeline before releasing the shared library.
    s = replace_once(
        s,
        "  mt4-pipe-gate @ ?dup if fbm-release 0 mt4-pipe-gate ! then\n"
        "  mt4-pipe-vsum @ ?dup if fbm-release 0 mt4-pipe-vsum ! then\n",
        "  mt4-pipe-gate @ ?dup if fbm-release 0 mt4-pipe-gate ! then\n"
        "  mt4-pipe-vsum-opt @ ?dup if fbm-release 0 mt4-pipe-vsum-opt ! then\n"
        "  mt4-pipe-vsum @ ?dup if fbm-release 0 mt4-pipe-vsum ! then\n",
        "release pipelines")

    # 3. Pipeline helper for optional optimized pipeline, new shader, pipeline
    #    creation and effective refresh.
    s = replace_once(
        s,
        ": g4-make-pipeline ( device library name-a name-u -- pipe )\n"
        "  { dev lib na nu | zz }\n"
        "  na nu >z to zz\n"
        "  dev lib zz metal-pipeline\n"
        "  zz free drop ;\n",
        ": g4-make-pipeline ( device library name-a name-u -- pipe )\n"
        "  { dev lib na nu | zz }\n"
        "  na nu >z to zz\n"
        "  dev lib zz metal-pipeline\n"
        "  zz free drop ;\n"
        "\n"
        ": g4-try-make-pipeline ( device library name-a name-u -- pipe|0 )\n"
        "  { dev lib na nu | zz }\n"
        "  na nu >z to zz\n"
        "  dev lib zz ['] metal-pipeline catch\n"
        "  if 0 then\n"
        "  zz free drop ;\n",
        "pipeline helper")
    s = replace_once(
        s,
        '  s" experiments/r003f4d-metal-full-attention/metal/kernels.metal" load-shader\n',
        '  s" experiments/r003g2a-metal-parallel-vsum/metal/kernels.metal" load-shader\n',
        "shader path")
    s = replace_once(
        s,
        '  mt-device mt4-lib @ s" r4d_attn_vsum_f32_exact" g4-make-pipeline mt4-pipe-vsum !\n'
        '  mt-device mt4-lib @ s" r4d_attn_gate_sigmoid_mul_f32_exact" g4-make-pipeline mt4-pipe-gate !\n'
        "  zz free drop ;\n",
        '  mt-device mt4-lib @ s" r4d_attn_vsum_f32_exact" g4-make-pipeline mt4-pipe-vsum !\n'
        '  mt-device mt4-lib @ s" r4d_attn_vsum_f32_exact_perdim" g4-try-make-pipeline mt4-pipe-vsum-opt !\n'
        '  mt-device mt4-lib @ s" r4d_attn_gate_sigmoid_mul_f32_exact" g4-make-pipeline mt4-pipe-gate !\n'
        "  mt4-vsum-refresh-effective\n"
        "  zz free drop ;\n",
        "create optimized pipeline")

    # 4. Vsum dispatch with explicit selector, fallback, and counters.
    old_vsum = """\\ --- Strict V accumulation (exact f32 FMA chain) ---
: g4-rec-vsum ( ctx g4 pipe layer B L0 nh nkv hd qdim outslot -- )
  { ctx g4 pipe layer B L0 nh nkv hd qdim os | rm wm off groups }
  hd 63 + 64 / to groups
  g4 layer g4-layer-off to off
  ctx os gx-check-slot
  G4-BIT-PROBS g4-bit G4-BIT-KVV g4-bit or to rm
  os gx-bit to wm
  ctx rm wm gx-hazard-check
  ctx G4-OP-VSUM rm wm TIER-SCALAR B nh hd gx-log-op
  g4-params 64 0 fill
  g4 G4-OFF-PROBS + @ g4-h0
  g4 G4-OFF-KVV + @ g4-h1
  ctx os gx-slot-buf g4-h2
  0 g4-o0 off g4-o1 0 g4-o2
  B g4-p0! nh g4-p1! nkv g4-p2! hd g4-p3!
  qdim g4-p4! g4 G4-OFF-KVDIM + @ g4-p5!
  g4 G4-OFF-CAP + @ g4-p6! L0 g4-p7! groups g4-p8!
  ctx pipe g4-handles g4-offsets 3 g4-params 48
  groups B nh * 1 32 1 1 g4-encode ;
"""
    new_vsum = """\\ --- Strict V accumulation (exact f32 FMA chain; incumbent / output-parallel) ---
: (g4-rec-vsum-dispatch) ( ctx g4 pipe2 layer B L0 nh nkv hd qdim outslot mode -- )
  { ctx g4 pipe2 layer B L0 nh nkv hd qdim os mode | rm wm off groups }
  hd 63 + 64 / to groups
  g4 layer g4-layer-off to off
  ctx os gx-check-slot
  G4-BIT-PROBS g4-bit G4-BIT-KVV g4-bit or to rm
  os gx-bit to wm
  ctx rm wm gx-hazard-check
  ctx G4-OP-VSUM rm wm TIER-SCALAR B nh hd gx-log-op
  g4-params 64 0 fill
  g4 G4-OFF-PROBS + @ g4-h0
  g4 G4-OFF-KVV + @ g4-h1
  ctx os gx-slot-buf g4-h2
  0 g4-o0 off g4-o1 0 g4-o2
  B g4-p0! nh g4-p1! nkv g4-p2! hd g4-p3!
  qdim g4-p4! g4 G4-OFF-KVDIM + @ g4-p5!
  g4 G4-OFF-CAP + @ g4-p6! L0 g4-p7! groups g4-p8!
  ctx pipe2 g4-handles g4-offsets 3 g4-params 48
  mode MT4-VSUM-OPT = if hd else groups then
  B nh * 1 32 1 1 g4-encode
  mode MT4-VSUM-OPT = if 1 mt4-vsum-opt-calls +! else 1 mt4-vsum-inc-calls +! then ;

: g4-rec-vsum ( ctx g4 pipe layer B L0 nh nkv hd qdim outslot -- )
  { ctx g4 pipe layer B L0 nh nkv hd qdim os | eff usepipe }
  mt4-vsum-selector @ to eff
  eff MT4-VSUM-OPT = if
    B nh nkv hd mt4-vsum-opt-supported? 0= mt4-pipe-vsum-opt @ 0= or if
      MT4-VSUM-INC to eff
      1 mt4-vsum-fallbacks +!
    then
  else
    MT4-VSUM-INC to eff
  then
  eff mt4-vsum-effective !
  eff MT4-VSUM-OPT = if mt4-pipe-vsum-opt @ else pipe then to usepipe
  ctx g4 usepipe layer B L0 nh nkv hd qdim os eff (g4-rec-vsum-dispatch) ;
"""
    s = replace_once(s, old_vsum, new_vsum, "vsum dispatch")

    # 5. Selector participates in the state/execution signature.
    s = replace_once(
        s,
        "  mt4-old-exec-id execute 1 mt-hash-step $4d344431 mt-hash-step ;\n",
        "  mt4-old-exec-id execute 1 mt-hash-step mt4-vsum-selector @ mt-hash-step $4d344431 mt-hash-step ;\n",
        "exec-id")

    # 6. Statistics accessors.
    anchor_stats = ": mt4-stat-tap-splits ( -- n ) mt4-tap-splits @ ;\n"
    stats_block = anchor_stats + \
        ": mt4-stat-vsum-opt-calls ( -- n ) mt4-vsum-opt-calls @ ;\n" \
        ": mt4-stat-vsum-inc-calls ( -- n ) mt4-vsum-inc-calls @ ;\n" \
        ": mt4-stat-vsum-fallbacks ( -- n ) mt4-vsum-fallbacks @ ;\n" \
        ": mt4-stat-vsum-selector ( -- n ) mt4-vsum-selector @ ;\n" \
        ": mt4-stat-vsum-effective ( -- n ) mt4-vsum-effective @ ;\n"
    s = replace_once(s, anchor_stats, stats_block, "stats accessors")
    return s


def main() -> int:
    text = build()
    if "--check" in sys.argv:
        if not OUT.exists():
            print(f"MISSING {OUT}")
            return 1
        if OUT.read_text() != text:
            print(f"STALE {OUT}")
            return 1
        print(f"OK {OUT} sha256={hashlib.sha256(text.encode()).hexdigest()}")
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text)
    print(f"wrote {OUT} ({len(text)} bytes) sha256={hashlib.sha256(text.encode()).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
