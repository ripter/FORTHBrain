#!/usr/bin/env python3
"""R003.F.4A Phase B — Genuine 3-turn incremental continuation on 27B."""
from __future__ import annotations
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EV = EXP / "evidence"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL_27B = str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf")
R003E_WORKLOADS = ROOT / "experiments/r003e-metal-qwen27b/evidence/workloads.json"

FORTH_SCRIPT = r"""
require ../../../forthbrain.fs
: env-u ( a u def -- n )
  { a u def } a u getenv dup 0= if 2drop def exit then
  0 0 2swap >number nip 0= if d>s else 2drop def then ;
: opt-run ( a u -- ) find-name ?dup if name>interpret execute then ;
: dyn-xt ( a u -- xt ) find-name dup 0= if s" missing word" exception throw then name>interpret ;
: dyn-call0 ( a u -- v ) dyn-xt execute ;

4096 constant MAXT
Create base-p MAXT cells allot
Create hist-buf MAXT cells allot
Create follow-buf 64 cells allot
Variable base-n 0 base-n !
Variable hist-n 0 hist-n !
Variable follow-n 0 follow-n !

: load-ids ( pa pu dst maxc nvar -- )
  { pa pu dst maxc nv | fa fn pos ch val ind }
  0 nv !
  pa pu slurp-file to fn to fa
  0 to pos 0 to val 0 to ind
  begin pos fn < while
    fa pos + c@ to ch
    ch [char] 0 >= ch [char] 9 <= and if
      val 10 * ch [char] 0 - + to val 1 to ind
    else
      ind if nv @ maxc < if val dst nv @ cells + ! 1 nv +! then 0 to val 0 to ind then
    then
    pos 1+ to pos
  repeat
  ind if nv @ maxc < if val dst nv @ cells + ! 1 nv +! then then
  fa free throw ;

: append-tok ( tok -- )
  hist-n @ MAXT < if hist-buf hist-n @ cells + ! 1 hist-n +! else drop then ;
: append-gen ( ng -- )
  0 ?do i fb-last-token-id append-tok loop ;
: append-follow ( -- )
  follow-n @ 0 ?do follow-buf i cells + @ append-tok loop ;

: emit-turn ( lbl-a lbl-u ng -- )
  { la lu ng }
  cr la lu type ."  TURN lbl=" la lu type
  ."  prompt_n=" fb-last-prompt-tokens 0 .r
  ."  reused_n=" fb-last-reused-tokens 0 .r
  ."  new_n=" fb-last-new-prompt-tokens 0 .r
  ."  full_replay=" fb-last-full-replay? if 1 else 0 then 0 .r
  ."  prefill_us=" fb-last-prefill-us 0 .r
  ."  decode_us=" fb-last-decode-us 0 .r
  ."  gen_n=" ng 0 .r
  ."  cmd_bufs=" fb-last-gpu-cmd-buffers 0 .r
  ."  sync_waits=" fb-last-gpu-sync-waits 0 .r
  ."  chains=" fb-last-gpu-graph-chains 0 .r
  ."  saved_waits=" fb-last-gpu-graph-saved-waits 0 .r
  ."  ids=" ng 0 ?do i if [char] , emit then i fb-last-token-id 0 .r loop cr ;

: run-3turn-named ( gflag is-g1? -- )
  { gf isg1 | ng }
  gf if s" metal-use-graph-on" opt-run else s" metal-use-graph-off" opt-run then
  1 fb-set-state-reuse
  0 hist-n !
  base-n @ 0 ?do base-p i cells + @ append-tok loop
  fb-reset
  hist-buf hist-n @ 16 fb-generate-tokens to ng
  isg1 1 = if s" g0_t1" else s" g1_t1" then ng emit-turn
  ng append-gen  append-follow
  hist-buf hist-n @ 16 fb-generate-tokens-incremental to ng
  isg1 1 = if s" g0_t2" else s" g1_t2" then ng emit-turn
  ng append-gen  append-follow
  hist-buf hist-n @ 16 fb-generate-tokens-incremental to ng
  isg1 1 = if s" g0_t3" else s" g1_t3" then ng emit-turn ;


: main ( -- )
  { | ma mu pa pu fa fu }
  s" INC_MODEL" getenv to mu to ma
  s" INC_P1" getenv to pu to pa
  s" INC_FOLLOW" getenv to fu to fa
  pa pu base-p MAXT base-n load-ids
  fa fu follow-buf 64 follow-n load-ids
  ma mu 4096 fb-load
  10 fb-set-workers
  fb-use-metal
  10 s" forthbrain-parallel-r002-gemm" dyn-xt execute
  s" forthbrain-elem-on" opt-run
  s" mt-overlay-q8" opt-run
  s" metal-use-bf16-auto" opt-run
  32 fb-set-batch-size
  fb-sampler-greedy
  \ Warmup
  base-p 8 2 fb-generate-tokens drop
  fb-reset
  \ graph=0 3-turn
  0 1 run-3turn-named
  \ graph=1 3-turn
  1 2 run-3turn-named
  \ fresh replay of final turn-3 prompt on graph=0
  s" metal-use-graph-off" opt-run
  0 fb-set-state-reuse
  fb-reset
  s" fresh_t3" hist-buf hist-n @ 16 fb-generate-tokens emit-turn
  fb-close
  ." CLOSE live_bufs=" fb-gpu-live-buffers 0 .r ."  live_grps=" fb-gpu-live-groups 0 .r cr ;
main bye
"""


def parse_turn(line: str) -> dict:
    # format: <tag> TURN key=val ...
    tag, rest = line.split(" TURN ", 1)
    out = {"tag": tag.strip()}
    for tok in rest.strip().split():
        k, v = tok.split("=", 1)
        if k == "ids":
            out[k] = [int(x) for x in v.split(",") if x]
        else:
            try:
                out[k] = int(v)
            except ValueError:
                out[k] = v
    return out


def main() -> int:
    tmp = ROOT / "build/tmp/r003f4a"
    tmp.mkdir(parents=True, exist_ok=True)
    wl = json.loads(R003E_WORKLOADS.read_text())["workloads"]
    p1 = tmp / "inc-p1.ids"
    p1.write_text(" ".join(str(x) for x in wl["card185"]["token_ids"]) + "\n")
    fol = tmp / "inc-follow.ids"
    # 12 deterministic continuation user-turn tokens
    fol.write_text(" ".join(str(x) for x in wl["w3_short"]["token_ids"][:12]) + "\n")
    sc = tmp / "incremental-27b.fs"
    sc.write_text(FORTH_SCRIPT)

    env = os.environ.copy()
    env.update({
        "TMPDIR": str(tmp),
        "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "INC_MODEL": MODEL_27B,
        "INC_P1": str(p1),
        "INC_FOLLOW": str(fol),
    })
    proc = subprocess.run([GFORTH, str(sc)], cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=600)
    (EV / "incremental-27b.log").write_text(proc.stdout + "\n--- STDERR ---\n" + proc.stderr)
    if proc.returncode != 0:
        print(proc.stdout[-800:], proc.stderr[-800:])
        return 1

    turns = [parse_turn(ln) for ln in proc.stdout.splitlines() if " TURN " in ln]
    by_tag = {t["tag"]: t for t in turns}
    checks = {
        "g0_g1_t1_ids_eq": by_tag["g0_t1"]["ids"] == by_tag["g1_t1"]["ids"],
        "g0_g1_t2_ids_eq": by_tag["g0_t2"]["ids"] == by_tag["g1_t2"]["ids"],
        "g0_g1_t3_ids_eq": by_tag["g0_t3"]["ids"] == by_tag["g1_t3"]["ids"],
        "g1_t3_eq_fresh": by_tag["g1_t3"]["ids"] == by_tag["fresh_t3"]["ids"],
        "g1_t2_reused_gt0": by_tag["g1_t2"]["reused_n"] > 0 and by_tag["g1_t2"]["full_replay"] == 0,
        "g1_t3_reused_gt0": by_tag["g1_t3"]["reused_n"] > 0 and by_tag["g1_t3"]["full_replay"] == 0,
    }
    res = {
        "all_pass": all(checks.values()),
        "checks": checks,
        "turns": turns,
    }
    (EV / "incremental-27b.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"INCREMENTAL_27B all_pass={res['all_pass']} checks={checks}")
    for t in turns:
        print(f"  {t['tag']:10s} p={t['prompt_n']} reused={t['reused_n']} new={t['new_n']} "
              f"pf_ms={t['prefill_us']/1e3:.1f} dc_ms={t['decode_us']/1e3:.1f} "
              f"cmd={t['cmd_bufs']} ch={t['chains']} sv={t['saved_waits']}")
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
