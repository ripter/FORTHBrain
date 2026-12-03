\ Experiment 009HR.2 — dump portable recurrent kernels for independent oracle checks.
\
\ Reads Python-generated binary inputs, executes the portable FORTHBrain
\ boundaries, and writes concatenated results. No model is opened.
\
\ Environment:
\   FB_KIND   "delta" or "conv"
\   FB_IN     input directory
\   FB_OUT    output directory
\
\ delta inputs:  state0.f32 [nv,sk,sk]  q.f32 [steps,nk,sk]  k.f32 [steps,nk,sk]
\                v.f32 [steps,nv,sk]    decay.f64 [steps,nv]   beta.f32 [steps,nv]
\   env: FB_NV FB_NK FB_SK FB_STEPS
\   outputs: delta-states.f32 [(steps+1),nv,sk,sk]  delta-out.f32 [steps,nv,sk]
\
\ conv inputs:   hist0.f32 [cd,kk-1]  x.f32 [steps,cd]  w.f32 [cd,kk]
\   env: FB_CD FB_KK FB_STEPS
\   outputs: conv-out.f32 [steps,cd]  conv-hist.f32 [(steps+1),cd,kk-1]
\
\ Prints machine-readable KEY=value lines only.

require ../../../src/qwen35-recurrent.fs

Create sbuf 1024 allot
Variable sbuf-n 0 sbuf-n !
Variable rw-fd 0 rw-fd !

: env-required ( c-addr u -- addr len )
  getenv dup 0= if 2drop s" 009hr2: missing environment variable" exception throw then ;

: env-n ( c-addr u -- n )
  env-required 0 0 2swap >number 2drop drop ;

: path-reset ( -- ) 0 sbuf-n ! ;
: spath+ ( addr len -- ) { a u } a sbuf sbuf-n @ + u move  sbuf-n @ u + sbuf-n ! ;
: path-num ( n -- ) s>d <# #s #> spath+ ;
: path-slash ( -- ) s" /" spath+ ;
: path-name ( c-addr u -- addr len ) sbuf sbuf-n @ ;

: in-path ( c-addr u -- addr len )
  path-reset s" FB_IN" env-required spath+ path-slash spath+ path-name ;
: out-path ( c-addr u -- addr len )
  path-reset s" FB_OUT" env-required spath+ path-slash spath+ path-name ;

: read-named { a n pa pu } ( addr n c-addr u -- )
  pa pu in-path r/o open-file throw rw-fd !
  a n rw-fd @ read-file throw drop rw-fd @ close-file throw ;
: write-named { a n pa pu } ( addr n c-addr u -- )
  pa pu out-path w/o create-file throw rw-fd !
  a n rw-fd @ write-file throw rw-fd @ close-file throw ;

: run-delta ( -- )
  s" FB_NV" env-n { nv }
  s" FB_NK" env-n { nk }
  s" FB_SK" env-n { sk }
  s" FB_STEPS" env-n { steps }
  nv 0<= nk 0<= or sk 0<= or steps 0<= or if s" 009hr2: invalid delta dimensions" exception throw then
  nv sk * sk * 4 * allocate throw { state }
  steps nk * sk * 4 * allocate throw { qs }
  steps nk * sk * 4 * allocate throw { ks }
  steps nv * sk * 4 * allocate throw { vs }
  steps nv * 8 * allocate throw { ds }
  steps nv * 4 * allocate throw { bs }
  steps nv * sk * 4 * allocate throw { outs }
  1 steps + nv * sk * sk * 4 * allocate throw { states }
  state nv sk * sk * 4 * s" state0.f32" read-named
  qs steps nk * sk * 4 * s" q.f32" read-named
  ks steps nk * sk * 4 * s" k.f32" read-named
  vs steps nv * sk * 4 * s" v.f32" read-named
  ds steps nv * 8 * s" decay.f64" read-named
  bs steps nv * 4 * s" beta.f32" read-named
  state states nv sk * sk * 4 * move
  steps 0 do
    state
    qs i nk * sk * 4 * +
    ks i nk * sk * 4 * +
    vs i nv * sk * 4 * +
    ds i nv * 8 * +
    bs i nv * 4 * +
    outs i nv * sk * 4 * +
    nv nk sk ssm-delta-f32
    state states i 1+ nv * sk * sk * 4 * + nv sk * sk * 4 * move
  loop
  outs steps nv * sk * 4 * s" delta-out.f32" write-named
  states 1 steps + nv * sk * sk * 4 * s" delta-states.f32" write-named
  ." ORACLE_KIND=delta" cr ." ORACLE_STEPS=" steps . cr
  state free throw qs free throw ks free throw vs free throw
  ds free throw bs free throw outs free throw states free throw ;

: run-conv ( -- )
  s" FB_CD" env-n { cd }
  s" FB_KK" env-n { kk }
  s" FB_STEPS" env-n { steps }
  cd 0<= kk 0<= or steps 0<= or if s" 009hr2: invalid conv dimensions" exception throw then
  kk 1- { nh }
  cd nh * 4 * 1 max allocate throw { hist }
  cd nh * 4 * 1 max allocate throw { newhist }
  steps cd * 4 * allocate throw { xs }
  cd kk * 4 * allocate throw { ws }
  steps cd * 4 * allocate throw { outs }
  1 steps + cd * nh * 4 * 1 max allocate throw { hists }
  nh 0> if hist cd nh * 4 * s" hist0.f32" read-named then
  xs steps cd * 4 * s" x.f32" read-named
  ws cd kk * 4 * s" w.f32" read-named
  hist hists cd nh * 4 * move
  steps 0 do
    xs i cd * 4 * +
    hist
    outs i cd * 4 * +
    newhist
    ws cd kk ssm-conv-f32
    newhist hist cd nh * 4 * move
    newhist hists i 1+ cd * nh * 4 * + cd nh * 4 * move
  loop
  outs steps cd * 4 * s" conv-out.f32" write-named
  hists 1 steps + cd * nh * 4 * s" conv-hist.f32" write-named
  ." ORACLE_KIND=conv" cr ." ORACLE_STEPS=" steps . cr
  hist free throw newhist free throw xs free throw ws free throw outs free throw hists free throw ;

: env-dir-ok ( -- )
  s" FB_KIND" env-required 2dup s" delta" compare 0= if 2drop exit then
  s" conv" compare 0= if exit then
  s" 009hr2: FB_KIND must be delta or conv" exception throw ;

env-dir-ok
: dispatch ( -- )
  s" FB_KIND" env-required s" delta" compare 0= if run-delta else run-conv then ;
dispatch
." ORACLE_DONE" cr
." FINAL_DEPTH=" depth . cr
bye
