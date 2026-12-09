\ 010C.2.R — independent context-capacity contract verification.
\ Distinguishes advertised model context (GGUF metadata), implemented maximum
\ (arch-max-context), requested capacity, allocated capacity and populated
\ context; verifies the SmolLM2 4096 and Qwen 32768 ceilings, rejection
\ accuracy, and failed-allocation recovery.
\
\ File order matters: q35 words only exist after a qwen35 Brain is loaded, so
\ the q35-dependent sections are defined after the first qwen load.

require /Users/<user>/dev/FORTHBrain/forthbrain.fs

: check ( flag a u -- ) rot if 2drop else type cr -999 exception throw then ;
: m-qwen08 ( -- a u )
  s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" ;
: m-smol ( -- a u )
  s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" ;

: try-load ( pa pu cap -- code ) ['] fb-load catch >r 2drop drop r> ;
: try-cgen-alloc ( cap -- code ) ['] cgen-alloc catch >r drop r> ;

: report ( ta tu -- ) { ta tu } ta tu type
  ."  metadata=" fb-model-context .
  ."  max_supported=" fb-max-context .
  ."  allocated=" fb-context-capacity .
  ."  used=" fb-context-used .
  ."  loaded=" fb-loaded? if 1 else 0 then .
  ."  engine_bytes=" fb-model-bytes .
  cr ;

\ Make the qwen35 architecture package (and its q35 words) available.
m-qwen08 1024 fb-load
fb-close

\ ---------------------------------------------------------------------------
: c2-qwen-ceiling ( -- )
  m-qwen08 8192 fb-load
  s" [qwen-8192]" report
  fb-context-capacity 8192 = s" C2 qwen allocated 8192" check
  fb-max-context 32768 = s" C2 qwen implemented maximum 32768" check
  fb-model-context 262144 = s" C2 qwen advertised metadata 262144" check
  fb-max-context fb-model-context < s" C2 qwen implemented max below advertised" check
  fb-context-used 0= s" C2 qwen populated context 0" check
  arch-max-context 32768 = s" C2 qwen35 arch-max-context 32768" check
  arch-model-context 262144 = s" C2 qwen35 arch-model-context 262144" check
  m-qwen08 32768 fb-load
  s" [qwen-32768]" report
  fb-context-capacity 32768 = s" C2 qwen allocated 32768" check
  m-qwen08 32769 try-load { code }
  code 0<> s" C2 qwen 32769 rejected" check
  code error$ s" cgen: max-seq must be in [1, 32768]" str=
    s" C2 qwen 32769 diagnostic names the 32768 ceiling" check
  fb-loaded? 0= s" C2 qwen failed load leaves engine unloaded" check
  m-qwen08 4096 fb-load
  fb-loaded? s" C2 qwen recovers after rejection" check
  fb-context-capacity 4096 = s" C2 qwen recovery capacity 4096" check
  fb-close
  ." C2_OK=1" cr ;

\ ---------------------------------------------------------------------------
: c3-cgen-level-preservation ( -- )
  \ At the cgen layer a rejected capacity must preserve the live allocation.
  m-qwen08 4096 fb-load
  fb-context-capacity 4096 = s" C3 initial capacity 4096" check
  512 try-cgen-alloc { c0 }
  c0 0= s" C3 cgen accepts a smaller capacity" check
  fb-context-capacity 512 = s" C3 capacity changed to 512" check
  32769 try-cgen-alloc { c1 }
  c1 0<> s" C3 cgen rejects 32769" check
  c1 error$ s" cgen: max-seq must be in [1, 32768]" str=
    s" C3 cgen 32769 diagnostic" check
  fb-loaded? s" C3 cgen rejection preserved the loaded model" check
  fb-context-capacity 512 = s" C3 cgen rejection preserved allocated capacity" check
  0 try-cgen-alloc { c2 }
  c2 0<> s" C3 cgen rejects zero capacity" check
  fb-loaded? s" C3 zero-capacity rejection preserved the loaded model" check
  fb-context-capacity 512 = s" C3 zero-capacity rejection preserved capacity" check
  fb-close
  ." C3_OK=1" cr ;

\ ---------------------------------------------------------------------------
: c4-q35m-metadata-bound ( -- )
  \ q35m-alloc enforces the advertised metadata context, not the arch ceiling.
  m-qwen08 1024 fb-load
  300000 ['] q35m-alloc catch >r drop r> { code }
  code 0<> s" C4 q35m-alloc rejects capacity above metadata context" check
  ." C4 q35m-alloc diagnostic: " code error$ type cr
  fb-loaded? s" C4 q35m-alloc rejection preserved the loaded model" check
  fb-context-capacity 1024 = s" C4 q35m-alloc rejection preserved capacity" check
  fb-close
  ." C4_OK=1" cr ;

\ ---------------------------------------------------------------------------
: c5-allocation-arithmetic ( -- )
  m-qwen08 1024 fb-load
  fb-model-bytes { e1024 }
  fb-close
  m-qwen08 4096 fb-load
  fb-model-bytes { e4096 }
  fb-close
  m-qwen08 8192 fb-load
  fb-model-bytes { e8192 }
  fb-close
  e4096 e1024 > s" C5 engine bytes grow with capacity" check
  e8192 e4096 > s" C5 engine bytes grow again" check
  ." C5 engine_bytes 1024=" e1024 . ."  4096=" e4096 . ."  8192=" e8192 . cr
  \ KV bytes must be exactly n_full*cap*dim*4*2 + cap*8 + cap*4
  m-qwen08 4096 fb-load
  q35-kv-mem-bytes { kvb }
  q35-kv-cap 4096 = s" C5 kv capacity 4096" check
  q35-n-full @ q35-kv-dim-size * 4096 * 4 * 2 * 4096 cells + 4096 4 * +
    kvb = s" C5 KV allocation arithmetic exact" check
  ." C5 kv_mem_bytes=" kvb . cr
  fb-close
  ." C5_OK=1" cr ;

c2-qwen-ceiling
c3-cgen-level-preservation
c4-q35m-metadata-bound
c5-allocation-arithmetic
." CONTEXT_CONTRACT_QWEN_DONE" cr
bye
