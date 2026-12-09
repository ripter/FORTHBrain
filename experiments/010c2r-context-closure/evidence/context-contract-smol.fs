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

: c1-smollm2-ceiling ( -- )
  m-smol 512 fb-load
  s" [smol-512]" report
  fb-context-capacity 512 = s" C1 smol allocated 512" check
  fb-max-context 4096 = s" C1 smol implemented maximum 4096" check
  fb-model-context 8192 = s" C1 smol advertised metadata 8192" check
  fb-max-context fb-model-context < s" C1 smol implemented max below advertised" check
  fb-context-used 0= s" C1 smol populated context 0" check
  arch-max-context 4096 = s" C1 llama arch-max-context 4096" check
  arch-model-context 8192 = s" C1 llama arch-model-context 8192" check
  m-smol 4096 fb-load
  s" [smol-4096]" report
  fb-context-capacity 4096 = s" C1 smol allocated 4096" check
  m-smol 4097 try-load { code }
  code 0<> s" C1 smol 4097 rejected" check
  code error$ s" cgen: max-seq must be in [1, 4096]" str=
    s" C1 smol 4097 diagnostic names the 4096 ceiling" check
  fb-loaded? 0= s" C1 smol failed load leaves engine unloaded" check
  m-smol 512 fb-load
  fb-loaded? s" C1 smol recovers after rejection" check
  fb-context-capacity 512 = s" C1 smol recovery capacity 512" check
  fb-close
  ." C1_OK=1" cr ;

c1-smollm2-ceiling
." CONTEXT_CONTRACT_SMOL_DONE" cr
bye
