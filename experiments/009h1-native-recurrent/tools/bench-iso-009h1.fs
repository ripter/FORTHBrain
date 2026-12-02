require ../forthbrain.fs
require ../src/chat-session.fs
: mark ( -- u ) utime drop ;
: since ( u -- us ) utime drop swap - ;

s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" 64 fb-open
s" apple-arm64" backend-load drop
forthbrain-use-native

\ warm one token so q35r-b-* contain real layer-22 vectors
: warm ( -- ) 760 q35m-x q35m-embedding q35m-x q35m-y 0 0 q35r-block-token ;
q35m-x q35m-y 0 0 q35r-block-token

: iso-delta ( reps -- )
  { reps }
  22 0 q35r-state-ptr q35r-b-q q35r-b-k q35r-b-v q35r-b-decay q35r-b-beta q35r-b-attn q35r-n-v @ q35r-n-k @ q35r-s-k @
  mark reps 0 do
    22 0 q35r-state-ptr q35r-b-q q35r-b-k q35r-b-v q35r-b-decay q35r-b-beta q35r-b-attn q35r-n-v @ q35r-n-k @ q35r-s-k @
    op-ssm-delta
  loop since reps / ." DELTA_US=" . cr ;

: iso-conv ( reps -- )
  { reps }
  22 0 q35r-conv-ptr 0 s" ssm_conv1d.weight" q35-tid
  mark reps 0 do
    q35r-b-qkv 22 0 q35r-conv-ptr q35r-b-conv q35r-b-newhist
    0 s" ssm_conv1d.weight" q35-tid brain-tensor-data drop
    q35r-conv-dim @ q35r-kernel @ op-ssm-conv
  loop since reps / ." CONV_US=" . cr ;

\ Portable
' ssm-delta-f32 is op-ssm-delta
' ssm-conv-f32  is op-ssm-conv
." PORTABLE" cr
100 iso-delta
500 iso-conv

\ Native
forthbrain-use-native
." NATIVE" cr
1000 iso-delta
5000 iso-conv
fb-close
." ISO_DONE" cr
bye
