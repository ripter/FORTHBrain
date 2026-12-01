\ 009B — multi-turn history prefix and cached-vs-independent generation check.
require ../tools/cli/cli.fs
: .flag if 1 . else 0 . then ;
: .ids ( addr n -- ) 0 do dup i cells + @ . loop drop ;

Create saved-prompt 4096 cells allot
Variable saved-np
Create saved-cgen 16 cells allot
Variable saved-ngen
Variable prefix-ok
Variable cmp-ok

: prefix-matches? ( ids n -- flag )
  { ids n }
  true prefix-ok !
  fb-context-history { hist m }
  m n min { n }
  n 0 do ids i cells + @ hist i cells + @ <> if false prefix-ok ! unloop then loop
  prefix-ok @ ;
Variable cmp-a
Variable cmp-b
Variable cmp-n
Variable cmp-i
Variable cmp-ok
: compare-ids? ( a b n -- flag )
  cmp-n ! cmp-b ! cmp-a !
  true cmp-ok !
  0 cmp-i !
  begin cmp-i @ cmp-n @ < while
    cmp-a @ cmp-i @ cells + @  cmp-b @ cmp-i @ cells + @ <> if
      false cmp-ok !  cmp-n @ cmp-i !
    then
    cmp-i @ 1+ cmp-i !
  repeat
  cmp-ok @ ;
cli-init
cli-path cli-path-len @ cli-load
2 cli-max-tokens !
cli-apply-sampler
s" Say hi." cli-ask
s" What is the capital of France?" cli-ask
." TURNS=" chat-turns . cr
." ASSISTANT1=[" 1 chat-turn$ type ." ]" cr
." ASSISTANT2=[" 3 chat-turn$ type ." ]" cr
." PREFIX_NP=" cli-last-np @ . ." KV=" fb-context-used . ." PREFIX_MATCH=" cli-last-prompt cli-last-np @ prefix-matches? .flag cr
cli-last-prompt saved-prompt cli-last-np @ cells move
cli-last-np @ saved-np !
cgen-n-gen @ saved-ngen !
cgen-out-ids saved-cgen saved-ngen @ cells move
." SAVED_NP=" saved-np @ . ." CACHED_GEN=" saved-ngen @ . ." IDS=" saved-cgen saved-ngen @ .ids cr

." CONVERSATION_OK" cr
bye
