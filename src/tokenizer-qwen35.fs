\ FORTHBrain Experiment 009D — Qwen35 pre-tokenizer implementation.
\ Loaded on demand by tok-init when tokenizer.ggml.pre=qwen35.
\ Requires src/tokenizer.fs to be loaded first.

: qwen-lm? ( fl -- flag ) dup UC-LET and swap UC-MARK and or 0<> ;
: qwen-non-lmn? ( fl -- flag )
  dup UC-WS and 0<> if drop false exit then
  dup UC-LET and 0<> if drop false exit then
  dup UC-MARK and 0<> if drop false exit then
  UC-NUM and 0<> if false else true then ;
: qwen-prefix? ( cp fl -- flag )
  { cp fl }
  cp 10 = cp 13 = or if false exit then
  fl UC-LET and 0<> if false exit then
  fl UC-NUM and 0<> if false exit then
  true ;
: ascii-lower ( c -- c' ) dup [char] A >= over [char] Z <= and if 32 + then ;
: qwen-nl? ( cp -- flag ) dup 10 = swap 13 = or ;

: qwen-letter-end { pos s1 | cp fl q }
  pos s1 pt-get-cp to cp
  pos s1 pt-get-fl to fl
  fl qwen-lm? if
    pos 1+ to q
    begin q s1 < q s1 pt-get-fl qwen-lm? and while q 1+ to q repeat
    q exit
  then
  cp fl qwen-prefix? if
    pos 1+ s1 < if
      pos 1+ s1 pt-get-fl qwen-lm? if
        pos 2 + to q
        begin q s1 < q s1 pt-get-fl qwen-lm? and while q 1+ to q repeat
        q exit
      then
    then
  then
  -1 ;

: qwen-contraction-end { pos s1 | c1 c2 }
  pos s1 pt-get-cp [char] ' <> if -1 exit then
  pos 1+ s1 >= if -1 exit then
  pos 1+ s1 pt-get-cp ascii-lower to c1
  c1 [char] s = c1 [char] t = or c1 [char] m = or c1 [char] d = or if
    pos 2 + exit
  then
  pos 2 + s1 >= if -1 exit then
  pos 2 + s1 pt-get-cp ascii-lower to c2
  c1 [char] r = c2 [char] e = and
  c1 [char] v = c2 [char] e = and or
  c1 [char] l = c2 [char] l = and or if
    pos 3 + exit
  then
  -1 ;

: qwen-nonword-end { pos s1 | cp fl q }
  pos s1 pt-get-cp to cp
  pos s1 pt-get-fl to fl
  cp 32 = if
    pos 1+ s1 < if
      pos 1+ s1 pt-get-fl qwen-non-lmn? if
        pos 1+ to q
        begin q s1 < q s1 pt-get-fl qwen-non-lmn? and while q 1+ to q repeat
        begin q s1 < q s1 pt-get-cp qwen-nl? and while q 1+ to q repeat
        q exit
      then
    then
    -1 exit
  then
  fl qwen-non-lmn? if
    pos 1+ to q
    begin q s1 < q s1 pt-get-fl qwen-non-lmn? and while q 1+ to q repeat
    begin q s1 < q s1 pt-get-cp qwen-nl? and while q 1+ to q repeat
    q exit
  then
  -1 ;

: qwen-ws-end { pos s1 | q lastnl cp }
  pos to q
  pos to lastnl
  begin q s1 < q s1 pt-get-fl UC-WS and 0<> and while
    q s1 pt-get-cp to cp
    cp 10 = cp 13 = or if q to lastnl then
    q 1+ to q
  repeat
  lastnl pos > if lastnl 1+ else
    q s1 = if q else
      q pos - 1 > if q 1- else q then
    then
  then ;

: tok-pretok-qwen35-span { base s0 s1 | pos e }
  s0 to pos
  begin pos s1 < while
    pos s1 qwen-contraction-end dup 0>= if
      to e base pos e pt-emit-range e to pos
    else
      drop
      pos s1 qwen-letter-end dup 0>= if
        to e base pos e pt-emit-range e to pos
      else
        drop
        pos s1 pt-get-fl UC-NUM and 0<> if
          base pos pos 1+ pt-emit-range
          pos 1+ to pos
        else
          pos s1 qwen-nonword-end dup 0>= if
            to e base pos e pt-emit-range e to pos
          else
            drop
            pos s1 qwen-ws-end to e
            base pos e pt-emit-range
            e to pos
          then
        then
      then
    then
  repeat ;

: tok-encode-raw-span-qwen35 { base len | ncp cp p e run-s pn }
  len 0<= if exit then
  len TOK-MAX-INPUT > if s" tok: input span exceeds TOK-MAX-INPUT" exception throw then
  0 to ncp
  base to p
  base len + to e
  begin p e < while
    p base - pt-off ncp 4 * + l!
    p e utf8-decode to pn to cp
    cp pt-cp ncp 4 * + l!
    cp ucp-flags pt-fl ncp + c!
    pn base - pt-end ncp 4 * + l!
    pn to p
    ncp 1+ to ncp
  repeat
  0 to run-s
  ncp 0 do
    pt-fl i + c@ UC-NUM and 0<> if
      run-s i < if base run-s i tok-pretok-qwen35-span then
      base i i 1+ tok-pretok-qwen35-span
      i 1+ to run-s
    then
  loop
  run-s ncp < if base run-s ncp tok-pretok-qwen35-span then ;


' tok-encode-raw-span-qwen35 is tok-encode-raw-span-mode
