\ 009D — Qwen text-only chat serializer fixture driver.
require ../src/qwen-chat.fs
Create qout 32768 allot
Variable qn
: .hex-byte ( b -- ) dup 4 rshift dup 9 > if 55 + else 48 + then emit $0f and dup 9 > if 55 + else 48 + then emit ;
: .hex ( a n -- ) 0 ?do dup i + c@ .hex-byte loop drop ;
: show ( a u -- ) { la lu } qout 32768 qchat-build qn ! ." CASE=" la lu type ." LEN=" qn @ . ." HEX=" qout qn @ .hex cr ;
: run ( -- )
  qchat-init 2 s" You are helpful." qchat-add 2 s" Be concise." qchat-add
  0 s" Hello, 世界!" qchat-add 0 qchat-enable-thinking! s" sys2-nothink" show
  qchat-init 0 s" Hello, 世界!" qchat-add 0 qchat-enable-thinking! s" user-nothink" show
  qchat-init 1 qchat-enable-thinking! 0 qchat-reasoning-effort! 0 s" Hello" qchat-add s" think-xhigh" show
  qchat-init 1 qchat-enable-thinking! 1 qchat-reasoning-effort! 0 s" Hello" qchat-add s" think-medium" show
  qchat-init 1 qchat-enable-thinking! 2 qchat-reasoning-effort! 0 s" Hello" qchat-add s" think-low" show
  qchat-init 0 qchat-enable-thinking! 2 s" sys" qchat-add 0 s" u1" qchat-add 1 s" a1" qchat-add 0 s" u2" qchat-add s" multi" show
  qchat-init 0 qchat-enable-thinking! 0 qchat-preserve-thinking! 2 s" sys" qchat-add 0 s" u1" qchat-add 1 s" a1" qchat-add 0 s" u2" qchat-add s" multi-nopreserve" show
  qchat-init 0 qchat-enable-thinking! 2 s"  leading and trailing  " qchat-add 0 s"   hello   " qchat-add s" trim" show
  ;
run
bye
