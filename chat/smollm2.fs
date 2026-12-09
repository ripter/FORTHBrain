\ FORTHBrain Experiment 009G.1 — SmolLM2 ChatML serializer.
\
\ Selected only for the exact SmolLM2-135M-Instruct chat template
\ (368 bytes, FNV-1a 32 0x09739d7a). This package is loaded by
\ src/chat-session.fs; it does not depend on CLI code.
\
\ Template identity: chat/templates/smollm2.txt
\ Supported: leading system prompts (one block each) or the built-in default,
\ user, assistant, and interspersed system/developer turns, generation prompt.
\ Content is emitted verbatim, as in the template.

: chat-smollm2-default-system$ ( -- a u )
  s" You are a helpful AI assistant named SmolLM, trained by Hugging Face" ;

: chat-smollm2-role$ ( role -- a u )
  dup 0= if drop s" user" exit then
  dup 1 = if drop s" assistant" exit then
  2 = if s" system" exit then
  s" chat: invalid turn role" exception throw ;

: chat-smollm2-init ( -- )
  chat-smollm2-default-system$ chat-system! ;

: chat-smollm2-build ( dst max -- len )
  chat-out-begin
  chat-system-set? if
    chat-system-count 0 ?do
      s" <" chat-out! s" |im_start|>system" chat-out! chat-out-nl
      i chat-system-turn$ chat-out!
      s" <" chat-out! s" |im_end|>" chat-out! chat-out-nl
    loop
  else
    chat-turns 0> if
      s" <" chat-out! s" |im_start|>system" chat-out! chat-out-nl
      chat-smollm2-default-system$ chat-out!
      s" <" chat-out! s" |im_end|>" chat-out! chat-out-nl
    then
  then
  chat-turns 0 ?do
    s" <" chat-out! s" |im_start|>" chat-out!
    i chat-turn-role chat-smollm2-role$ chat-out!
    chat-out-nl
    i chat-turn$ chat-out!
    s" <" chat-out! s" |im_end|>" chat-out! chat-out-nl
  loop
  s" <" chat-out! s" |im_start|>assistant" chat-out! chat-out-nl
  chat-out-len@ ;

s" smollm2"  ' chat-smollm2-build  ' chat-smollm2-init
  0 1 chat-register
