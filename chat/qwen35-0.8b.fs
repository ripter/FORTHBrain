\ FORTHBrain Experiment 009G.1 — Qwen3.5-0.8B chat serializer.
\
\ Selected only for the exact Qwen3.5-0.8B chat template (7816 bytes, FNV-1a 32
\ 0x84b954b8). This is a distinct, smaller template than the Qwen3.8-27B one:
\ capability set is enable_thinking only (no reasoning_effort or
\ preserve_thinking).
\
\ Supported text subset:
\   - one leading system message (trimmed; omitted when none was supplied;
\     more than one leading system message is rejected because the template raises);
\   - user, assistant, and interspersed system/developer turns (trimmed;
\     interspersed system/developer turns emit in-place ChatML system blocks);
\   - generation prompt;
\   - enable_thinking on/off (template default is off).
\
\ Explicitly unsupported: tools/tool responses, image/video content, general
\ Jinja, assistant reasoning-content history (assistant text containing
\ </think> is rejected rather than silently reformatted), and a conversation
\ with no user message.

: chat-qwen08b-has-think-end? ( a n -- flag )
  s" </think>" search if 2drop true else 2drop false then ;

: chat-qwen08b-init ( -- )
  0 CHAT-SET-THINKING chat-setting! ;

: chat-qwen08b-build ( dst max -- len )
  { | lastu }
  chat-out-begin
  chat-system-count 1 > if
    s" chat: Qwen3.5 template does not accept multiple system messages" exception throw
  then
  chat-system-count 1 = if
    s" <" chat-out! s" |im_start|>system" chat-out! chat-out-nl
    0 chat-system-turn$ chat-trim chat-out!
    s" <" chat-out! s" |im_end|>" chat-out! chat-out-nl
  then
  -1 to lastu
  chat-turns 0 ?do
    i chat-turn-role 0= if i to lastu then
  loop
  lastu 0< if
    s" chat: Qwen3.5 template requires a user message" exception throw
  then
  chat-turns 0 ?do
    i chat-turn-role 0= if
      s" <" chat-out! s" |im_start|>user" chat-out! chat-out-nl
      i chat-turn$ chat-trim chat-out!
      s" <" chat-out! s" |im_end|>" chat-out! chat-out-nl
    else
      i chat-turn-role 2 = if
        s" <" chat-out! s" |im_start|>system" chat-out! chat-out-nl
        i chat-turn$ chat-trim chat-out!
        s" <" chat-out! s" |im_end|>" chat-out! chat-out-nl
      else
        i chat-turn$ chat-qwen08b-has-think-end? if
          s" chat: assistant reasoning-content history is not supported" exception throw
        then
        s" <" chat-out! s" |im_start|>assistant" chat-out! chat-out-nl
        i lastu > if
          s" <think" chat-out! s" >" chat-out! chat-out-nl
          chat-out-nl
          s" </think" chat-out! s" >" chat-out! chat-out-nl chat-out-nl
        then
        i chat-turn$ chat-trim chat-out!
        s" <" chat-out! s" |im_end|>" chat-out! chat-out-nl
      then
    then
  loop
  s" <" chat-out! s" |im_start|>assistant" chat-out! chat-out-nl
  CHAT-SET-THINKING chat-setting@ if
    s" <think" chat-out! s" >" chat-out! chat-out-nl
  else
    s" <think" chat-out! s" >" chat-out! chat-out-nl
    chat-out-nl
    s" </think" chat-out! s" >" chat-out! chat-out-nl chat-out-nl
  then
  chat-out-len@ ;

s" qwen35-0.8b"  ' chat-qwen08b-build  ' chat-qwen08b-init
  1 2 chat-register
