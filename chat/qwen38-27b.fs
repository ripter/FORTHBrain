\ FORTHBrain Experiment 009G.1 — Qwen3.8-27B chat serializer adapter.
\
\ Selected only for the exact target chat template (9993 bytes, FNV-1a 32
\ 0x41e4534d). The validated text serializer itself remains in
\ src/qwen-chat.fs (Experiment 009D); this package adapts reusable session
\ state to it and registers it. No CLI dependency.
\
\ Supported: leading system/developer messages (merged), user, assistant,
\ and interspersed system/developer turns (emitted in-place as ChatML system
\ blocks), generation prompt, enable_thinking, reasoning_effort
\ (xhigh/medium/low), preserve_thinking. Unsupported requests throw.

require ../src/qwen-chat.fs

: chat-qwen38-27b-init ( -- )
  1 CHAT-SET-THINKING chat-setting!
  0 CHAT-SET-EFFORT chat-setting!
  1 CHAT-SET-PRESERVE chat-setting! ;

: (chat-qwen38-27b-build) ( dst max -- len )
  qchat-init
  CHAT-SET-THINKING chat-setting@ qchat-enable-thinking!
  CHAT-SET-EFFORT chat-setting@ qchat-reasoning-effort!
  CHAT-SET-PRESERVE chat-setting@ qchat-preserve-thinking!
  chat-system-count 0 ?do
    2 i chat-system-turn$ qchat-add
  loop
  chat-turns 0 ?do
    i chat-turn-role i chat-turn$ qchat-add
  loop
  qchat-build ;

: chat-qwen38-27b-build ( dst max -- len )
  \ Initialization, message mirroring and serialization share one cleanup
  \ region. A failure at any copy/serialization stage releases every
  \ formatter-private copy; the caller's destination buffer remains owned by
  \ the caller.
  ['] (chat-qwen38-27b-build) catch ?dup if
    >r qchat-clear qchat-sys-free r> throw
  then
  { len }
  \ qchat is a transient formatting view of the dynamic generic session.
  \ Release its copies immediately; the returned bytes live in the caller buffer.
  qchat-clear qchat-sys-free
  len ;

s" qwen38-27b"  ' chat-qwen38-27b-build  ' chat-qwen38-27b-init
  7 14 chat-register
