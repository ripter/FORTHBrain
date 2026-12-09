# 010C.2.R — Conversation Compatibility Review

Independent review of the 010C.1 real-world SillyTavern conversation-compatibility
changes, verified at commit `9034adb6d423b924353e60c30b7811d1bd31f496`
(010C.1 landed at `da08d1fd6f5b9497caf06670e0d7bc3d8779b4d4`, previous
independently verified server commit `15bcc5a0b33c2812c3b1ad00d7dd47bfa702a1b8`).

All conversations and character cards used in this review are **synthetic**.
No owner character cards or conversations were inspected.

## 1. Scope of the change under review

`git diff 15bcc5a da08d1f` touches `src/chat-session.fs`, `src/qwen-chat.fs`,
`chat/smollm2.fs`, `chat/qwen35-0.8b.fs`, `chat/qwen38-27b.fs`,
`tools/server/api.fs`, `docs/sillytavern.md`, and adds
`tests/chat-compat-010c1.fs` plus `tests/test_server_compat_010c1.py`.

The root cause recorded in `experiments/010c1-conversation-compatibility/message-order-root-cause.md`
is confirmed by the diff:

* SillyTavern appends `{role:"system", content:"[Continue your last message without repeating its original content.]"}`
  **after** the edited assistant message (default `continue_prefill:false`), and
  splices Author's Notes / depth prompts / group nudges after user and assistant turns.
* The pre-change `chat-add` (`src/chat-session.fs`) and `qchat-add`
  (`src/qwen-chat.fs`) rejected any `role = 2` message once
  `chat-turn-count > 0`, and both imposed a fixed `1024`-byte / `8`-message
  ceiling on the leading system block.

## 2. Verified properties

### 2.1 Interspersed system/developer messages retain their intended positions

Verified independently by building a synthetic conversation with two
interspersed system turns and inspecting the produced ChatML byte stream
(`evidence/ser-interspersed-head.txt`, produced by
`evidence/serialization-probe.fs` with `--chat-serializer qwen38-27b`
semantics via `chat-select-id s" qwen38-27b"`).

Block order actually emitted (byte offsets):

| offset | block |
|---|---|
| 0 | `<|im_start|>system` — merged leading card (900 synthetic bytes) |
| 930 | `<|im_start|>user` — `U1` |
| 960 | `<|im_start|>assistant` — `A1` (with preserved `<think>` block) |
| **1014** | **`<|im_start|>system` — Continue nudge, in place after `A1`** |
| 1112 | `<|im_start|>user` — `U2` |
| 1142 | `<|im_start|>assistant` — `A2` |
| **1196** | **`<|im_start|>system` — Author's Note, in place after `A2`** |
| 1261 | `<|im_start|>user` — `U3` |
| 1291 | `<|im_start|>assistant` — generation prompt |

The interspersed turns are emitted in exact chronological order, are **not**
relocated into the leading block, and are **not** dropped. This matches the
corrected `chat-add`/`qchat-add` logic
(`role 2 = chat-turn-count @ 0= and` routes to the leading block only while no
turn exists; otherwise the message is stored in `chat-turn-recs` in order).

### 2.2 Leading system-message storage grows correctly

`chat-sys-grow-bytes` / `chat-sys-grow-msgs` (`src/chat-session.fs`) and
`qchat-sys-grow` (`src/qwen-chat.fs`) replace the fixed
`CHAT-SYS-CAP = 1024` / `QCHAT-SYS-CAP = 1024` / `CHAT-MAX-SYS-MESSAGES = 8`
constants with dynamically doubled heap buffers plus offset/length metadata
arrays. `chat/qwen38-27b.fs` now calls `qchat-sys-free` on both the success and
the `catch` path, closing a leak of the transient serializer view.

Independently verified (`evidence/dynamic-buffer-probe.fs`, group **D6**):
12 leading system/developer messages of 2000 bytes each (24 000 bytes total,
12 > the old 8-message cap, 2000 > the old 1024-byte cap) are stored and
serialized without error; `chat-system-count` reports 12; the built output
contains the leading content marker; `chat-build-alloc` succeeds;
`chat-clear` retains the leading prompt while `chat-init` releases it.

### 2.3 Existing validated ordinary conversation serialization is preserved

Strongest available check: a leading-only ordinary conversation was serialized
by the **pre-010C.1 baseline** (commit `15bcc5a`, extracted read-only with
`git archive` into `build/tmp/010c2r/scratch/baseline/`) and by **HEAD**, and
the outputs compared byte-for-byte.

```
SER_LEADING_LEN=1143                       (both trees)
baseline  sha256 3d312dec8af48d151d152ed67f8e585c02a912b3cb610474fd61e939c79410fb
HEAD      sha256 3d312dec8af48d151d152ed67f8e585c02a912b3cb610474fd61e939c79410fb
cmp: identical
```

The same probe confirms the behavioral delta is exactly the intended one: the
baseline **rejects** the interspersed conversation, HEAD serializes it
(1332 bytes).

### 2.4 Editing and Continue workflows function through the actual server

Independently reproduced against a live standalone server
(`evidence/server-compat-repro.py`, results in
`evidence/server-compat-repro.json`), Qwen3.5-0.8B engine with
`--chat-serializer qwen38-27b`, private port 53006 (the owner's server on
18632 was **not** touched):

| step | status | replay | reason | reused |
|---|---|---|---|---|
| 1 leading card (1384 B) + user | 200 | true | `empty-state` | 0 |
| 2 compatible append | 200 | **false** | `none` | **316** |
| 3 edit earlier user message | 200 | true | `prefix-mismatch` | 0 |
| **4 Continue after edited assistant (interspersed system)** | **200** | true | `prefix-mismatch` | 0 |
| 5 mid-history Author's Note (interspersed system) | 200 | true | `prefix-mismatch` | 0 |
| 6 oversized prompt | **400** `context_length_exceeded` | — | — | — |
| 7 short request after overflow | 200 | true | `prefix-mismatch` | 0 |

Step 4 is the exact workflow that failed before 010C.1 with
`"chat: system/developer message must be leading"`; it now completes and the
model continues the edited assistant text (`"ALPHA-EDITED, 1, 2"`).

### 2.5 Changed history triggers replay; compatible prefixes reuse state

Confirmed in the table above and independently at the engine layer
(`evidence/dirty-slot-probe.fs`, group **T7**):

* 200-token prompt then 250-token prompt with the first 200 tokens unchanged →
  `fb-last-full-replay? = false`, `fb-last-reused-tokens = 200`.
* editing token 5 of the same prompt → `fb-last-full-replay? = true`,
  reason `prefix-mismatch`.
* a 100-token request after a 250-token request → `fb-last-full-replay? = true`
  (`hlen > np` guard in `cgen-check-reuse`).

### 2.6 Model-specific serializer limitations are accurately documented

Reviewed against the code:

* `chat/qwen35-0.8b.fs` still rejects `chat-system-count 1 >`
  ("Qwen3.5 template does not accept multiple system messages"), still
  requires a user message, and still rejects assistant history containing
  `</think>`. The 010C.1 change correctly scoped the new interspersed
  `role = 2` branch so it does **not** relax any of those template limits.
* `chat/qwen38-27b.fs` and `chat/smollm2.fs` headers were updated to state
  that interspersed system/developer turns are supported.
* `docs/sillytavern.md` and `experiments/010c1-conversation-compatibility/serializer-compatibility.md`
  describe the supported subset. The documented limitation set matches the
  implemented guards.

## 3. Observations (non-blocking)

1. **`s" msg" exception throw` inside words with locals frames.** Gforth 1.0.2
   has a documented interaction between `throw` and large locals frames
   (`src/qwen35-block.fs` already carries a comment about it). In the
   *baseline* tree the pre-010C.1 `chat-add` guard
   (`s" chat: system/developer message must be leading" exception throw`)
   surfaced as a stack-underflow code (`-2077`) rather than the documented
   message when driven from this probe. The 010C.1 change removed that throw
   entirely, so the observed path no longer exists in HEAD. The remaining
   `s" chat: role must be user, assistant, or system/developer" exception throw`
   in HEAD's `chat-add` was not reached by any reviewed workflow; it is
   pre-existing and out of scope for this review.
2. **`0 chat-sys-msg-off !` / `n chat-sys-msg-n !` in `chat-system!`.**
   `chat-sys-msg-off` and `chat-sys-msg-n` are `Value`s holding the *base
   address* of the offset/length arrays, so these stores write element 0.
   The behavior is correct (element 0 is always offset 0 / length `n`), and
   `chat-sys-grow-msgs` guarantees a non-null base before the store, but the
   idiom is fragile and would break silently if the values were ever changed
   to plain variables. Recommend `0 to ...`-style or an explicit
   `cells + !` formulation in a future cleanup.

## 4. Conclusion

All 010C.1 conversation-compatibility claims required by this review are
independently confirmed. Ordinary leading-only serialization is byte-identical
to the pre-change baseline; interspersed system/developer turns are preserved in
exact chronological position; editing, Continue, Author's Note, prefix reuse and
replay all behave as documented through the real server.
