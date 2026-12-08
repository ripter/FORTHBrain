# 010B.1 — Libcc Interaction Assessment

## Investigation Summary

The 010B handoff (`experiments/010b-openai-compatible-server/HANDOFF.md` §4.1) reported that `brain-open`'s `mmap` breaks `poll(2)`, `recv(2)`, and `accept(2)` through Gforth's `libcc` bindings (`unix/socket.fs`, `unix/libc.fs`) in the same process. We treated this as an experimental observation and audited both the failing probes (`build/tmp/010b/evidence/`) and a controlled post-`brain-open` reproduction.

**Conclusion**: **Disproven.** Memory-mapping a GGUF model via `brain-open` does **not** break `libcc`, `accept()`, `poll()`, `recv()`, `read()`, or `write()`. Every failure reported in 010B was caused by Forth coding bugs in the probe scripts and early `httpd.fs` code.

## Controlled Post-`brain-open` Probe (`build/tmp/010b1/logs/libcc-probe.txt`)

After `s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" brain-open`, in the same Gforth process:
- `lfd 0 0 accept()` → `accept_cfd=8`
- `clifd s" HELLO" write` → `client_write=5`
- `cfd POLLIN tpfd fds!+ drop  tpfd 1 1000 poll` → `poll_ret=1 revents=1`
- `cfd tbuf 5 $82 recv` (`MSG_PEEK | MSG_DONTWAIT`) → `recv_peek=5 data=[HELLO]`
- `cfd tbuf 5 read` → `read_ret=5 data=[HELLO]`
- `clifd close drop` followed by `poll` and `recv(..., MSG_PEEK | MSG_DONTWAIT)` → `after_close_poll=1 revents=17 (POLLIN|POLLHUP) recv=0`
- `rc=0`.

## Forensic Root Causes of DeepSeek's 3 Failing Probes

1. **`poll` timeout after `brain-open` (`bd838e8:tools/server/httpd.fs`, `polldbg4.fs`, `polldbg6.fs`)**:
   - DeepSeek's `pfd-set ( fd events -- )` wrote `events` (`1`) into `pfd-buf fd` and `fd` into `pfd-buf events` (reversed stack order).
   - Before `brain-open`, the accepted socket fd happened to be `7` (odd, so bit 0 = `POLLIN` was set in `events` by accident!). After `brain-open` kept the GGUF fd open, the accepted socket fd shifted to `8` (even, bit 0 = `0`, so `POLLIN` was not set in `events`), causing `poll` to wait for zero events until timeout.
   - Additionally, naming a local `{ fd }` shadowed `pollfd`'s `fd` field word, causing `l!` to write to address `0x7` (`SIGSEGV`), which DeepSeek misattributed to `l!` faulting in words with locals.
2. **`recv` returning `EBADF` (`polldbg8.fs`)**:
   - Line 9 wrote `cfd one-byte 1 MSG_PEEK MSG_DONTWAIT recv` — omitting `or` between `MSG_PEEK` (`2`) and `MSG_DONTWAIT` (`128`), pushing 5 stack arguments instead of 4. `recv` received `fd = one-byte` (a heap pointer!) and returned `EBADF` (`errno = 9`).
3. **`accept()` returning `ENOSYS` (`polldbgB.fs`)**:
   - Line 7 wrote `0 0 lfd accept()` — reversing the `( socket sockaddr addrlen -- fd )` stack signature of `accept()`, passing `0` (`stdin`) as the socket fd and `lfd` as `addrlen`. On macOS, `errno = 38` is **`ENOTSOCK`** ("Socket operation on non-socket"), which DeepSeek misread as Linux `ENOSYS`.

## Disproven Gforth 1.0.2 Quirks (`HANDOFF.md` §4.3)

Empirically verified directly on `/Users/<user>/local/gforth-1.0.2/bin/gforth`:
- `10 20 nip .` → `20` (standard ANS Forth behavior, not reversed).
- `s\" hello" nip .` → `5` (escape-free `s\"` does not compile empty).
- `s"  " nip .` → `1` (single-space `s"  "` does not compile empty; `HANDOFF.md` had written `s" "` with zero spaces).
- `stdout flush-file` on piped output → returns `ior = 0` cleanly without faulting.
- Prepending `libgfsocket` in `tools/cli/ensure-gforth-libcc.sh` eliminates the `dlopen(...libgfsocket.so)` search warning.

## Remaining Uncertainty

None for the socket/`libcc` transport path. The historical wider-module `SIGILL` and intermittent parallel-worker mismatch remain separate engine items outside 010B.1 scope.
