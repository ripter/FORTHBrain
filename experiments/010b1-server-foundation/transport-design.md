# 010B.1 — HTTP Transport Design (`tools/server/httpd.fs`)

## Scope

Minimal, single-process, serial HTTP/1.1 transport on loopback (`127.0.0.1` default) using Gforth 1.0.2's shipped `unix/socket.fs` and `unix/libc.fs`. Not a general-purpose web framework; no TLS, no keep-alive (`Connection: close` per request), no chunked request transfer encoding (`501 Not Implemented`).

## Transport Architecture

1. **Listener bind & accept**:
   - `fb-server-bind ( addr-a addr-u port -- lfd )`: configures `sockaddr-tmp` with `port+family` (`AF_INET`), defaults empty string / `"127.0.0.1"` / `"localhost"` to `$7f000001 htonl`, sets `SO_REUSEADDR`, binds, and returns `lfd`.
   - `fb-server-listen ( lfd backlog -- )`: `listen() ?ior`.
   - `fb-accept ( lfd -- cfd )`: polls `lfd` in 250ms slices via `fds!+` + `poll` so Gforth can process `SIGINT` (`-28`) cleanly between slices without hanging indefinitely in a blocking `accept()`. When `POLLIN` is ready, calls `lfd 0 0 accept()`.

2. **Socket Byte I/O**:
   - `fd-poll-in? ( sfd timeout-ms -- flag )`: waits up to `timeout-ms` for `POLLIN | POLLHUP | POLLERR`.
   - `fd-read-some ( sfd buf max timeout-ms -- n )`: waits with `fd-poll-in?`, then calls `read` (retrying on `EINTR`). Returns `>0` bytes read, `0` on EOF, `-1` on timeout, `-2` on error.
   - `fd-write-all ( sfd a u -- ok? )`: loops `write` until all `u` bytes are written (retrying `EINTR`), returning `false` on peer/write error.
   - `fd-disconnected? ( sfd -- flag )`: non-consuming disconnect probe (`poll` with `timeout=0`, then `recv(..., MSG_PEEK | MSG_DONTWAIT)` when `POLLIN` is set; EOF `0` or non-`EAGAIN`/`EINTR` error returns `true`).
   - `fd-drain-brief ( sfd -- )`: invoked only on error responses (`400`/`413`/`501`) before `fd-close`; performs bounded non-blocking `recv(..., MSG_DONTWAIT)` (up to 16 × 4 KiB chunks with 20ms poll) so unread client request-body bytes do not trigger a macOS kernel TCP `RST` that races with the client reading the HTTP error response.
   - `fd-close ( sfd -- )`: `close drop`.

3. **Request Parsing & Resource Limits**:
   - `HTTP-MAX-HDR-BYTES` = `32768` (32 KiB header cap → `"http: request headers too large"` → `413`).
   - `http-max-body` (default `1048576` = 1 MiB, wired from `cfg-body-limit` / `--body-limit`) → `"http: request body too large"` → `413`.
   - `http-read-timeout-ms` (default `30000` ms, wired from `cfg-timeout-ms` / `--request-timeout`) enforced via a monotonic `utime` deadline across header and body reads → `"http: client read timeout"` → `408`.
   - `http-read-request` validates a 3-token request line (`METHOD SP /target SP HTTP/1.x`), `Content-Length` integer syntax, explicit rejection of `Transfer-Encoding` (`501`), and wraps allocation in `catch` + `http-hdr-cleanup` so zero heap memory leaks on malformed or closed connections.

4. **Gforth 1.0.2 Discipline**:
   - No local variable named `fd` in any word touching `pollfd` fields (`fd`, `events`, `revents`), preventing struct-field shadowing.
   - Always use `fds!+` from `unix/libc.fs` to populate `pollfd`.
   - No `exit` inside `?do/loop` or `begin/while/repeat` without `unloop`.
