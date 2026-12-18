#!/usr/bin/env python3
"""FORTHBrain 010B.2 — Synthetic fixture tests for SSE UTF-8, stop sequences,
diagnostic-prefix pinning, post-header SSE errors, and Forth stack balance."""
from __future__ import annotations

import json
import os
import socket
import subprocess
import threading
import unittest
from pathlib import Path
import sys as _fb_sys
if str(Path(__file__).resolve().parents[1]) not in _fb_sys.path:
    _fb_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import fb_config


ROOT = Path(__file__).resolve().parent.parent
GFORTH = fb_config.resolve_gforth(fast=False)


def _gforth_env() -> dict[str, str]:
    env = os.environ.copy()
    env["FORTHBRAIN_LIBDIR"] = "build"
    env["XDG_CACHE_HOME"] = str(ROOT / "build" / "gforth-cache-010b")
    env["TERM"] = "dumb"
    return env


def _run_gforth(forth_code: str, timeout: float = 20.0) -> str:
    proc = subprocess.run(
        [GFORTH, "-e", forth_code],
        cwd=ROOT,
        env=_gforth_env(),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"gforth exited {proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout


def _parse_sse_events(raw_http: bytes) -> tuple[str, list[dict | str]]:
    text = raw_http.decode("utf-8", errors="strict")
    if "\r\n\r\n" in text:
        head, body = text.split("\r\n\r\n", 1)
    else:
        head, body = "", text
    events: list[dict | str] = []
    for frame in body.split("\r\n\r\n"):
        frame = frame.strip()
        if not frame:
            continue
        if frame.startswith("data: "):
            payload = frame[6:]
            if payload == "[DONE]":
                events.append("[DONE]")
            else:
                events.append(json.loads(payload))
    return head, events


def _run_with_capture_socket(forth_builder) -> tuple[str, bytes]:
    """Listen on a loopback port, run Gforth connecting to it, and return (stdout, captured_bytes)."""
    received = bytearray()
    err_box: list[BaseException] = []
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    srv.settimeout(15.0)
    port = srv.getsockname()[1]

    def _accept_loop():
        try:
            conn, _ = srv.accept()
            with conn:
                conn.settimeout(15.0)
                while True:
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    received.extend(chunk)
        except BaseException as exc:
            err_box.append(exc)
        finally:
            srv.close()

    t = threading.Thread(target=_accept_loop, daemon=True)
    t.start()
    try:
        stdout = _run_gforth(forth_builder(port))
    finally:
        t.join(timeout=10.0)
    if err_box:
        raise err_box[0]
    return stdout, bytes(received)


def _forth_connect_snippet(port: int) -> str:
    return f"""
: connect-cap ( -- sfd )
  {port} AF_INET port+family
  $7f000001 htonl sockaddr-tmp sin_addr l!
  new-socket dup ?ior {{ s }}
  s sockaddr-tmp sockaddr_in4 connect ?ior
  s ;
"""


def _bytes_to_forth_feed(data: bytes) -> str:
    return " ".join(f"{b} tok-stream-feed-byte" for b in data)


def _forth_s_lit(s: str) -> str:
    out = []
    for b in s.encode("utf-8"):
        if b == 34:
            out.append('\\"')
        elif b == 92:
            out.append("\\\\")
        elif b == 10:
            out.append("\\n")
        elif b == 13:
            out.append("\\r")
        elif 32 <= b < 127:
            out.append(chr(b))
        else:
            out.append(f"\\x{b:02x}")
    return f's\\" {"".join(out)}"'


class TestServerStreamingFixtures010B2(unittest.TestCase):
    utf8_evidence: list[dict] = []
    stop_evidence: list[dict] = []

    @classmethod
    def tearDownClass(cls):
        ev_dir = os.environ.get("FORTHBRAIN_FIXTURE_EVIDENCE_DIR")
        if ev_dir:
            d = Path(ev_dir)
            d.mkdir(parents=True, exist_ok=True)
            if cls.utf8_evidence:
                (d / "utf8-validation.json").write_text(json.dumps({
                    "assignment": "010B.2",
                    "total_cases": len(cls.utf8_evidence),
                    "passed": sum(1 for c in cls.utf8_evidence if c["passed"]),
                    "cases": cls.utf8_evidence,
                }, indent=2) + "\n")
            if cls.stop_evidence:
                (d / "stop-sequence-validation.json").write_text(json.dumps({
                    "assignment": "010B.2",
                    "total_cases": len(cls.stop_evidence),
                    "passed": sum(1 for c in cls.stop_evidence if c["passed"]),
                    "cases": cls.stop_evidence,
                }, indent=2) + "\n")

    def _run_synthetic_pair(self, chunks_bytes: list[bytes], stops: list[str], use_finish: bool = True) -> dict:
        """Run one synthetic byte-chunk sequence through tok-stream + gq-emit in BOTH streaming and non-streaming modes."""
        stops_setup = ["0 gq-nstops !  0 gq-max-stop-len !"]
        for idx, st in enumerate(stops):
            lit = _forth_s_lit(st)
            stops_setup.append(
                f"{lit} {{ sa{idx} su{idx} }} sa{idx} gq-stop-a {idx} cells + ! su{idx} gq-stop-n {idx} cells + ! "
                f"su{idx} gq-max-stop-len @ > if su{idx} gq-max-stop-len ! then"
            )
        if stops:
            stops_setup.append(f"{len(stops)} gq-nstops !")

        feed_calls = "\n  ".join(_bytes_to_forth_feed(ch) for ch in chunks_bytes)
        end_word = "tok-stream-finish" if use_finish else "tok-stream-flush"

        def _build(port: int) -> str:
            return f"""
require tools/server/api.fs
{_forth_connect_snippet(port)}
: setup-case ( sfd stream? -- )
  gq-stream !
  gq-fd !
  ['] gq-emit is tok-emit-fn
  s" smollm2" dup cfg-alias-len ! cfg-alias swap move
  gq-make-id
  1700000000 gq-created !
  0 gq-stop-requested !
  0 gq-stop-at !
  0 gq-transport-dead !
  0 gq-flushed !
  0 gq-search-from !
  gq-out sbuf-reset
  {" ".join(stops_setup)} ;
: feed-all ( -- )
  tok-stream-reset
  {feed_calls}
  {end_word}
  gq-flush-tail ;
: emit-hex-bytes ( a u -- )
  {{ a u }}
  u 0 ?do
    a i + c@ dup 4 rshift dup 10 < if [char] 0 + else 10 - [char] a + then emit
    15 and dup 10 < if [char] 0 + else 10 - [char] a + then emit
  loop ;
: run-all ( -- )
  connect-cap {{ s1 }}
  s1 1 setup-case
  s1 sse-head drop
  s1 gq-sse-role drop
  feed-all
  gq-stop-requested @ .\" STREAM_STOP=\" 0 .r cr
  s\" stop\" gq-sse-final drop
  s1 sse-done drop
  s1 fd-close
  0 0 setup-case
  feed-all
  gq-out sbuf-len@ {{ olen }}
  gq-stop-requested @ if gq-stop-at @ olen min to olen then
  .\" NONSTREAM_HEX=\" gq-out sbuf-a@ olen emit-hex-bytes cr
  .\" DEPTH=\" depth 0 .r .\"  FDEPTH=\" fdepth 0 .r cr ;
run-all
bye
"""
        stdout, raw = _run_with_capture_socket(_build)
        self.assertIn("DEPTH=0 FDEPTH=0", stdout)
        nonstream_hex = ""
        stream_stop = 0
        for ln in stdout.splitlines():
            if ln.startswith("NONSTREAM_HEX="):
                nonstream_hex = ln.split("=", 1)[1].strip()
            elif ln.startswith("STREAM_STOP="):
                stream_stop = int(ln.split("=", 1)[1].strip())
        nonstream_text = bytes.fromhex(nonstream_hex).decode("utf-8", errors="strict")

        head, events = _parse_sse_events(raw)
        self.assertIn("HTTP/1.1 200 OK", head)
        self.assertIn("Content-Type: text/event-stream", head)
        self.assertEqual(events[-1], "[DONE]")
        content_chunks = [
            ev["choices"][0]["delta"]["content"]
            for ev in events[:-1]
            if isinstance(ev, dict) and ev["choices"] and "content" in ev["choices"][0]["delta"]
        ]
        # Verify every single SSE content delta is valid UTF-8 on its own
        for ch in content_chunks:
            ch.encode("utf-8").decode("utf-8", errors="strict")
        stream_text = "".join(content_chunks)
        return {
            "stream_text": stream_text,
            "nonstream_text": nonstream_text,
            "chunks": content_chunks,
            "stream_stop": stream_stop != 0,
            "event_count": len(events),
        }

    def test_utf8_boundaries_and_escaping(self):
        cases = [
            ("ascii_plain", [b"Hello, ", b"world!"], [], "Hello, world!"),
            ("multibyte_caf_e", [b"caf", b"\xc3", b"\xa9"], [], "café"),
            ("chinese_split_bytes", [b"\xe4", b"\xbd", b"\xa0", b"\xe5\xa5", b"\xbd\xe4", b"\xb8\x96\xe7\x95\x8c"], [], "你好世界"),
            ("emoji_4byte_split", [b"hi ", b"\xf0", b"\x9f", b"\x9a", b"\x80", b"\xf0\x9f", b"\x98\x80!"], [], "hi 🚀😀!"),
            ("chinese_with_stop_holdback", [b"\xe4\xbd\xa0", b"\xe5\xa5\xbd", b"ST", b"OP", b"trailing"], ["STOP"], "你好"),
            ("chinese_prefix_cut_before_stop", [b"\xe4\xbd\xa0", b"S", b"\xe5\xa5\xbd"], ["STOP"], "你S好"),
            ("incomplete_trailing_2byte", [b"ok", b"\xe4\xbd"], [], "ok"),
            ("incomplete_trailing_4byte", [b"hi", b"\xf0\x9f\x9a"], [], "hi"),
            ("json_escapes_in_text", [b'a"b\\c\nd\re\tf\x01'], [], 'a"b\\c\nd\re\tf\x01'),
        ]
        for name, chunks, stops, expected in cases:
            with self.subTest(case=name):
                res = self._run_synthetic_pair(chunks, stops, use_finish=True)
                self.assertEqual(res["stream_text"], expected, f"{name}: {res}")
                self.assertEqual(res["nonstream_text"], expected, f"{name}: {res}")
                self.assertEqual(res["stream_text"], res["nonstream_text"])
                type(self).utf8_evidence.append({
                    "case": name,
                    "expected": expected,
                    "stream_text": res["stream_text"],
                    "nonstream_text": res["nonstream_text"],
                    "chunks": res["chunks"],
                    "passed": True,
                })

    def test_stop_sequences_all_boundaries(self):
        cases = [
            ("single_stop", [b"alpha ", b"beta", b" END", b" gamma"], ["END"], "alpha beta ", True),
            ("at_beginning", [b"ENDmore"], ["END"], "", True),
            ("utf8_at_end", [b"X\xe2", b"\x82", b"\xac!"], ["€!"], "X", True),
            ("multiple_stops_earliest_wins", [b"one STOP two END"], ["END", "STOP"], "one ", True),
            ("inside_single_token", [b"hello END world"], ["END"], "hello ", True),
            ("spanning_token_boundaries", [b"hel", b"lo E", b"ND!"], ["END"], "hello ", True),
            ("spanning_chunk_holdback", [b"abc", b"deS", b"TO", b"Pxyz"], ["STOP"], "abcde", True),
            ("overlapping_suffix_bc_vs_abc", [b"x", b"a", b"b", b"c", b"y"], ["bc", "abc"], "x", True),
            ("overlapping_tie_ab_vs_abc", [b"x", b"a", b"b", b"c", b"y"], ["ab", "abc"], "x", True),
            ("partial_prefix_at_eof", [b"hello ", b"ST"], ["STOP"], "hello ST", False),
            ("single_char_stop", [b"hi", b"!", b"after"], ["!"], "hi", True),
        ]
        for name, chunks, stops, expected, expect_stopped in cases:
            with self.subTest(case=name):
                res = self._run_synthetic_pair(chunks, stops, use_finish=True)
                self.assertEqual(res["stream_text"], expected, f"{name}: {res}")
                self.assertEqual(res["nonstream_text"], expected, f"{name}: {res}")
                self.assertEqual(res["stream_stop"], expect_stopped, f"{name}: {res}")
                for st_s in stops:
                    if expect_stopped and expected == "":
                        pass
                    self.assertNotIn(st_s, res["stream_text"])
                type(self).stop_evidence.append({
                    "case": name,
                    "stops": stops,
                    "expected": expected,
                    "stream_text": res["stream_text"],
                    "nonstream_text": res["nonstream_text"],
                    "stopped": res["stream_stop"],
                    "chunks": res["chunks"],
                    "passed": True,
                })

    def test_diagnostic_prefix_pinning(self):
        forth = r'''
require tools/server/api.fs
: check-diag ( a u expected -- )
  { exp }
  api-map-diag dup exp <> if
    ." MISMATCH got=" . ." expected=" exp . cr 1 (bye)
  then drop ;
: run-diag-checks ( -- )
  s" model loading: bad file"       503 check-diag
  s" chat: bad role"                400 check-diag
  s" tok: overflow"                 400 check-diag
  s" cgen: capacity"                400 check-diag
  s" engine: load first"            400 check-diag
  s" sampler: bad temp"             400 check-diag
  s" brain: mmap fail"              500 check-diag
  s" arch: bad tensor"              400 check-diag
  s" ml: invalid state"             500 check-diag
  s" json: unexpected"              400 check-diag
  s" server: unknown opt"           400 check-diag
  s" http: request body too large"  413 check-diag
  s" http: request headers too large" 413 check-diag
  s" http: chunked transfer encoding" 501 check-diag
  s" http: client read timeout"     408 check-diag
  s" http: malformed request line"  400 check-diag
  s" unclassified failure"          500 check-diag
  ." DIAG_OK DEPTH=" depth 0 .r ."  FDEPTH=" fdepth 0 .r cr ;
run-diag-checks
bye
'''
        out = _run_gforth(forth)
        self.assertIn("DIAG_OK DEPTH=0 FDEPTH=0", out)

    def test_post_header_sse_error_does_not_emit_second_http_header(self):
        def _build(port: int) -> str:
            return f"""
require tools/server/api.fs
{_forth_connect_snippet(port)}
: fail-after-headers ( -- )
  1 gq-headers-sent !
  gq-fd @ sse-head drop
  gq-fd @ gq-sse-role drop
  s" cgen: simulated mid-stream failure" exception throw ;
: run-post-err ( -- )
  connect-cap {{ sfd }}
  sfd gq-fd !
  s" smollm2" dup cfg-alias-len ! cfg-alias swap move
  gq-make-id
  1700000000 gq-created !
  0 gq-transport-dead !
  0 gq-headers-sent !
  gq-samp-snapshot
  ['] fail-after-headers catch {{ errc }}
  gq-samp-restore
  errc 0<> if
    gq-headers-sent @ if
      errc error$ {{ ea eu }}
      sfd ea eu s" engine_error" gq-sse-error drop
    then
  then
  sfd fd-close
  ." POST_ERR_OK DEPTH=" depth 0 .r ."  FDEPTH=" fdepth 0 .r cr ;
run-post-err
bye
"""
        stdout, raw = _run_with_capture_socket(_build)
        self.assertIn("POST_ERR_OK DEPTH=0 FDEPTH=0", stdout)
        text = raw.decode("utf-8")
        self.assertEqual(text.count("HTTP/1.1 "), 1)
        head, events = _parse_sse_events(raw)
        self.assertIn("HTTP/1.1 200 OK", head)
        self.assertEqual(events[-1], "[DONE]")
        err_events = [ev for ev in events[:-1] if isinstance(ev, dict) and "error" in ev]
        self.assertEqual(len(err_events), 1)
        self.assertIn("simulated mid-stream failure", err_events[0]["error"]["message"])

    def test_executable_stack_balance_across_helpers(self):
        forth = r'''
require tools/server/api.fs
: check-stacks ( -- )
  depth 0<> fdepth 0<> or if ." NONZERO_INIT" cr 1 (bye) then
  gq-out sbuf-reset
  0 gq-flushed !  0 gq-nstops !  0 gq-max-stop-len !
  0 gq-stream !   0 gq-transport-dead !  0 gq-stop-requested !
  s" hello" gq-emit
  gq-scan-stops
  3 gq-utf8-floor drop
  gq-flush-tail
  gq-samp-snapshot
  0.8e cp-temp f!  0.9e cp-topp f!  40 cp-topk !  0 cp-seed-set !
  api-apply-sampling
  gq-samp-restore
  s" chat: x" api-map-diag drop
  ." STACK_BALANCE_OK DEPTH=" depth 0 .r ."  FDEPTH=" fdepth 0 .r cr ;
check-stacks
bye
'''
        out = _run_gforth(forth)
        self.assertIn("STACK_BALANCE_OK DEPTH=0 FDEPTH=0", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
