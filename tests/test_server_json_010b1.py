#!/usr/bin/env python3
"""FORTHBrain 010B.1 — Durable focused regression tests for tools/server/json.fs."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import unittest
from pathlib import Path
import sys as _fb_sys
if str(Path(__file__).resolve().parents[1]) not in _fb_sys.path:
    _fb_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import fb_config


ROOT = Path(__file__).resolve().parent.parent
GFORTH = fb_config.resolve_gforth(fast=False)


def _run_gforth(forth_src: str) -> str:
    env = os.environ.copy()
    env.setdefault("XDG_CACHE_HOME", str(ROOT / "build" / "gforth-cache-010b"))
    env.setdefault("TERM", "dumb")
    proc = subprocess.run(
        [GFORTH, "-e", forth_src],
        cwd=ROOT,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=20,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"gforth exited {proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout


class TestServerJson010B1(unittest.TestCase):
    def test_emit_and_python_json_parity(self):
        forth = r'''
require tools/server/json.fs
Create cb 4 allot  0 cb c!  1 cb 1+ c!  $1f cb 2 + c!  $20 cb 3 + c!
: emit-suite ( -- )
  json-begin
  json-begin-obj
    s" empty_str" json-key s" " json-put-str
    s" escapes" json-key s\" a\"b\\c/d\b\f\n\r\t" json-put-str
    s" ctrl" json-key cb 4 json-put-str
    s" utf8" json-key s" café 日本語 🚀" json-put-str
    s" ints" json-key json-begin-arr
      0 s>d json-put-int
      -1 s>d json-put-int
      1000000000000000000 s>d json-put-int
      -1000000000000000000 s>d json-put-int
      9223372036854775807 s>d json-put-int
      -9223372036854775808 s>d json-put-int
    json-end
    s" floats" json-key json-begin-arr
      0.5e json-put-double
      -12.25e json-put-double
      1e-5 json-put-double
      1e20 json-put-double
      1.0e json-put-double
      0.0e 0.0e f/ json-put-double
      1.0e 0.0e f/ json-put-double
      -1.0e 0.0e f/ json-put-double
    json-end
    s" bools" json-key json-begin-arr true json-put-bool false json-put-bool json-end
    s" nil" json-key json-put-null
  json-end
  json-finish type cr
  json-out-sbuf sbuf-free ;
emit-suite
." DEPTH=" depth . cr
bye
'''
        out = _run_gforth(forth).strip().splitlines()
        self.assertEqual(out[-1].strip(), "DEPTH=0")
        doc = json.loads(out[0])
        self.assertEqual(doc["empty_str"], "")
        self.assertEqual(doc["escapes"], 'a"b\\c/d\x08\x0c\n\r\t')
        self.assertEqual(doc["ctrl"], "\x00\x01\x1f ")
        self.assertIn('"\\u0000\\u0001\\u001f "', out[0])
        self.assertEqual(doc["utf8"], "café 日本語 🚀")
        self.assertEqual(
            doc["ints"],
            [0, -1, 10**18, -(10**18), 2**63 - 1, -(2**63)],
        )
        self.assertAlmostEqual(doc["floats"][0], 0.5)
        self.assertAlmostEqual(doc["floats"][1], -12.25)
        self.assertAlmostEqual(doc["floats"][2], 1e-5)
        self.assertAlmostEqual(doc["floats"][3], 1e20)
        self.assertEqual(doc["floats"][4], 1)
        self.assertIsNone(doc["floats"][5])
        self.assertIsNone(doc["floats"][6])
        self.assertIsNone(doc["floats"][7])
        self.assertEqual(doc["bools"], [True, False])
        self.assertIsNone(doc["nil"])

    def test_parse_surrogates_numbers_and_roundtrip(self):
        forth = r'''
require tools/server/json.fs
: parse-suite ( -- )
  s\" {\"emoji\":\"\\uD83D\\uDE00\",\"bmp\":\"\\u00e9\",\"sci1\":1.5E-3,\"sci2\":-2.5E+2,\"big\":9223372036854775807,\"min\":-9223372036854775808,\"arr\":[true,false,null,{}]}"
  json-parse { r }
  r s" emoji" jn-find jn-str$ type cr
  r s" bmp" jn-find jn-str$ type cr
  r s" sci1" jn-find jn-double f. cr
  r s" sci2" jn-find jn-double f. cr
  r s" big" jn-find jn-int64 d. cr
  r s" min" jn-find jn-int64 d. cr
  r s" arr" jn-find jn-count . cr
  r s" arr" jn-find 0 jn-child jn-bool . cr
  r s" arr" jn-find 1 jn-child jn-bool . cr
  r s" arr" jn-find 2 jn-child jn-absent? . cr
  r s" missing" jn-find jn-absent? . cr
  r json-free ;
parse-suite
." DEPTH=" depth . cr
bye
'''
        lines = [ln.strip() for ln in _run_gforth(forth).strip().splitlines()]
        self.assertEqual(lines[0], "😀")
        self.assertEqual(lines[1], "é")
        self.assertAlmostEqual(float(lines[2]), 0.0015)
        self.assertAlmostEqual(float(lines[3]), -250.0)
        self.assertEqual(int(lines[4]), 2**63 - 1)
        self.assertEqual(int(lines[5]), -(2**63))
        self.assertEqual(lines[6], "4")
        self.assertEqual(lines[7], "1")
        self.assertEqual(lines[8], "0")
        self.assertEqual(lines[9], "-1")
        self.assertEqual(lines[10], "-1")
        self.assertEqual(lines[11], "DEPTH=0")

    def test_malformed_inputs_reject_cleanly_without_stack_leak(self):
        forth = r'''
require tools/server/json.fs
Create jctrl-buf 5 allot
34 jctrl-buf c!  10 jctrl-buf 1+ c!  34 jctrl-buf 2 + c!
: expect-err ( a u -- )
  ['] json-parse catch
  dup 0= if ." UNEXPECTED-OK" cr bye then
  drop 2drop ;
: run-malformed ( -- )
  s" " expect-err
  s" {bad}" expect-err
  s\" {\"a\":1,}" expect-err
  s\" {\"a\": [1, 2" expect-err
  s\" {\"a\": \"unclosed" expect-err
  s\" {\"a\": \"bad\\q\"}" expect-err
  s\" {\"a\": \"bad\\u12xz\"}" expect-err
  jctrl-buf 3 expect-err
  s" [1, 2] trailing" expect-err
  s" truee" expect-err
  s" 12.34.56" expect-err
  ." ALL-REJECTED DEPTH=" depth . cr ;
run-malformed
bye
'''
        out = _run_gforth(forth).strip()
        self.assertIn("ALL-REJECTED DEPTH=0", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
