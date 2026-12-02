#!/usr/bin/env python3
"""Collect Experiment 009G.1 template-identity and serializer evidence.

Run from the repository root:

    python3 experiments/009g1-chat-sessions/tools/collect_evidence.py

Reads the actual GGUF templates with the independent pure-Python parser, compares
them with chat/templates/*.txt, runs the Forth session fixture, and renders the
same supported cases with Jinja2 from the exact GGUF template.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from tests.gguf_ref import parse_gguf_independent  # noqa: E402
from tests.test_chat_sessions_009g1 import (  # noqa: E402
    EXPECTED,
    EXPECTED_BY_MODEL,
    env,
    fnv1a32,
)

OUT = ROOT / "experiments/009g1-chat-sessions"


def identities():
    result = {}
    for name, spec in EXPECTED.items():
        info = parse_gguf_independent(spec["path"])
        data = info.kv["tokenizer.chat_template"][1].encode("utf-8")
        stored = spec["template_file"].read_bytes()
        result[name] = {
            "gguf": str(spec["path"]),
            "bytes": len(data),
            "fnv1a32": f"0x{fnv1a32(data):08x}",
            "fnv1a32_decimal": fnv1a32(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "archived_template": str(spec["template_file"].relative_to(ROOT)),
            "archived_exact_match": stored == data,
            "expected_bytes": spec["bytes"],
            "expected_fnv1a32": f"0x{spec['fnv1a32']:08x}",
            "expected_sha256": spec["sha256"],
        }
    return result


def run_fixture():
    proc = subprocess.run(
        ["gforth-fast", str(ROOT / "tests/chat-session-009g1.fs")],
        cwd=ROOT, env=env(), capture_output=True, text=True, timeout=300,
    )
    if proc.returncode != 0:
        raise SystemExit(f"fixture failed rc={proc.returncode}\n{proc.stdout + proc.stderr}")
    return proc.stdout + proc.stderr


def parse_fixture(text):
    cases, flags = {}, {}
    for line in text.splitlines():
        m = re.match(r"CASE=(\S+?)LEN=(\d+) HEX=([0-9a-fA-F]+)", line)
        if m:
            cases[m.group(1)] = (int(m.group(2)), m.group(3).lower())
            continue
        m = re.match(r"([A-Z0-9_]+)=(-?\d+)", line)
        if m:
            flags[m.group(1)] = int(m.group(2))
        m = re.match(r"(ACTIVE_[A-Z0-9_]+)=(\S+)", line)
        if m:
            flags[m.group(1)] = m.group(2)
        m = re.match(r"SEL_BY_TEMPLATE_(\S+?)=(\d+) ACTIVE=(\S+)", line)
        if m:
            flags[f"SEL_{m.group(1)}"] = int(m.group(2))
            flags[f"ACTIVE_BY_TEMPLATE_{m.group(1)}"] = m.group(3)
    return cases, flags


def serializers(cases):
    models = {}
    total = matched = 0
    for name, expected_fn in EXPECTED_BY_MODEL.items():
        expected = expected_fn()
        records = []
        for key, want in expected.items():
            got_len, got_hex = cases.get(key, (-1, ""))
            ok = got_hex == want and got_len * 2 == len(want)
            records.append({
                "case": key,
                "match": ok,
                "output_bytes": got_len,
                "reference": "Jinja2 render of exact GGUF tokenizer.chat_template",
            })
            total += 1
            matched += int(ok)
        models[name] = {"cases": records, "matched": sum(r["match"] for r in records),
                        "total": len(records)}
    return {
        "implementation": ["src/chat-session.fs", "chat/smollm2.fs",
                           "chat/qwen35-0.8b.fs", "chat/qwen38-27b.fs"],
        "reused_implementation": "src/qwen-chat.fs (Experiment 009D)",
        "models": models,
        "matched": matched,
        "total": total,
        "passed": matched == total,
    }


def main():
    ids = identities()
    (OUT / "template-identity-results.json").write_text(json.dumps(ids, indent=2) + "\n")

    fixture = run_fixture()
    (OUT / "evidence/chat-session-fixture.log").write_text(fixture)
    cases, flags = parse_fixture(fixture)

    ser = serializers(cases)
    ser["session_flags"] = flags
    (OUT / "serializer-correctness-results.json").write_text(json.dumps(ser, indent=2) + "\n")

    print(f"templates: {len(ids)}")
    print(f"serializer cases: {ser['matched']}/{ser['total']}")
    print(f"passed: {ser['passed']}")
    if not ser["passed"] or not all(v["archived_exact_match"] for v in ids.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
