#!/usr/bin/env python3
"""Deterministic privacy sanitizer for creating an isolated public FORTHBrain export.

Operates ONLY on a separately initialized publication repository (never on the
canonical private archive) via `git fast-export` -> stream rewrite -> `git fast-import`.
Requires an external private rules JSON file (kept outside tracked repository files)
so zero sensitive literals are stored in tracked scripts.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path


def parse_fast_export(raw: bytes) -> list[tuple[str, bytes]]:
    """Parse git fast-export stream into (cmd, payload) records."""
    records: list[tuple[str, bytes]] = []
    pos = 0
    n = len(raw)

    def read_line() -> bytes:
        nonlocal pos
        nl = raw.index(b"\n", pos)
        line = raw[pos : nl + 1]
        pos = nl + 1
        return line

    def read_data() -> bytes:
        nonlocal pos
        hdr = read_line()
        assert hdr.startswith(b"data "), f"Expected data header, got {hdr!r}"
        sz = int(hdr[5:].strip())
        data = raw[pos : pos + sz]
        pos += sz
        if pos < n and raw[pos : pos + 1] == b"\n":
            pos += 1
        return hdr + data + (b"\n" if raw[pos - 1 : pos] == b"\n" else b"")

    while pos < n:
        line = read_line()
        if line == b"\n":
            continue
        if line.startswith(b"blob\n"):
            mark = read_line()
            data_hdr = read_line()
            assert data_hdr.startswith(b"data ")
            sz = int(data_hdr[5:].strip())
            payload = raw[pos : pos + sz]
            pos += sz
            if pos < n and raw[pos : pos + 1] == b"\n":
                pos += 1
            records.append(("blob", mark + data_hdr + payload))
        elif line.startswith(b"commit "):
            buf = bytearray(line)
            while pos < n:
                peek = raw[pos : raw.index(b"\n", pos) + 1]
                if peek.startswith(b"data "):
                    hdr = read_line()
                    sz = int(hdr[5:].strip())
                    msg = raw[pos : pos + sz]
                    pos += sz
                    buf.extend(hdr)
                    buf.extend(msg)
                    if pos < n and raw[pos : pos + 1] == b"\n":
                        buf.extend(b"\n")
                        pos += 1
                    # Now read filemodify / from / merge lines until blank line or next command
                    while pos < n:
                        sub = raw[pos : raw.index(b"\n", pos) + 1]
                        if sub == b"\n":
                            pos += 1
                            break
                        if sub.startswith((b"from ", b"merge ", b"M ", b"D ", b"R ", b"C ", b"N ")):
                            buf.extend(read_line())
                        else:
                            break
                    break
                else:
                    buf.extend(read_line())
            records.append(("commit", bytes(buf)))
        else:
            records.append(("other", line))
    return records


def rewrite_person_header(line: bytes, header_prefix: bytes, mailmap: dict[str, tuple[str, str]]) -> bytes:
    # Format: author Name <email> timestamp tz
    m = re.match(rb"^(" + header_prefix + rb" )(.*) <([^>]+)> (\d+ [+-]\d{4})\n$", line)
    if not m:
        return line
    prefix, name_b, email_b, ts_b = m.groups()
    email = email_b.decode("utf-8", "replace")
    key = email.lower()
    if key in mailmap:
        new_name, new_email = mailmap[key]
        return prefix + new_name.encode("utf-8") + b" <" + new_email.encode("utf-8") + b"> " + ts_b + b"\n"
    return line


def sanitize_blob(data: bytes, rules: dict) -> bytes:
    if b"\x00" in data[:1024]:
        return data
    txt = data.decode("utf-8", "replace")
    orig = txt

    for pat_spec in rules.get("regex_replacements", []):
        flags = re.IGNORECASE if pat_spec.get("ignore_case") else 0
        txt = re.sub(pat_spec["pattern"], pat_spec["replacement"], txt, flags=flags)

    for old, new in rules.get("literal_replacements", []):
        if old in txt:
            txt = txt.replace(old, new)

    if txt == orig:
        return data
    return txt.encode("utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="Isolated publication repository path")
    ap.add_argument("--rules", required=True, help="External private sanitization rules JSON")
    ap.add_argument("--branch", default="main", help="Branch to sanitize")
    args = ap.parse_args()

    repo = Path(args.repo).resolve()
    assert (repo / ".git").exists(), f"Not a git repository: {repo}"
    assert not (repo / ".git" / "objects" / "info" / "alternates").exists(), "Refusing repo with shared alternates"

    rules = json.loads(Path(args.rules).read_text(encoding="utf-8"))
    mailmap: dict[str, tuple[str, str]] = {
        k.lower(): (v["name"], v["email"]) for k, v in rules.get("email_map", {}).items()
    }

    raw = subprocess.check_output(["git", "fast-export", "--all"], cwd=repo)
    records = parse_fast_export(raw)

    out_chunks: list[bytes] = []
    blob_count = 0
    blobs_modified = 0
    commits_modified = 0

    for kind, payload in records:
        if kind == "blob":
            blob_count += 1
            nl1 = payload.index(b"\n")
            mark_line = payload[: nl1 + 1]
            nl2 = payload.index(b"\n", nl1 + 1)
            data = payload[nl2 + 1 :]
            new_data = sanitize_blob(data, rules)
            if new_data != data:
                blobs_modified += 1
            out_chunks.append(b"blob\n")
            out_chunks.append(mark_line)
            out_chunks.append(f"data {len(new_data)}\n".encode("ascii"))
            out_chunks.append(new_data)
            out_chunks.append(b"\n")
        elif kind == "commit":
            lines = payload.splitlines(keepends=True)
            new_lines: list[bytes] = []
            changed = False
            for ln in lines:
                if ln.startswith(b"author "):
                    nln = rewrite_person_header(ln, b"author", mailmap)
                    if nln != ln:
                        changed = True
                    new_lines.append(nln)
                elif ln.startswith(b"committer "):
                    nln = rewrite_person_header(ln, b"committer", mailmap)
                    if nln != ln:
                        changed = True
                    new_lines.append(nln)
                else:
                    new_lines.append(ln)
            if changed:
                commits_modified += 1
            out_chunks.extend(new_lines)
            out_chunks.append(b"\n")
        else:
            out_chunks.append(payload)

    stream = b"".join(out_chunks)
    proc = subprocess.run(
        ["git", "fast-import", "--force", "--quiet"],
        cwd=repo,
        input=stream,
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git fast-import failed:\n{proc.stderr.decode('utf-8', 'replace')}")

    subprocess.check_call(["git", "checkout", "-f", args.branch], cwd=repo)
    print(
        json.dumps(
            {
                "repo": str(repo),
                "branch": args.branch,
                "blobs_processed": blob_count,
                "blobs_modified": blobs_modified,
                "commits_header_rewritten": commits_modified,
                "status": "OK",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
