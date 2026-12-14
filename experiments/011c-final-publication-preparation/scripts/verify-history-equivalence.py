#!/usr/bin/env python3
"""Verify original-to-public commit correspondence, tree equivalence, and sanitized file integrity."""
from __future__ import annotations

import argparse
import csv
import io
import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path


def git_commits(repo: Path, ref: str) -> list[dict]:
    fmt = "%H\t%P\t%at\t%an\t%ae\t%ct\t%cn\t%ce\t%s"
    lines = subprocess.check_output(["git", "log", "--reverse", "--topo-order", f"--format={fmt}", ref], cwd=repo).decode("utf-8", "replace").splitlines()
    out = []
    for ln in lines:
        h, p, at, an, ae, ct, cn, ce, s = ln.split("\t", 8)
        out.append({
            "sha": h,
            "parents": p.split() if p else [],
            "author_ts": int(at),
            "author_name": an,
            "author_email": ae,
            "committer_ts": int(ct),
            "committer_name": cn,
            "committer_email": ce,
            "subject": s,
        })
    return out


def tree_blobs(repo: Path, ref: str) -> dict[str, str]:
    out = subprocess.check_output(["git", "ls-tree", "-r", "-z", ref], cwd=repo)
    res: dict[str, str] = {}
    for entry in out.split(b"\0"):
        if not entry:
            continue
        meta, rel = entry.split(b"\t", 1)
        res[rel.decode("utf-8")] = meta.decode("ascii").split()[2]
    return res


def validate_syntax(path: str, data: bytes) -> None:
    if path.endswith(".json"):
        json.loads(data.decode("utf-8"))
    elif path.endswith(".svg"):
        ET.fromstring(data.decode("utf-8"))
    elif path.endswith(".py"):
        compile(data.decode("utf-8"), path, "exec")
    elif path.endswith(".csv"):
        list(csv.reader(io.StringIO(data.decode("utf-8"))))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig-repo", required=True)
    ap.add_argument("--orig-ref", default="main")
    ap.add_argument("--pub-repo", required=True)
    ap.add_argument("--pub-ref", default="main")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    orig_repo = Path(args.orig_repo).resolve()
    pub_repo = Path(args.pub_repo).resolve()

    oc = git_commits(orig_repo, args.orig_ref)
    pc = git_commits(pub_repo, args.pub_ref)
    assert len(oc) == len(pc), f"Commit count mismatch: orig={len(oc)} vs pub={len(pc)}"

    orig_to_pub = {o["sha"]: p["sha"] for o, p in zip(oc, pc)}
    mapping = []
    for idx, (o, p) in enumerate(zip(oc, pc)):
        assert o["author_ts"] == p["author_ts"], f"Author timestamp mismatch at {idx}: {o['sha']}"
        assert o["committer_ts"] == p["committer_ts"], f"Committer timestamp mismatch at {idx}: {o['sha']}"
        assert o["subject"] == p["subject"], f"Subject mismatch at {idx}: {o['sha']}"
        expected_parents = [orig_to_pub[par] for par in o["parents"]]
        assert p["parents"] == expected_parents, f"Parent topology mismatch at {idx}: {o['sha']}"
        mapping.append({
            "index": idx + 1,
            "original_sha": o["sha"],
            "public_sha": p["sha"],
            "author_ts": o["author_ts"],
            "subject": o["subject"],
            "public_author": f"{p['author_name']} <{p['author_email']}>",
        })

    ot = tree_blobs(orig_repo, args.orig_ref)
    pt = tree_blobs(pub_repo, args.pub_ref)
    assert set(ot.keys()) == set(pt.keys()), f"Tree path set mismatch: diff={set(ot) ^ set(pt)}"

    identical_count = 0
    sanitized_files = []
    for path in sorted(ot.keys()):
        if ot[path] == pt[path]:
            identical_count += 1
        else:
            pub_bytes = subprocess.check_output(["git", "cat-file", "blob", pt[path]], cwd=pub_repo)
            validate_syntax(path, pub_bytes)
            sanitized_files.append({
                "path": path,
                "original_blob_sha": ot[path],
                "public_blob_sha": pt[path],
                "syntax_validated": True,
            })

    report = {
        "original_ref": args.orig_ref,
        "original_tip": oc[-1]["sha"],
        "public_ref": args.pub_ref,
        "public_tip": pc[-1]["sha"],
        "commit_count": len(oc),
        "topology_exact_match": True,
        "timestamps_exact_match": True,
        "subjects_exact_match": True,
        "tree_paths_total": len(ot),
        "tree_blobs_byte_identical": identical_count,
        "tree_blobs_sanitized": len(sanitized_files),
        "sanitized_files_at_tip": sanitized_files,
        "commit_mapping": mapping,
        "status": "PASS",
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "commit_mapping"}, indent=2))


if __name__ == "__main__":
    main()
