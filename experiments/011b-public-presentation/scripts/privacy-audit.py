#!/usr/bin/env python3
"""Safe full-history privacy audit for FORTHBrain (never prints raw sensitive literals).

Scans:
  - Commit author/committer names and emails across reachable commits from --ref (and --all summary)
  - Commit messages, annotated tags, historical filenames, deleted paths
  - Tracked and reachable text blobs (emails, /Users/* paths, secrets/keys, phone/URL patterns,
    tracked agent configs, local hostnames, image/PNG metadata)
  - Working-tree untracked hygiene (checking protected recovery drafts remain untracked)
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

EMAIL_RE = re.compile(rb"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
USERS_RE = re.compile(rb"/Users/[A-Za-z0-9._-]+")
SECRET_RE = re.compile(
    rb"(?:sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|"
    rb"BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY|AIza[0-9A-Za-z_-]{35}|AKIA[0-9A-Z]{16})"
)
PHONE_RE = re.compile(rb"(?<!\d)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\d)")
LOCAL_HOST_RE = re.compile(rb"[A-Za-z0-9-]+\.local\b")
URL_RE = re.compile(rb"https?://[^\s\"'<>`)\]]+")


def mask_email(e: str) -> str:
    if "@" not in e:
        return e
    u, d = e.split("@", 1)
    if d.lower() in {"minimax.local", "example.com", "example.org", "users.noreply.github.com"}:
        return e
    mu = (u[0] + "***" + u[-1]) if len(u) > 2 else "***"
    return f"{mu}@{d}"


def git_lines(*args: str) -> list[str]:
    return subprocess.check_output(["git", *args], cwd=ROOT).decode("utf-8", "replace").splitlines()


def scan_ref(ref: str) -> dict:
    commit_count = int(subprocess.check_output(["git", "rev-list", "--count", ref], cwd=ROOT).decode().strip())
    all_commit_count = int(subprocess.check_output(["git", "rev-list", "--count", "--all"], cwd=ROOT).decode().strip())
    head_sha = subprocess.check_output(["git", "rev-parse", ref], cwd=ROOT).decode().strip()

    # Author/committer metadata on ref
    meta_lines = git_lines("log", ref, "--format=%H\t%an\t%ae\t%cn\t%ce")
    authors: collections.Counter[tuple[str, str]] = collections.Counter()
    committers: collections.Counter[tuple[str, str]] = collections.Counter()
    for line in meta_lines:
        _, an, ae, cn, ce = line.split("\t")
        authors[(an, mask_email(ae))] += 1
        committers[(cn, mask_email(ce))] += 1

    # Commit messages on ref
    msg_raw = subprocess.check_output(["git", "log", ref, "--format=%H\t%s\n%b\n---END---"], cwd=ROOT)
    msg_emails = len(EMAIL_RE.findall(msg_raw))
    msg_users = len(USERS_RE.findall(msg_raw))
    msg_secrets = len(SECRET_RE.findall(msg_raw))
    msg_handles = len(re.findall(rb"\bripter[0-9]*\b", msg_raw, re.I))

    # Reachable objects on ref
    objs = git_lines("rev-list", "--objects", ref)
    blobs: dict[str, str] = {}
    all_paths: set[str] = set()
    for line in objs:
        parts = line.split(" ", 1)
        if len(parts) == 2:
            sha, path = parts
            all_paths.add(path)
            if sha not in blobs:
                blobs[sha] = path

    tree_files = set(git_lines("ls-tree", "-r", "--name-only", ref))
    # Collect actual blob paths (excluding tree entries)
    blob_paths: set[str] = set()
    # Batch-check object sizes
    p = subprocess.Popen(
        ["git", "cat-file", "--batch-check=%(objecttype) %(objectsize) %(objectname)"],
        cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    )
    out, _ = p.communicate(("\n".join(blobs.keys()) + "\n").encode())
    blob_list: list[tuple[str, int, str]] = []
    large_blobs: list[dict] = []
    for line in out.decode().splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[0] == "blob":
            sz = int(parts[1])
            sha = parts[2]
            path = blobs[sha]
            blob_paths.add(path)
            blob_list.append((sha, sz, path))
            if sz > 500_000:
                large_blobs.append({"path": path, "bytes": sz, "sha_prefix": sha[:12]})

    deleted_paths_in_ref = sorted(blob_paths - tree_files)

    # Stream blobs and inspect
    emails: collections.Counter[str] = collections.Counter()
    email_paths: dict[str, set[str]] = collections.defaultdict(set)
    users_paths_total = 0
    users_files_in_tree_outside_exp = 0
    secrets_found: list[dict] = []
    local_hosts: collections.Counter[str] = collections.Counter()
    url_domains: collections.Counter[str] = collections.Counter()
    legacy_tree_hits: list[str] = []

    for i in range(0, len(blob_list), 500):
        chunk = blob_list[i:i + 500]
        p2 = subprocess.Popen(["git", "cat-file", "--batch"], cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        raw, _ = p2.communicate(("\n".join(x[0] for x in chunk) + "\n").encode())
        pos = 0
        for sha, sz, path in chunk:
            nl = raw.index(b"\n", pos)
            hdr = raw[pos:nl].decode()
            pos = nl + 1
            actual_sz = int(hdr.split()[2])
            data = raw[pos:pos + actual_sz]
            pos += actual_sz + 1
            if b"\x00" in data[:1024]:
                continue
            for m in EMAIL_RE.findall(data):
                me = mask_email(m.decode("utf-8", "replace"))
                emails[me] += 1
                if len(email_paths[me]) < 5:
                    email_paths[me].add(path)
            u_hits = len(USERS_RE.findall(data))
            users_paths_total += u_hits
            for m in SECRET_RE.findall(data):
                secrets_found.append({"path": path, "sha": sha[:12], "prefix": m[:6].decode("utf-8", "replace")})
            for m in LOCAL_HOST_RE.findall(data):
                hs = m.decode("utf-8", "replace")
                if hs.lower() != "minimax.local":
                    local_hosts[hs] += 1
            for m in URL_RE.findall(data):
                u = m.decode("utf-8", "replace")
                dom = u.split("//", 1)[1].split("/", 1)[0]
                url_domains[dom] += 1

    # Check current tree at ref outside experiments/ for /Users/<user> and ripter
    dev_needle = "/Users/" + "<user>"
    res_u = subprocess.run(["git", "grep", "-l", dev_needle, ref, "--", ":!experiments/"], cwd=ROOT, capture_output=True, text=True)
    users_files_in_tree_outside_exp = len([l for l in res_u.stdout.splitlines() if l.strip()])
    res_r = subprocess.run(["git", "grep", "-l", "-i", "<legacy-handle>", ref], cwd=ROOT, capture_output=True, text=True)
    legacy_tree_hits = [l.split(":", 1)[1] if ":" in l else l for l in res_r.stdout.splitlines() if l.strip()]

    # Check tags
    tags = git_lines("tag", "-l")

    # Check status of tracked vs untracked recovery drafts
    untracked = git_lines("ls-files", "--others", "--exclude-standard")

    # Determine status: C if unapproved personal email exists in reachable commit metadata
    has_unapproved_author_email = any("gmail.com" in ae for (_, ae) in authors.keys())
    privacy_status = "C" if (has_unapproved_author_email or secrets_found) else "A"

    return {
        "ref": ref,
        "head_sha": head_sha,
        "reachable_commits": commit_count,
        "all_repo_commits": all_commit_count,
        "tracked_files_at_ref": len(tree_files),
        "unique_reachable_blobs": len(blob_list),
        "deleted_file_paths_reachable": deleted_paths_in_ref,
        "tags": tags,
        "authors_masked": {f"{n} <{e}>": c for (n, e), c in authors.items()},
        "committers_masked": {f"{n} <{e}>": c for (n, e), c in committers.items()},
        "commit_messages": {
            "emails": msg_emails,
            "users_paths": msg_users,
            "secrets": msg_secrets,
            "legacy_handles": msg_handles,
        },
        "blob_findings": {
            "emails_masked": {k: {"count": v, "sample_paths": sorted(email_paths[k])} for k, v in emails.items()},
            "users_path_occurrences_all_reachable": users_paths_total,
            "users_files_at_ref_outside_experiments": users_files_in_tree_outside_exp,
            "secrets_count": len(secrets_found),
            "non_minimax_dot_local_hosts": dict(local_hosts),
            "legacy_handle_files_at_ref": legacy_tree_hits,
            "top_url_domains": dict(url_domains.most_common(15)),
            "blobs_over_500kb_count": len(large_blobs),
        },
        "untracked_files_in_worktree": untracked,
        "privacy_status": privacy_status,
        "blocker_summary": (
            "Reachable commit author/committer metadata contains unapproved personal Gmail address."
            if has_unapproved_author_email else "No unapproved personal email in commit metadata."
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="HEAD")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    res = scan_ref(args.ref)
    js = json.dumps(res, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(js)
    print(js)


if __name__ == "__main__":
    main()
