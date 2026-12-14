#!/usr/bin/env python3
"""Full-history privacy audit for FORTHBrain public candidate repositories.

Never prints raw private email addresses or sensitive matches.
Supports an optional external denylist JSON for verifying targeted Category C
redactions without storing private literals inside tracked repository scripts.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import struct
import subprocess
from pathlib import Path

EMAIL_RE = re.compile(rb"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
USERS_RE = re.compile(rb"/Users/[A-Za-z0-9._-]+")
LOCAL_HOST_RE = re.compile(rb"[A-Za-z0-9-]+\.local\b")
SECRET_RE = re.compile(
    rb"(?:sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|"
    rb"BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY|AIza[0-9A-Za-z_-]{35}|AKIA[0-9A-Z]{16})"
)
PHONE_RE = re.compile(rb"(?<!\d)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\d)")
APP_RE = re.compile(rb"/Applications/[^\s\"']+\.app")
DOWNLOADS_RE = re.compile(rb"<local-model-dir>\b")


def mask_email(e: str) -> str:
    if "@" not in e:
        return e
    u, d = e.split("@", 1)
    if d.lower() in {"minimax.local", "example.com", "example.org", "users.noreply.github.com"}:
        return e
    mu = (u[0] + "***" + u[-1]) if len(u) > 2 else "***"
    return f"{mu}@{d}"


def git_lines(repo: Path, *args: str) -> list[str]:
    return subprocess.check_output(["git", *args], cwd=repo).decode("utf-8", "replace").splitlines()


def check_png_chunks(repo: Path) -> list[dict]:
    leaks = []
    for png in sorted(repo.glob("assets/**/*.png")) + sorted(repo.glob("site/**/*.png")):
        if "concepts" in png.parts:
            continue
        data = png.read_bytes()
        if data[:8] != b"\x89PNG\r\n\x1a\n":
            continue
        pos = 8
        chunks = []
        while pos < len(data):
            length = struct.unpack(">I", data[pos : pos + 4])[0]
            ctype = data[pos + 4 : pos + 8].decode("ascii", "replace")
            chunks.append(ctype)
            pos += 12 + length
        bad = [c for c in chunks if c in ("tEXt", "zTXt", "iTXt", "tIME", "eXIf")]
        if bad:
            leaks.append({"file": str(png.relative_to(repo)), "bad_chunks": bad})
    return leaks


def scan_repo(repo: Path, ref: str, extra_denylist: list[dict]) -> dict:
    commit_count = int(subprocess.check_output(["git", "rev-list", "--count", ref], cwd=repo).decode().strip())
    all_commit_count = int(subprocess.check_output(["git", "rev-list", "--count", "--all"], cwd=repo).decode().strip())
    head_sha = subprocess.check_output(["git", "rev-parse", ref], cwd=repo).decode().strip()

    meta_lines = git_lines(repo, "log", ref, "--format=%H\t%an\t%ae\t%cn\t%ce")
    authors: collections.Counter[tuple[str, str]] = collections.Counter()
    committers: collections.Counter[tuple[str, str]] = collections.Counter()
    raw_gmail_commits = 0
    for line in meta_lines:
        _, an, ae, cn, ce = line.split("\t")
        authors[(an, mask_email(ae))] += 1
        committers[(cn, mask_email(ce))] += 1
        if "gmail.com" in ae.lower() or "gmail.com" in ce.lower():
            raw_gmail_commits += 1

    msg_raw = subprocess.check_output(["git", "log", ref, "--format=%H\t%s\n%b\n---END---"], cwd=repo)
    msg_emails = len(EMAIL_RE.findall(msg_raw))
    msg_users = len(USERS_RE.findall(msg_raw))
    msg_secrets = len(SECRET_RE.findall(msg_raw))

    objs = git_lines(repo, "rev-list", "--objects", ref)
    blobs: dict[str, str] = {}
    for line in objs:
        parts = line.split(" ", 1)
        if len(parts) == 2 and parts[0] not in blobs:
            blobs[parts[0]] = parts[1]

    tree_files = set(git_lines(repo, "ls-tree", "-r", "--name-only", ref))
    p = subprocess.Popen(
        ["git", "cat-file", "--batch-check=%(objecttype) %(objectsize) %(objectname)"],
        cwd=repo,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    out, _ = p.communicate(("\n".join(blobs.keys()) + "\n").encode())
    blob_list: list[tuple[str, int, str]] = []
    blob_paths: set[str] = set()
    large_blobs = 0
    for line in out.decode().splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[0] == "blob":
            sz = int(parts[1])
            sha = parts[2]
            path = blobs[sha]
            blob_paths.add(path)
            blob_list.append((sha, sz, path))
            if sz > 500_000:
                large_blobs += 1

    deleted_paths_reachable = sorted(blob_paths - tree_files)

    emails: collections.Counter[str] = collections.Counter()
    email_paths: dict[str, set[str]] = collections.defaultdict(set)
    users_paths: collections.Counter[str] = collections.Counter()
    local_hosts: collections.Counter[str] = collections.Counter()
    secrets_count = 0
    apps_found: collections.Counter[str] = collections.Counter()
    downloads_hits = 0
    extra_hits: collections.Counter[str] = collections.Counter()

    for i in range(0, len(blob_list), 500):
        chunk = blob_list[i : i + 500]
        p2 = subprocess.Popen(["git", "cat-file", "--batch"], cwd=repo, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        raw, _ = p2.communicate(("\n".join(x[0] for x in chunk) + "\n").encode())
        pos = 0
        for sha, sz, path in chunk:
            nl = raw.index(b"\n", pos)
            hdr = raw[pos:nl].decode()
            pos = nl + 1
            actual_sz = int(hdr.split()[2])
            data = raw[pos : pos + actual_sz]
            pos += actual_sz + 1
            if b"\x00" in data[:1024]:
                continue
            for m in EMAIL_RE.findall(data):
                me = mask_email(m.decode("utf-8", "replace"))
                emails[me] += 1
                if len(email_paths[me]) < 5:
                    email_paths[me].add(path)
            for m in USERS_RE.findall(data):
                users_paths[m.decode("utf-8", "replace")] += 1
            for m in LOCAL_HOST_RE.findall(data):
                hs = m.decode("utf-8", "replace")
                if hs.lower() not in {"minimax.local", "forthbrain.local", "convert.local"}:
                    local_hosts[hs] += 1
            secrets_count += len(SECRET_RE.findall(data))
            for m in APP_RE.findall(data):
                apps_found[m.decode("utf-8", "replace")] += 1
            downloads_hits += len(DOWNLOADS_RE.findall(data))
            if extra_denylist:
                txt = data.decode("utf-8", "replace")
                for item in extra_denylist:
                    flags = re.IGNORECASE if item.get("ignore_case") else 0
                    cnt = len(re.findall(item["pattern"], txt, flags=flags))
                    if cnt:
                        extra_hits[item["label"]] += cnt

    # Git hygiene checks
    refs = git_lines(repo, "for-each-ref", "--format=%(refname) %(objectname)")
    tags = git_lines(repo, "tag", "-l")
    remotes = git_lines(repo, "remote", "-v")
    untracked = git_lines(repo, "ls-files", "--others", "--exclude-standard")
    alternates_exists = (repo / ".git" / "objects" / "info" / "alternates").exists()
    backup_refs = [r for r in refs if any(x in r for x in ("refs/original", "refs/replace", "refs/stash"))]
    png_leaks = check_png_chunks(repo)

    non_anonymized_users = {k: v for k, v in users_paths.items() if k not in {"/Users/<user>", "/Users/..."}}
    non_anonymized_hosts = {k: v for k, v in local_hosts.items() if k != "<host>.local"}
    non_xcode_apps = {k: v for k, v in apps_found.items() if k != "/Applications/Xcode.app"}
    has_gmail_blobs = any("gmail.com" in k.lower() for k in emails)

    blockers = []
    if raw_gmail_commits > 0 or has_gmail_blobs:
        blockers.append("personal_email")
    if secrets_count > 0 or msg_secrets > 0:
        blockers.append("secrets")
    if non_anonymized_users:
        blockers.append("non_anonymized_users_path")
    if non_anonymized_hosts:
        blockers.append("non_anonymized_local_host")
    if non_xcode_apps:
        blockers.append("unrelated_desktop_apps")
    if downloads_hits > 0:
        blockers.append("downloads_dir_mention")
    if extra_hits:
        blockers.append("extra_denylist_hits")
    if alternates_exists or backup_refs:
        blockers.append("git_hygiene")
    if png_leaks:
        blockers.append("png_metadata_chunks")

    return {
        "repo": str(repo),
        "ref": ref,
        "head_sha": head_sha,
        "reachable_commits": commit_count,
        "all_repo_commits": all_commit_count,
        "tracked_files_at_ref": len(tree_files),
        "unique_reachable_blobs": len(blob_list),
        "deleted_file_paths_reachable": deleted_paths_reachable,
        "tags": tags,
        "remotes": remotes,
        "refs": refs,
        "alternates_exists": alternates_exists,
        "backup_refs": backup_refs,
        "authors_masked": {f"{n} <{e}>": c for (n, e), c in authors.items()},
        "committers_masked": {f"{n} <{e}>": c for (n, e), c in committers.items()},
        "commit_messages": {"emails": msg_emails, "users_paths": msg_users, "secrets": msg_secrets},
        "blob_findings": {
            "emails_masked": {k: {"count": v, "sample_paths": sorted(email_paths[k])} for k, v in emails.items()},
            "users_paths_summary": dict(users_paths),
            "non_anonymized_users_paths": non_anonymized_users,
            "non_anonymized_local_hosts": non_anonymized_hosts,
            "secrets_count": secrets_count,
            "apps_summary": dict(apps_found),
            "non_xcode_apps": non_xcode_apps,
            "downloads_hits": downloads_hits,
            "extra_denylist_hits": dict(extra_hits),
            "blobs_over_500kb_count": large_blobs,
        },
        "png_metadata_leaks": png_leaks,
        "untracked_files_in_worktree": untracked,
        "privacy_status": "C" if blockers else "A",
        "blockers": blockers,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--ref", default="HEAD")
    ap.add_argument("--extra-denylist", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    extra = []
    if args.extra_denylist:
        extra = json.loads(Path(args.extra_denylist).read_text(encoding="utf-8"))

    res = scan_repo(Path(args.repo).resolve(), args.ref, extra)
    js = json.dumps(res, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(js, encoding="utf-8")
    print(js)


if __name__ == "__main__":
    main()
