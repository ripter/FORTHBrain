#!/usr/bin/env python3
"""012E — bounded final validation for the alpha.2 release candidate.

Checks archive integrity, historical immutability, production-source non-change,
links/assets, website/README consistency, benchmark arithmetic/wording, cost
ledger arithmetic, release-note/announcement accuracy and character limits,
GitHub Pages workflow configuration, privacy hygiene of new material, and
presence/consistency of 012E regression and 27B validation evidence.

Writes experiments/012e-alpha2-release-preparation/final-validation.json.
Exit status is 0 only if every check passes.
"""
from __future__ import annotations

import hashlib
import html.parser
import json
import os
import re
import stat
import subprocess
import sys
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ASSIGN = ROOT / "experiments/012e-alpha2-release-preparation"
OUT = ASSIGN / "final-validation.json"
START = "777688f64e6f66cbf54cd1753ab4fe618c598848"
MILESTONES = {
    "published_alpha1": "00cc7b73dc85ee37de948a1273708928ffdbb232",
    "012a_completion": "dbbc816d83692989f4a8a9d7f6e1b51622c0f711",
    "012b_completion": "b661e97204ec6fcd0fd4b25917cc95a8d9e5f4b4",
    "012c_completion": "cc808d004197e76ec23077a29c81604976ab3f74",
    "012d_completion": "777688f64e6f66cbf54cd1753ab4fe618c598848",
}
PUBLISHED = MILESTONES["published_alpha1"]
TAG = "v0.1.0-alpha.1"
TAG_OBJECT = "24609968c5a12da944995e32b018a2608746b084"
PROTECTED = ROOT / "experiments/012a-adversarial-public-review:"
PROTECTED_FINGERPRINT = "e9405ad17a48192cb8a941f8e01d4e82717e5c74972b13b8e6852136bc224128"
ALLOWED_PREFIXES = (
    "docs/",
    "site/",
    "experiments/012e-alpha2-release-preparation/",
)
ALLOWED_FILES = {
    "README.md", "AI-DEVELOPMENT.md", "PUBLICATION-CHECKLIST.md",
    "SECURITY.md", ".github/workflows/deploy-pages.yml",
}
PRODUCTION_PREFIXES = (
    "src/", "tools/", "architectures/", "backends/", "chat/", "tests/",
    "bench/", "assets/",
)
PRODUCTION_FILES = {"forthbrain.fs", "cli.fs", "server.fs", "LICENSE",
                    "THIRD_PARTY_NOTICES.md", "AGENTS.md", "CLAUDE.md"}

checks: dict[str, dict] = {}
failures: list[str] = []


def record(name: str, ok: bool, detail) -> None:
    checks[name] = {"status": "pass" if ok else "fail", "detail": detail}
    if not ok:
        failures.append(name)


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=ROOT)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def check_archive_integrity() -> None:
    errors = []
    # ancestry
    for label, commit in MILESTONES.items():
        r = subprocess.run(["git", "merge-base", "--is-ancestor", commit, "HEAD"],
                           cwd=ROOT, capture_output=True)
        if r.returncode != 0:
            errors.append(f"{label} {commit} not ancestor of HEAD")
    # tree byte/mode equality against working tree
    counts = {}
    for label, commit in MILESTONES.items():
        tree = git("ls-tree", "-rz", commit, "--", "experiments")
        n = 0
        for row in tree.split(b"\0"):
            if not row:
                continue
            meta, name = row.split(b"\t", 1)
            mode, kind, oid = meta.split()
            p = ROOT / os.fsdecode(name)
            if not p.exists():
                errors.append(f"{label}: missing {p}")
                continue
            data = os.fsencode(os.readlink(p)) if p.is_symlink() else p.read_bytes()
            actual = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest().encode()
            bits = p.lstat().st_mode
            actual_mode = (b"120000" if stat.S_ISLNK(bits)
                           else b"100755" if bits & stat.S_IXUSR else b"100644")
            if kind != b"blob" or actual != oid or mode != actual_mode:
                errors.append(f"{label}: blob/mode mismatch {p}")
            n += 1
        counts[label] = n
    # review documents manifest
    review = ROOT / "experiments/012a-adversarial-public-review"
    manifest = json.loads((review / "evidence-manifest.json").read_text())
    for doc in manifest["documents"]:
        p = ROOT / doc["archive_path"]
        if not p.is_file() or sha256_file(p) != doc["sha256"]:
            errors.append(f"review document mismatch {doc['archive_path']}")
    # protected untracked dir
    if not PROTECTED.is_dir():
        errors.append("protected adversarial staging directory missing")
        fp = None
    else:
        files = sorted(p for p in PROTECTED.rglob("*") if p.is_file())
        rows = sorted(f"{sha256_file(p)}  {p.relative_to(ROOT)}" for p in files)
        fp = hashlib.sha256("\n".join(rows).encode()).hexdigest()
        if fp != PROTECTED_FINGERPRINT:
            errors.append(f"protected staging fingerprint changed: {fp}")
        if len(files) != 12:
            errors.append(f"protected staging file count {len(files)}")
    # published refs
    refs = {
        "main": git("rev-parse", "refs/heads/main").decode().strip(),
        "release_alpha1": git("rev-parse", "refs/heads/release/v0.1.0-alpha.1").decode().strip(),
        "tag_alpha1": git("rev-parse", "refs/tags/v0.1.0-alpha.1").decode().strip(),
        "tag_alpha1_peeled": git("rev-parse", "refs/tags/v0.1.0-alpha.1^{}").decode().strip(),
    }
    if refs["main"] != PUBLISHED:
        errors.append("main moved")
    if refs["release_alpha1"] != PUBLISHED:
        errors.append("release/v0.1.0-alpha.1 moved")
    if refs["tag_alpha1_peeled"] != PUBLISHED or refs["tag_alpha1"] != TAG_OBJECT:
        errors.append("alpha.1 tag changed/moved")
    if subprocess.run(["git", "rev-parse", "-q", "--verify", "refs/tags/v0.1.0-alpha.2"],
                      cwd=ROOT, capture_output=True).returncode == 0:
        errors.append("v0.1.0-alpha.2 tag unexpectedly exists")
    record("archive_integrity", not errors, {
        "trees": counts, "review_documents": len(manifest["documents"]),
        "protected_files": len(files) if PROTECTED.is_dir() else 0,
        "protected_fingerprint": fp, "refs": refs, "errors": errors,
    })


def check_production_unchanged() -> None:
    errors = []
    changed = []
    for line in git("diff", "--name-status", START).decode().splitlines():
        parts = line.split("\t")
        changed.append((parts[0], parts[-1]))
    for path in git("ls-files", "--others", "--exclude-standard").decode().splitlines():
        if path:
            changed.append(("??", path))
    for status, path in changed:
        if path.startswith("experiments/012a-adversarial-public-review:"):
            continue
        if path.startswith(PRODUCTION_PREFIXES) or path in PRODUCTION_FILES:
            errors.append(f"production path changed: {status} {path}")
            continue
        if not (path.startswith(ALLOWED_PREFIXES) or path in ALLOWED_FILES):
            errors.append(f"unexpected changed path: {status} {path}")
        if path.startswith("experiments/") and not path.startswith("experiments/012e-alpha2-release-preparation/"):
            errors.append(f"historical experiment archive changed: {status} {path}")
    # alpha.1 release notes untouched
    diff_alpha1 = git("diff", "--name-only", START, "--",
                      "docs/releases/v0.1.0-alpha.1.md",
                      "docs/releases/github-release-v0.1.0-alpha.1.md").decode().strip()
    if diff_alpha1:
        errors.append(f"alpha.1 release notes changed: {diff_alpha1}")
    record("production_source_unchanged", not errors, {
        "start_commit": START,
        "changed_paths": [f"{s} {p}" for s, p in changed if not p.startswith("experiments/012a-adversarial-public-review:")],
        "errors": errors,
    })


class _HTMLCheck(html.parser.HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack = []
        self.errors = []
        self.void = {"area", "base", "br", "col", "embed", "hr", "img", "input",
                     "link", "meta", "param", "source", "track", "wbr"}

    def handle_starttag(self, tag, attrs):
        if tag not in self.void:
            self.stack.append(tag)

    def handle_endtag(self, tag):
        if not self.stack:
            self.errors.append(f"unexpected </{tag}>")
            return
        if self.stack[-1] == tag:
            self.stack.pop()
        else:
            if tag in self.stack:
                while self.stack and self.stack[-1] != tag:
                    self.stack.pop()
                if self.stack:
                    self.stack.pop()
            else:
                self.errors.append(f"mismatched </{tag}>")


def check_links_and_site() -> None:
    errors = []
    site = ROOT / "site"
    required = ["index.html", "benchmarks.html", "programmable.html", "architecture.html",
                "ai-development.html", "history.html", "faq.html", "styles.css",
                "config.js", "data/development-costs.json"]
    for rel in required:
        if not (site / rel).is_file():
            errors.append(f"missing site/{rel}")
    if not (site / "data/development-costs.json").read_bytes() == (ROOT / "docs/development-costs.json").read_bytes():
        errors.append("site/data/development-costs.json not byte-identical to docs/development-costs.json")
    for svg in sorted(site.rglob("*.svg")):
        try:
            ET.parse(svg)
        except Exception as e:
            errors.append(f"SVG parse error {svg}: {e}")
    allowed_exts = {".html", ".css", ".js", ".json", ".svg", ".png", ".ico", ".md"}
    for fp in sorted(site.rglob("*")):
        if fp.is_file() and fp.suffix not in allowed_exts:
            errors.append(f"unexpected extension {fp}")
    for html in sorted(site.glob("*.html")):
        txt = html.read_text(encoding="utf-8")
        low = txt.lower()
        if "gmail.com" in low:
            errors.append(f"gmail string in {html}")
        if re.search(r"/users/[a-z0-9]", low):
            errors.append(f"developer home path in {html}")
        if any(x in low for x in ("google-analytics", "googletagmanager", "fonts.googleapis.com")):
            errors.append(f"disallowed external script/font in {html}")
        for m in re.finditer(r'(?:src|href|srcset)="([^"]+)"', txt):
            target = m.group(1).strip()
            if target.startswith(("http://", "https://", "#")):
                continue
            rel_target = target.split("#", 1)[0]
            if rel_target and not (html.parent / rel_target).exists():
                errors.append(f"missing site asset {target} in {html.name}")
        parser = _HTMLCheck()
        parser.feed(txt)
        if parser.errors:
            errors.append(f"HTML structure issues in {html.name}: {parser.errors[:3]}")
    # markdown relative links
    md_files = [ROOT / "README.md", ROOT / "AI-DEVELOPMENT.md",
                ROOT / "PUBLICATION-CHECKLIST.md", ROOT / "SECURITY.md"]
    md_files += sorted((ROOT / "docs").rglob("*.md"))
    for md in md_files:
        if not md.exists():
            continue
        text = md.read_text(encoding="utf-8")
        for m in re.finditer(r"\[[^\]]*\]\(([^)]+)\)", text):
            target = m.group(1).strip().split()[0].strip("<>")
            if not target or target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            path_part = urllib.parse.unquote(target.split("#", 1)[0])
            if not path_part:
                continue
            cand = (md.parent / path_part) if not path_part.startswith("/") else ROOT / path_part.lstrip("/")
            if not cand.exists():
                errors.append(f"broken markdown link {target} in {md.relative_to(ROOT)}")
    record("links_and_site", not errors, {"errors": errors})


def check_privacy() -> None:
    import socket
    errors = []
    paths = set()
    for line in git("diff", "--name-status", START).decode().splitlines():
        parts = line.split("\t")
        if parts[-1] != "experiments/012a-adversarial-public-review:":
            paths.add(parts[-1])
    untracked = set(p for p in git("ls-files", "--others", "--exclude-standard").decode().splitlines()
                    if p and not p.startswith("experiments/012a-adversarial-public-review:"))
    paths |= untracked
    home_name = Path.home().name
    host_name = socket.gethostname().split(".")[0]
    literals = [r"/Users/[A-Za-z0-9]", r"@gmail\.com", r"@proton\.me"]
    if home_name:
        literals.append(re.escape(home_name))
    if host_name:
        literals.append(re.escape(host_name))
    pattern = re.compile("|".join(literals), re.I)
    scan_count = 0
    for rel in sorted(paths):
        p = ROOT / rel
        if not p.is_file() or p.suffix.lower() in {".png", ".ico", ".jpg", ".jpeg", ".gif"}:
            continue
        if rel in untracked:
            try:
                lines = p.read_text(encoding="utf-8").splitlines()
            except UnicodeDecodeError:
                continue
        else:
            # Scan only newly added lines of tracked modified files so pre-existing
            # validation-code literals are not misreported as new disclosures.
            try:
                diff = subprocess.check_output(
                    ["git", "diff", "-U0", START, "--", rel], cwd=ROOT).decode("utf-8", "replace")
            except subprocess.CalledProcessError:
                continue
            lines = [ln[1:] for ln in diff.splitlines()
                     if ln.startswith("+") and not ln.startswith("+++")]
        scan_count += 1
        hits = []
        for i, line in enumerate(lines, 1):
            if pattern.search(line):
                hits.append(f"{i}: {line[:140]}")
        if hits:
            errors.append({"path": rel, "hits": hits[:8]})
    record("privacy_new_material", not errors, {"files_scanned": scan_count, "findings": errors})


def check_costs() -> None:
    errors = []
    d = json.loads((ROOT / "docs/development-costs.json").read_text())
    s = d["summary"]
    entries = d["entries"]
    included = [e for e in entries if e.get("included_in_lower_bound") is True]
    total = round(sum(float(e["reported_cost"]) for e in included), 2)
    since = round(total - 86.45, 2)
    if total != 311.27: errors.append(f"included entry sum {total} != 311.27")
    if since != 224.82: errors.append(f"since008e {since} != 224.82")
    if s["tracked_metered_api_since_008e_usd"] != 224.82: errors.append("summary since008e mismatch")
    if s["documented_non_overlapping_metered_lower_bound_usd"] != 311.27: errors.append("summary lower bound mismatch")
    if s["documented_combined_expenditure_subtotal_usd"] != 378.67: errors.append("summary combined mismatch")
    if s["domain_registration_usd"] != 67.40: errors.append("domain mismatch")
    b = s["tracked_metered_api_since_008e_breakdown"]
    bsum = round(sum(float(v) for v in b.values()), 2)
    if bsum != 224.82: errors.append(f"breakdown sum {bsum} != 224.82")
    if round(s["documented_non_overlapping_metered_lower_bound_usd"] +
             s["domain_registration_usd"], 2) != s["documented_combined_expenditure_subtotal_usd"]:
        errors.append("combined arithmetic mismatch")
    if d["cutoff_date"] != "2026-12-19": errors.append("cutoff date")
    for e in entries:
        if e["assignment_id"] in ("012c-recovery-and-evidence-closeout", "012d-independent-final-verification"):
            if e["reported_cost"] not in (1.69, 2.54):
                errors.append(f"cost mismatch {e['assignment_id']}")
        if e["assignment_id"] == "012e-alpha2-release-preparation" and e["reported_cost"] is not None:
            errors.append("012E cost must not be invented")
        if e["assignment_id"] == "012c-adversarial-runtime-remediation-implementation" and e["reported_cost"] is not None:
            errors.append("Astra subscription must not be monetized")
    if (ROOT / "docs/development-costs.json").read_bytes() != (ROOT / "site/data/development-costs.json").read_bytes():
        errors.append("site ledger not byte-identical")
    docs_text = (ROOT / "docs/development-costs.md").read_text()
    for needle in ("311.27", "378.67", "224.82", "1.69", "2.54", "2026-12-19", "Kimi Pro Latest", "GPT-6.2 Astra"):
        if needle not in docs_text:
            errors.append(f"development-costs.md missing {needle}")
    surfaces = [ROOT / "README.md", ROOT / "site/index.html", ROOT / "site/ai-development.html",
                ROOT / "site/faq.html", ROOT / "docs/faq.md",
                ROOT / "docs/announcements/ready-to-post/general-announcement.md",
                ROOT / "docs/announcements/ready-to-post/reddit-r-forth.md",
                ROOT / "docs/announcements/ready-to-post/bluesky-thread.txt",
                ROOT / "docs/announcements/ready-to-post/ai-assisted-development-article.md",
                ROOT / "docs/releases/v0.1.0-alpha.2.md",
                ROOT / "docs/releases/github-release-v0.1.0-alpha.2.md"]
    for p in surfaces:
        if not p.exists():
            errors.append(f"missing surface {p.relative_to(ROOT)}")
            continue
        text = p.read_text()
        for needle in ("311.27", "378.67"):
            if needle not in text:
                errors.append(f"{p.relative_to(ROOT)} missing {needle}")
        for stale in ("$307.04", "$374.44", "$305.99", "$373.39"):
            if stale in text and p.name != "adversarial-review-article.md":
                errors.append(f"{p.relative_to(ROOT)} stale total {stale}")
    record("cost_ledger_arithmetic", not errors, {"included_sum": total, "since_008e": since, "errors": errors})


def check_benchmarks() -> None:
    errors = []
    # Portable successor recomputation (output to temp, compare with archived 012B)
    tmp = ROOT / "build/tmp/012e/validate-recalc.json"
    r = subprocess.run([sys.executable, str(ASSIGN / "probes/recalc_benchmarks.py"),
                        "--out", str(tmp)], cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        errors.append(f"portable recalc failed: {r.stderr[-500:]}")
    else:
        a = json.loads((ROOT / "experiments/012b-adversarial-claims-remediation/benchmark-recalculation.json").read_text())
        b = json.loads(tmp.read_text())
        a2, b2 = dict(a), dict(b)
        a2.pop("method", None); b2.pop("method", None)
        if a2 != b2:
            errors.append("portable recalc differs from 012B beyond method provenance")
    rec = json.loads((ROOT / "experiments/012d-independent-final-verification/benchmark-ratio-reconciliation.json").read_text())
    observed = {}
    for phase in ("W3.prefill_us", "CARD.prefill_us", "W3.decode_fwd_us", "CARD.decode_fwd_us"):
        x = rec["recomputed"]["stage2_confirmation"][phase]
        observed[phase] = (x["row_extremes"]["ratio_4dp"], x["median_extremes"]["ratio_4dp"])
    expect = {"W3.prefill_us": ("1.7213", "1.7929"), "CARD.prefill_us": ("1.5709", "1.5806"),
              "W3.decode_fwd_us": ("1.4082", "1.4679"), "CARD.decode_fwd_us": ("1.3920", "1.4506")}
    if observed != expect:
        errors.append(f"ratio reconciliation mismatch: {observed}")
    # Published arithmetic from 012B JSON
    rb = json.loads((ROOT / "experiments/012b-adversarial-claims-remediation/benchmark-recalculation.json").read_text())
    best = rb["best_per_engine_stage2"]
    totals = rb["single_config_totals_stage2"]
    rss = rb["rss_arithmetic"]
    numeric_expect = [
        ("W3 prefill ratio", best["W3"]["prefill_ratio_F_over_L"], 1.8881),
        ("CARD prefill ratio", best["CARD"]["prefill_ratio_F_over_L"], 1.6621),
        ("W3 decode ratio", best["W3"]["decode_ratio_F_over_L"], 1.4792),
        ("CARD decode ratio", best["CARD"]["decode_ratio_F_over_L"], 1.4651),
        ("W3 total pct less", totals["W3"]["F_vs_L1_pct_less"], 44.9),
        ("CARD total pct less", totals["CARD"]["F_vs_L1_pct_less"], 39.8),
        ("RSS L1 pct", rss["F_vs_L1_reduction_pct"], 47.17),
        ("RSS L0 pct", rss["F_vs_L0_reduction_pct"], 6.22),
        ("RSS gap vanish pct", rss["gap_vanishes_with_comparator_change_pct"], 92.6),
    ]
    for label, got, exp in numeric_expect:
        if abs(float(got) - float(exp)) > 0.05:
            errors.append(f"{label}: got {got} expected {exp}")
    for rel in ("README.md", "docs/benchmarks.md", "site/benchmarks.html", "docs/faq.md",
                "site/faq.html", "docs/announcements/ready-to-post/general-announcement.md",
                "docs/announcements/ready-to-post/reddit-r-forth.md",
                "docs/announcements/ready-to-review/adversarial-review-article.md",
                "docs/releases/v0.1.0-alpha.2.md"):
        p = ROOT / rel
        if not p.exists():
            errors.append(f"missing {rel}")
            continue
        text = p.read_text()
        if rel != "docs/announcements/ready-to-review/adversarial-review-article.md":
            for needle in ("1.66", "1.89", "1.47", "1.48", "27.72", "52.47", "29.56"):
                if needle not in text:
                    errors.append(f"{rel} missing benchmark figure {needle}")
            for needle in ("1.721", "1.571", "1.408", "1.392", "1.79", "1.58", "1.47", "1.45"):
                if needle not in text and rel in ("README.md", "docs/benchmarks.md", "site/benchmarks.html"):
                    errors.append(f"{rel} missing reconciliation figure {needle}")
    for p in [ROOT / "docs/announcements/ready-to-post" / f for f in
              ("general-announcement.md", "reddit-r-forth.md", "bluesky-thread.txt",
               "ai-assisted-development-article.md")]:
        text = p.read_text()
        for bad in ("matched `10` threads", "matched 10 threads", "only archived cross-engine",
                    "scalar `libm expf`", "$307.04", "$374.44"):
            if bad in text:
                errors.append(f"{p.name} contains stale {bad!r}")
    record("benchmark_wording_and_arithmetic", not errors, {
        "observed_ratio_aggregations": observed, "errors": errors,
    })


def check_announcements_and_release_notes() -> None:
    errors = []
    ready = ROOT / "docs/announcements/ready-to-post"
    for name in ("general-announcement.md", "reddit-r-forth.md", "bluesky-thread.txt",
                 "ai-assisted-development-article.md"):
        p = ready / name
        if not p.is_file():
            errors.append(f"missing ready-to-post/{name}")
            continue
        text = p.read_text()
        if "alpha.2" not in text and "correction" not in text:
            errors.append(f"{name} not alpha.2/correction material")
        for bad in ("matched `10` threads", "only archived cross-engine",
                    "restore baseline behavior", "general superiority claim over `llama.cpp`"):
            if bad in text and not ("no general superiority" in text or "makes no general superiority" in text):
                errors.append(f"{name} problematic phrase {bad}")
    # bluesky lengths
    raw = (ready / "bluesky-thread.txt").read_text()
    posts = []
    for block in raw.strip().split("\n\n"):
        lines = block.strip().splitlines()
        if len(lines) >= 2:
            body = "\n".join(lines[1:]).strip()
            posts.append({"header": lines[0], "chars": len(body), "ok": len(body) <= 300})
    if len(posts) != 9 or not all(p["ok"] for p in posts):
        errors.append("bluesky post count/length violation")
    # historical alpha.1 drafts explicitly retired
    for name in ("general-announcement.md", "reddit-r-forth.md", "bluesky-thread.md",
                 "ai-assisted-development-article.md"):
        p = ROOT / "docs/announcements" / name
        text = p.read_text()
        if "HISTORICAL" not in text or "RETIRED" not in text or "alpha.1" not in text:
            errors.append(f"historical draft {name} lacks retirement banner")
    # article
    art = (ROOT / "docs/announcements/ready-to-review/adversarial-review-article.md").read_text()
    for needle in ("single-row extrema", "cell-median extrema", "reproduce",
                   "Anthropic did not commission, conduct, or author",
                   "fictional Anthropic-researcher role-play",
                   "1.721", "1.79", "v0.1.0-alpha.2"):
        if needle not in art:
            errors.append(f"article missing {needle!r}")
    if "could not be recomputed from the archived raw rows" in art:
        errors.append("article still contains false non-reproducibility statement")
    # release notes
    for rel in ("docs/releases/v0.1.0-alpha.2.md", "docs/releases/github-release-v0.1.0-alpha.2.md"):
        p = ROOT / rel
        if not p.is_file():
            errors.append(f"missing {rel}")
            continue
        text = p.read_text()
        for needle in ("v0.1.0-alpha.2", "handled", "rollback", "allocation",
                       "seed", "stop-sequence", "numerical", "Metal", "Qwen4"):
            if needle.lower() not in text.lower():
                errors.append(f"{rel} missing {needle}")
        for bad in ("scalar `libm expf`", "matched `10` threads", "only archived cross-engine"):
            if bad in text:
                errors.append(f"{rel} contains stale {bad}")
    record("announcements_and_release_notes", not errors, {"bluesky_posts": posts, "errors": errors})


def check_workflow_and_preflight() -> None:
    errors = []
    wf = (ROOT / ".github/workflows/deploy-pages.yml").read_text()
    if "release/v0.1.0-alpha.2" not in wf:
        errors.append("workflow does not trigger on release/v0.1.0-alpha.2")
    if "path: site" not in wf:
        errors.append("workflow does not upload site artifact")
    for sha in ("fbc6f3992d24b796d5a048ff273f7fcc4a7b6c09",
                "45bfe0192ca1faeb007ade9deae92b16b8254a0d",
                "fc324d3547104276b827a68afc52ff2a11cc49c9",
                "368f82528645a54fb793d4d04e342629a3f51346"):
        if sha not in wf:
            errors.append(f"workflow missing pinned action {sha}")
    checklist = (ROOT / "PUBLICATION-CHECKLIST.md").read_text()
    for needle in ("v0.1.0-alpha.2", "release/v0.1.0-alpha.2", "git push --atomic",
                   "No force", "github-pages", "environment"):
        if needle.lower() not in checklist.lower():
            errors.append(f"publication checklist missing {needle!r}")
    if "v0.1.0-alpha.1 Publication Checklist" in checklist:
        errors.append("checklist still titled alpha.1")
    record("workflow_and_preflight", not errors, {"errors": errors})


def check_evidence_files() -> None:
    errors = []
    # regression results
    rp = ASSIGN / "regression-results.json"
    if not rp.is_file():
        errors.append("missing regression-results.json")
    else:
        r = json.loads(rp.read_text())
        if r.get("discovered") != 380 or r.get("passed") != 380 or r.get("failed") != 0 or r.get("errors") != 0 or r.get("skipped_total", 0) != 0:
            errors.append(f"regression counts not 380/380 clean: { {k:r.get(k) for k in ('discovered','passed','failed','errors','skipped_total')} }")
    # 27B results
    p27 = ASSIGN / "27b-validation-results.json"
    if not p27.is_file():
        errors.append("missing 27b-validation-results.json")
    else:
        d = json.loads(p27.read_text())
        if not d.get("model_identity", {}).get("identity_verified"):
            errors.append("27B identity not verified")
        if not d.get("all_phases_baseline_equal_head") or not d.get("all_phases_fresh_equal_head"):
            errors.append("27B complete-logit parity not all-equal")
        if d.get("decode_commit_evidence", {}).get("committed_decode_forwards") != 1:
            errors.append("27B committed decode forward evidence mismatch")
    sp = ASSIGN / "27b-server-validation.json"
    if not sp.is_file():
        errors.append("missing 27b-server-validation.json")
    else:
        s = json.loads(sp.read_text())
        for key in ("ordinary_load", "nonstream_generation", "streaming_parity",
                    "incremental_continuation", "edited_history_replay",
                    "request_local_seed", "rejected_request_recovery", "clean_shutdown"):
            if key not in s:
                errors.append(f"27b server validation missing {key}")
        if s.get("streaming_parity", {}).get("text_exact_match") is not True:
            errors.append("27b streaming parity not exact")
        if s.get("clean_shutdown", {}).get("shutdown_banner_present") is not True:
            errors.append("27b clean shutdown not confirmed")
    record("validation_evidence", not errors, {"errors": errors})


def main() -> int:
    check_archive_integrity()
    check_production_unchanged()
    check_links_and_site()
    check_privacy()
    check_costs()
    check_benchmarks()
    check_announcements_and_release_notes()
    check_workflow_and_preflight()
    check_evidence_files()
    out = {
        "schema_version": "1.0.0",
        "assignment": "012E",
        "starting_commit": START,
        "head": git("rev-parse", "HEAD").decode().strip(),
        "branch": git("rev-parse", "--abbrev-ref", "HEAD").decode().strip(),
        "all_passed": not failures,
        "failures": failures,
        "checks": checks,
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"all_passed": out["all_passed"], "failures": failures,
                      "checks": {k: v["status"] for k, v in checks.items()}}, indent=2))
    return 0 if out["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
