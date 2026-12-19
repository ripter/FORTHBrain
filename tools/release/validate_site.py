#!/usr/bin/env python3
"""Validate the public static website and active Markdown links.

This is the repository's shared static-site publication validator.  The same
checks run in the GitHub Pages workflow (against the exact tagged commit) and
in ``make release-check`` preflight.  It reuses the validation rules that were
previously inline in ``.github/workflows/deploy-pages.yml`` and adds Markdown
link checking for the active public documentation surfaces.
"""
from __future__ import annotations

import argparse
import html.parser
import json
import re
import sys
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

REQUIRED_PAGES = [
    "index.html",
    "benchmarks.html",
    "programmable.html",
    "architecture.html",
    "ai-development.html",
    "history.html",
    "faq.html",
    "styles.css",
    "config.js",
    "data/development-costs.json",
]
ALLOWED_EXTS = {".html", ".css", ".js", ".json", ".svg", ".png", ".ico", ".md"}


class HTMLStructureCheck(html.parser.HTMLParser):
    VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input",
            "link", "meta", "param", "source", "track", "wbr"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack = []
        self.errors = []

    def handle_starttag(self, tag, attrs):
        if tag not in self.VOID:
            self.stack.append(tag)

    def handle_endtag(self, tag):
        if not self.stack:
            self.errors.append(f"unexpected </{tag}>")
            return
        if self.stack[-1] == tag:
            self.stack.pop()
        elif tag in self.stack:
            while self.stack and self.stack[-1] != tag:
                self.stack.pop()
            if self.stack:
                self.stack.pop()
        else:
            self.errors.append(f"mismatched </{tag}>")


def validate_site(root: Path) -> list[str]:
    errors: list[str] = []
    site = root / "site"
    for rel in REQUIRED_PAGES:
        if not (site / rel).is_file():
            errors.append(f"missing required site file: site/{rel}")
    docs_costs = root / "docs/development-costs.json"
    site_costs = site / "data/development-costs.json"
    if docs_costs.is_file() and site_costs.is_file():
        try:
            d = json.loads(docs_costs.read_text(encoding="utf-8"))
            s = json.loads(site_costs.read_text(encoding="utf-8"))
            if d != s:
                errors.append("site/data/development-costs.json differs from docs/development-costs.json")
        except Exception as exc:  # noqa: BLE001 - report malformed JSON cleanly
            errors.append(f"invalid development-costs JSON: {exc}")
    else:
        errors.append("missing docs/development-costs.json or site/data/development-costs.json")

    for svg in sorted(site.rglob("*.svg")):
        try:
            ET.parse(svg)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"SVG parse error {svg.relative_to(root)}: {exc}")

    for fp in sorted(site.rglob("*")):
        if fp.is_file() and fp.suffix not in ALLOWED_EXTS:
            errors.append(f"unexpected file type in site/: {fp.relative_to(root)}")

    for html_path in sorted(site.glob("*.html")):
        txt = html_path.read_text(encoding="utf-8")
        low = txt.lower()
        if "gmail.com" in low:
            errors.append(f"personal email string found in {html_path.relative_to(root)}")
        if re.search(r"/users/[a-z0-9]", low):
            errors.append(f"developer home path found in {html_path.relative_to(root)}")
        if any(x in low for x in ("google-analytics", "googletagmanager", "fonts.googleapis.com")):
            errors.append(f"disallowed external script/font reference in {html_path.relative_to(root)}")
        for m in re.finditer(r'(?:src|href|srcset)="([^"]+)"', txt):
            target = m.group(1).strip()
            if target.startswith(("http://", "https://", "#")):
                continue
            rel_target = target.split("#", 1)[0]
            if rel_target and not (html_path.parent / rel_target).exists():
                errors.append(f"missing asset/route {target} referenced by {html_path.relative_to(root)}")
        parser = HTMLStructureCheck()
        parser.feed(txt)
        if parser.errors:
            errors.append(f"HTML structure issues in {html_path.relative_to(root)}: {parser.errors[:3]}")

    md_files = [root / "README.md", root / "AI-DEVELOPMENT.md",
                root / "PUBLICATION-CHECKLIST.md", root / "SECURITY.md",
                root / "CONTRIBUTING.md"]
    if (root / "docs").is_dir():
        md_files += sorted((root / "docs").rglob("*.md"))
    checked_links = 0
    for md in md_files:
        if not md.is_file():
            continue
        text = re.sub(r"```.*?```", "", md.read_text(encoding="utf-8"), flags=re.S)
        for m in re.finditer(r"\[[^\]]*\]\(([^)]+)\)", text):
            target = m.group(1).strip().split()[0].strip("<>")
            if not target or target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            path_part = urllib.parse.unquote(target.split("#", 1)[0])
            if not path_part:
                continue
            cand = (md.parent / path_part) if not path_part.startswith("/") else root / path_part.lstrip("/")
            checked_links += 1
            if not cand.exists():
                errors.append(f"broken markdown link {target} in {md.relative_to(root)}")
    return errors, checked_links


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=str(ROOT), help="repository root (default: this checkout)")
    args = parser.parse_args(argv)
    root = Path(args.repo).resolve()
    result = validate_site(root)
    if isinstance(result, tuple):
        errors, checked_links = result
    else:
        errors, checked_links = result, 0
    print(json.dumps({
        "validator": "site",
        "all_passed": not errors,
        "checked_links": checked_links,
        "errors": errors,
    }, indent=2))
    if not errors:
        print("Static site validation passed.")
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
