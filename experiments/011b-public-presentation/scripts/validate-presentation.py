#!/usr/bin/env python3
"""Validate internal links, SVG XML, Bluesky lengths, prohibited claims, and cost ledger parity."""
from __future__ import annotations

import glob
import json
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

MD_FILES = [
    ROOT / "README.md",
    ROOT / "AI-DEVELOPMENT.md",
    ROOT / "CONTRIBUTING.md",
    ROOT / "SECURITY.md",
    ROOT / "THIRD_PARTY_NOTICES.md",
    *sorted((ROOT / "docs").rglob("*.md")),
    *sorted((ROOT / "experiments" / "011b-public-presentation").glob("*.md")),
]

LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")

PROHIBITED_PATTERNS = [
    (r"1\.07e-7", "Stale 008B p-value prohibited by test_release_blockers_008d"),
    (r"8\.29e-7", "Stale 008B p-value prohibited by test_release_blockers_008d"),
    (r"faster than llama\.cpp in general", "Unqualified superiority over llama.cpp"),
    (r"vectorized silu", "Inaccurate vectorized SiLU wording"),
    (r"simd silu", "Inaccurate SIMD SiLU wording"),
    (r"4080|4090|cuda\s+backend|cuda\s+kernel", "Unsupported GPU/CUDA claim"),
]


def check_markdown_links() -> int:
    checked = 0
    broken: list[str] = []
    for fp in MD_FILES:
        txt = fp.read_text(errors="replace")
        # Strip fenced code blocks so regex examples don't trigger link checks
        stripped = re.sub(r"```.*?```", "", txt, flags=re.S)
        for m in LINK_RE.finditer(stripped):
            raw = m.group(1).strip().split()[0]
            if raw.startswith(("http://", "https://", "mailto:", "#")):
                continue
            rel = raw.split("#", 1)[0]
            if not rel:
                continue
            target = (fp.parent / rel).resolve()
            checked += 1
            if not target.exists():
                broken.append(f"{fp.relative_to(ROOT)} -> {raw}")
    assert not broken, "Broken relative Markdown links:\n" + "\n".join(broken)
    return checked


def check_svgs() -> int:
    svgs = sorted(ROOT.glob("assets/**/*.svg")) + sorted(ROOT.glob("site/**/*.svg"))
    for s in svgs:
        ET.parse(s)
    return len(svgs)


def check_bluesky() -> int:
    txt = (ROOT / "docs" / "announcements" / "bluesky-thread.md").read_text()
    posts = re.findall(r"### Post \d+[^\n]*\n([^\n]+)", txt)
    assert len(posts) == 9, f"Expected 9 Bluesky posts, got {len(posts)}"
    for i, p in enumerate(posts, 1):
        assert len(p) <= 270, f"Bluesky Post {i} exceeds 270 chars ({len(p)})"
    return len(posts)


def check_prohibited_and_pii() -> None:
    public_files = [
        ROOT / "README.md",
        ROOT / "AI-DEVELOPMENT.md",
        ROOT / "CONTRIBUTING.md",
        ROOT / "SECURITY.md",
        ROOT / "LICENSE",
        ROOT / "THIRD_PARTY_NOTICES.md",
        *sorted((ROOT / "docs").rglob("*.md")),
        *sorted((ROOT / "site").rglob("*.html")),
        *sorted((ROOT / "assets").rglob("*.svg")),
    ]
    for fp in public_files:
        txt = fp.read_text(errors="replace")
        low = txt.lower()
        assert "gmail.com" not in low, f"gmail.com found in {fp}"
        assert ("/users/" + "<user>") not in low, f"developer path found in {fp}"
        for pat, desc in PROHIBITED_PATTERNS:
            if fp.name == "public-claims-crosscheck.md":
                continue
            assert not re.search(pat, low), f"{desc} matched in {fp}"


def check_cost_ledger() -> None:
    d1 = json.loads((ROOT / "docs" / "development-costs.json").read_text())
    d2 = json.loads((ROOT / "site" / "data" / "development-costs.json").read_text())
    assert d1 == d2, "site/data/development-costs.json out of sync with docs/development-costs.json"
    s = d1["summary"]
    assert s["tracked_metered_api_since_008e_usd"] == 217.99
    assert s["documented_non_overlapping_metered_lower_bound_usd"] == 304.44


def main() -> None:
    n_links = check_markdown_links()
    n_svgs = check_svgs()
    n_posts = check_bluesky()
    check_prohibited_and_pii()
    check_cost_ledger()
    print(f"PASS: {n_links} relative links, {n_svgs} SVGs, {n_posts} Bluesky posts, cost ledger & claims checks passed.")


if __name__ == "__main__":
    main()
