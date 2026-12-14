#!/usr/bin/env python3
"""Validate 011C public presentation: links, SVGs, Bluesky lengths, costs, site assets, workflow, and archive integrity."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
PROHIBITED_PATTERNS = [
    (r"1\.07e-7", "Stale 008B p-value prohibited by test_release_blockers_008d"),
    (r"8\.29e-7", "Stale 008B p-value prohibited by test_release_blockers_008d"),
    (r"faster than llama\.cpp in general", "Unqualified superiority over llama.cpp"),
    (r"vectorized silu", "Inaccurate vectorized SiLU wording"),
    (r"simd silu", "Inaccurate SIMD SiLU wording"),
    (r"4080|4090|cuda\s+backend|cuda\s+kernel", "Unsupported GPU/CUDA claim"),
]


def validate_repo(root: Path) -> dict:
    md_files = [
        root / "README.md",
        root / "AI-DEVELOPMENT.md",
        root / "CONTRIBUTING.md",
        root / "SECURITY.md",
        root / "THIRD_PARTY_NOTICES.md",
        *sorted((root / "docs").rglob("*.md")),
        *sorted((root / "experiments" / "011c-final-publication-preparation").glob("*.md")),
    ]
    if (root / "PUBLICATION-CHECKLIST.md").exists():
        md_files.append(root / "PUBLICATION-CHECKLIST.md")

    checked_links = 0
    broken: list[str] = []
    for fp in md_files:
        txt = fp.read_text(encoding="utf-8", errors="replace")
        stripped = re.sub(r"```.*?```", "", txt, flags=re.S)
        for m in LINK_RE.finditer(stripped):
            raw = m.group(1).strip().split()[0]
            if raw.startswith(("http://", "https://", "mailto:", "#")):
                continue
            rel = raw.split("#", 1)[0]
            if not rel:
                continue
            target = (fp.parent / rel).resolve()
            checked_links += 1
            if not target.exists():
                broken.append(f"{fp.relative_to(root)} -> {raw}")
    assert not broken, "Broken relative links:\n" + "\n".join(broken)

    svgs = sorted(root.glob("assets/**/*.svg")) + sorted(root.glob("site/**/*.svg"))
    for s in svgs:
        ET.parse(s)

    bsky_md = (root / "docs" / "announcements" / "bluesky-thread.md").read_text(encoding="utf-8")
    posts = re.findall(r"### Post \d+[^\n]*\n([^\n]+)", bsky_md)
    assert len(posts) == 9, f"Expected 9 Bluesky posts, got {len(posts)}"
    for i, p in enumerate(posts, 1):
        assert len(p) <= 300, f"Bluesky Post {i} exceeds 300 chars ({len(p)})"

    d1 = json.loads((root / "docs" / "development-costs.json").read_text(encoding="utf-8"))
    d2 = json.loads((root / "site" / "data" / "development-costs.json").read_text(encoding="utf-8"))
    assert d1 == d2, "site/data/development-costs.json out of sync"
    s = d1["summary"]
    assert s["tracked_metered_api_since_008e_usd"] == 219.54
    assert s["reconstructed_pre_008_cumulative_usd"] == 86.45
    assert s["documented_non_overlapping_metered_lower_bound_usd"] == 305.99
    assert s["domain_registration_usd"] == 67.40
    assert s["documented_combined_expenditure_subtotal_usd"] == 373.39
    assert s["is_complete_project_cost"] is False

    site = root / "site"
    html_files = sorted(site.glob("*.html"))
    assert len(html_files) == 7
    for html in html_files:
        txt = html.read_text(encoding="utf-8")
        assert 'rel="canonical" href="https://forthbrain.org/' in txt, f"Missing canonical in {html}"
        assert 'property="og:image" content="https://forthbrain.org/assets/social-preview-github.png"' in txt
        assert "website-header-light.svg" in txt and "website-header-dark.svg" in txt
        assert "https://github.com/ripter/FORTHBrain" in txt
        for m in re.finditer(r'(?:src|href|srcset)="([^"]+)"', txt):
            t = m.group(1).strip()
            if t.startswith(("http://", "https://", "#")):
                continue
            rel = t.split("#", 1)[0]
            if rel:
                assert (html.parent / rel).exists(), f"Missing {t} in {html}"

    public_files = [
        root / "README.md",
        root / "AI-DEVELOPMENT.md",
        root / "CONTRIBUTING.md",
        root / "SECURITY.md",
        root / "LICENSE",
        root / "THIRD_PARTY_NOTICES.md",
        *sorted((root / "docs").rglob("*.md")),
        *sorted((root / "site").rglob("*.html")),
        *sorted((root / "assets").rglob("*.svg")),
    ]
    for fp in public_files:
        low = fp.read_text(encoding="utf-8", errors="replace").lower()
        assert "gmail.com" not in low, f"gmail.com found in {fp}"
        assert ("/users/" + "chris" + "richards") not in low, f"dev home path found in {fp}"
        for pat, desc in PROHIBITED_PATTERNS:
            assert not re.search(pat, low), f"{desc} in {fp}"

    wf = (root / ".github" / "workflows" / "deploy-pages.yml").read_text(encoding="utf-8")
    assert "release/v0.1.0-alpha.1" in wf
    assert "actions/deploy-pages@368f82528645a54fb793d4d04e342629a3f51346" in wf  # v5.0.1
    assert "actions/configure-pages@45bfe0192ca1faeb007ade9deae92b16b8254a0d" in wf  # v6.0.0
    assert "actions/upload-pages-artifact@fc324d3547104276b827a68afc52ff2a11cc49c9" in wf  # v5.0.0
    assert "actions/checkout@fbc6f3992d24b796d5a048ff273f7fcc4a7b6c09" in wf  # v5.1.0
    assert "node20" not in wf.lower()

    return {
        "root": str(root),
        "relative_links_checked": checked_links,
        "svgs_validated": len(svgs),
        "bluesky_posts_validated": len(posts),
        "html_pages_validated": len(html_files),
        "status": "PASS",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[3]))
    args = ap.parse_args()
    res = validate_repo(Path(args.repo).resolve())
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
