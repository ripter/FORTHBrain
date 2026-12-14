# FORTHBrain 011C — Approved Colon Definition Branding Integration

**Approved Design:** Two-color **Colon Definition** logo (`: <3-2-3 neural lattice> ;`)  
**Owner-Provided Source Files (Preserved Intact):**
- `assets/branding/concepts/forthbrain-colon-definition.svg` (`260×115`, SHA-256 `6b58b3a171e06ff502cce067e0600da0a32926b9dd7f2a09eac8ffc0972bbe82`)
- `assets/branding/concepts/forthbrain-colon-definition.png` (`1560×690`, SHA-256 `4b5b770019fb13e7f28198a1ecc1a2276101c7057300c8a1b386c54cf097e47f`)
- Byte-identical copy at active branding root: `assets/branding/forthbrain-colon-definition.svg` (`cmp -s` verified)

---

## 1. Visual Verification of Supplied Assets

Both supplied files (`forthbrain-colon-definition.svg` and `forthbrain-colon-definition.png`) were inspected directly:
- **Left punctuation (`:`):** Two emerald green (`#278c72`) circles (`cx="20"`, `cy="36"` and `"79"`, `r="8"`).
- **Center neural lattice:** Interconnected 3–2–3 topology (8 nodes `r="6"` at `x=62, 130, 198`; 12 edges `stroke-width="2"`, `opacity=".8"`) in steel blue (`#5288be`).
- **Right punctuation (`;`):** Emerald green (`#278c72`) upper dot (`cx="240"`, `cy="36"`, `r="8"`) and semicolon tail path (`d="M232 71 H248 V80 Q246 93 234 98 L231 92 Q240 87 239 82 H232 Z"`).
- **Correspondence:** The `1560×690` PNG (`6×` scale of `260×115`) matches the SVG node coordinates, edge connectivity, punctuation geometry, and colors cleanly.

---

## 2. Derivative Asset Suite & Metadata Hygiene

All derivatives were generated programmatically from the exact Colon Definition geometry (no image-generation models, no brain outlines, no stacked diamonds, no topology changes). Dark-background variants adjust only luminance (`#34b392` green, `#68a4df` blue) for legibility on `#0B1220` / `#0F172A` canvases.

| Derivative Asset | Format / Size | Purpose |
|---|---|---|
| `assets/branding/forthbrain-icon.svg` | `256×256` SVG | Transparent primary square icon |
| `assets/branding/forthbrain-icon-{light,dark}.svg` | `256×256` SVG | Light and dark badged square icons |
| `assets/branding/forthbrain-icon-{512,1024}.png` | `512×512`, `1024×1024` RGBA PNG | High-resolution transparent icon exports |
| `assets/branding/forthbrain-mark-{light,dark}.png`, `forthbrain-mark-dark.svg` | `1560×690` RGBA PNG / `260×115` SVG | Standalone horizontal Colon Definition marks |
| `assets/branding/forthbrain-wordmark-{light,dark}.{svg,png}` | `600×116` SVG / `1200×232` RGBA PNG | Horizontal `FORTHBrain` wordmark lockup |
| `assets/branding/forthbrain-logo-{light,dark}.{svg,png}` | `680×144` SVG / `1360×288` RGBA PNG | Full logo with tagline |
| `assets/branding/website-header-{light,dark}.svg` | `356×64` SVG | Compact responsive website navbar lockup |
| `assets/branding/readme-header-{light,dark}.svg` | `790×172` SVG | Framed `README.md` banner lockup (`<picture>` `prefers-color-scheme`) |
| `assets/branding/favicon.svg`, `favicon-{16,32,48,180,192,512}.png`, `favicon.ico` | Vector + multi-size PNG + ICO (`16,32,48`) | Browser & Apple touch favicons |
| `assets/branding/social-preview-github.{svg,png}` | `1280×640` | GitHub repository social preview card |
| `assets/branding/social-card-bluesky.{svg,png}` | `1200×675` (`16:9`) | Bluesky / Open Graph social card |
| `assets/branding/social-card-square.{svg,png}` | `1080×1080` | Square social card |

- **Metadata stripping:** All 17 generated PNGs were verified via PNG chunk inspection to contain **only** `IHDR`, `IDAT`, and `IEND` chunks (`0` `tEXt`, `zTXt`, `iTXt`, `tIME`, or `eXIf` chunks).
- **Historical concepts preserved:** `assets/branding/concepts/concept-{1,2,3}-*.svg` remain untouched as historical design records.
- **Guidelines updated:** `docs/visual-identity.md` marks the Colon Definition design as current (`v0.1.0-alpha.1`) and replaces provisional Concept 1 references in active presentation (`README.md`, `site/`).
