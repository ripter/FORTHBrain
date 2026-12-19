# FORTHBrain Visual Identity Guidelines

**Status:** Approved (`v0.1.0-alpha.1` — Colon Definition Logo; retained for `v0.1.0-alpha.2`)  
**Authoritative Source:** [`assets/branding/concepts/forthbrain-colon-definition.svg`](../assets/branding/concepts/forthbrain-colon-definition.svg) & [`assets/branding/forthbrain-colon-definition.svg`](../assets/branding/forthbrain-colon-definition.svg)  
**License:** MIT (`Copyright (c) 2026 Chris Richards`, see [`../LICENSE`](../LICENSE))

---

## 1. Design Concept

The approved FORTHBrain visual mark represents a **Forth colon definition (`: ... ;`) whose body is an interconnected 3–2–3 neural lattice**:

- **Left:** Forth colon punctuation (`:`) in emerald green (`#278c72`).
- **Center:** 3–2–3 interconnected neural network lattice (8 nodes, 12 edges) in steel blue (`#5288be`).
- **Right:** Forth semicolon punctuation (`;`) in emerald green (`#278c72`).

All derivative icons, wordmarks, headers, favicons, and social cards preserve the exact underlying node topology, edge connectivity, punctuation geometry, and two-color concept directly from the owner-approved source SVG.

---

## 2. Asset Inventory

All vector sources are plain, editable SVG files; rasterized PNG/ICO files are exported directly from the vector sources with embedded metadata chunks stripped (`IHDR`/`IDAT`/`IEND` only).

| Asset | Path | Dimensions / Purpose |
|---|---|---|
| Approved Source SVG (byte-identical copy) | `assets/branding/forthbrain-colon-definition.svg` | `260×115` authoritative Colon Definition mark |
| Approved Source Files (Owner Originals) | `assets/branding/concepts/forthbrain-colon-definition.{svg,png}` | `260×115` SVG / `1560×690` PNG |
| Dark-Surface Transparent Mark | `assets/branding/forthbrain-mark-dark.svg`, `.png` | `260×115` SVG / `1560×690` transparent PNG |
| Light-Surface Transparent Mark | `assets/branding/forthbrain-mark-light.png` | `1560×690` transparent PNG |
| Primary Icon (Transparent & Badged) | `assets/branding/forthbrain-icon.svg`, `forthbrain-icon-{light,dark}.svg` | `256×256` vector marks |
| High-Resolution Transparent Icons | `assets/branding/forthbrain-icon-512.png`, `forthbrain-icon-1024.png` | `512×512`, `1024×1024` transparent PNGs |
| Horizontal Wordmark (Light / Dark) | `assets/branding/forthbrain-wordmark-{light,dark}.{svg,png}` | `600×116` SVG / `1200×232` transparent PNG |
| Full Logo + Tagline (Light / Dark) | `assets/branding/forthbrain-logo-{light,dark}.{svg,png}` | `680×144` SVG / `1360×288` transparent PNG |
| Website Header Lockup (Light / Dark) | `assets/branding/website-header-{light,dark}.svg` | `356×64` compact horizontal navbar lockup |
| README Header Banner (Light / Dark) | `assets/branding/readme-header-{light,dark}.svg` | `790×172` framed banner lockup |
| Favicons | `assets/branding/favicon.svg`, `favicon-{16,32,48,180,192,512}.png`, `favicon.ico` | Vector + multi-size PNG + ICO (`16,32,48`) |
| GitHub Repository Social Preview | `assets/branding/social-preview-github.{svg,png}` | `1280×640` repository social card |
| Bluesky / Link Preview Card | `assets/branding/social-card-bluesky.{svg,png}` | `1200×675` (`16:9`) social post image |
| Square Social Graphic | `assets/branding/social-card-square.{svg,png}` | `1080×1080` square avatar/post card |
| Historical Provisional Concepts | `assets/branding/concepts/concept-{1,2,3}-*.svg` | Retained as historical design records only (superseded) |

---

## 3. Approved Color Palette

| Role | Light Surface Hex | Dark Surface Hex | Usage |
|---|---|---|---|
| **Forth Punctuation Green** | `#278c72` | `#34b392` | Colon (`:`) and semicolon (`;`) punctuation, semantic status accents |
| **Neural Lattice Blue** | `#5288be` | `#68a4df` | Interconnected 3–2–3 neural lattice, `Brain` wordmark accent, interactive links |
| **Primary Foreground** | `#0f172a` | `#f8fafc` | `FORTH` wordmark, headings, primary body copy |
| **Secondary / Tagline Slate** | `#475569` | `#94a3b8` | Tagline, metadata labels, captions |
| **Surface / Canvas** | `#ffffff` / `#f8fafc` | `#0b1220` / `#0f172a` | Page backgrounds, header containers, social card frames |
| **Hairline Border** | `#cbd5e1` | `#334155` | Card and icon badge borders |

---

## 4. Typography & Usage Rules

- **Wordmark & Headings:** System sans-serif (`Helvetica, Arial, sans-serif` in SVGs; `system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif` in CSS), weight `700`.
- **Tagline, Code & Telemetry:** System monospace (`Menlo, Monaco, Consolas, monospace` / `ui-monospace, SFMono-Regular, Menlo, monospace`).
- **Zero external font dependencies:** No commercial fonts, Google Fonts CDNs, or bundled external font files are used.
- **Usage boundaries:**
  - Preserve the exact 3–2–3 node lattice and `: ... ;` punctuation geometry; never substitute a generic brain outline, stacked diamonds, or AI-reinterpreted artwork.
  - Preserve the two-color green + blue identity (light/dark luminance adjustments above are permitted strictly for legibility).
  - Pair `*-light.*` assets with light backgrounds and `*-dark.*` assets with dark backgrounds (via `<picture>` `prefers-color-scheme` in `README.md` and the static website).
  - Official project capitalization: **`FORTHBrain`**.
  - Official tagline: **`The programmable neural computer.`**
