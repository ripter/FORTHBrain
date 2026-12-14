# FORTHBrain Visual Identity Guidelines (Provisional)

**Status:** Provisional (Concept 1 — Stack Lattice), subject to final owner approval  
**License:** MIT (`Copyright (c) 2026 Chris Richards`, see [`../../LICENSE`](../../LICENSE))

---

## 1. Asset Inventory

All vector sources are plain, editable SVG files; rasterized PNG/ICO files are generated directly from those SVGs with metadata stripped (`magick -strip`).

| Asset | Path | Dimensions / Purpose |
|---|---|---|
| Primary Icon | `assets/branding/forthbrain-icon.svg` | `128×128` vector mark |
| Primary Logo (Light UI) | `assets/branding/forthbrain-logo-light.svg` | `560×128` icon + wordmark + tagline |
| Primary Logo (Dark UI) | `assets/branding/forthbrain-logo-dark.svg` | `560×128` icon + wordmark + tagline |
| Wordmark (Light / Dark) | `assets/branding/forthbrain-wordmark-{light,dark}.svg` | `320×64` horizontal text lockup |
| Favicon (Vector & Raster) | `assets/branding/favicon.svg`, `favicon-32.png`, `favicon-180.png`, `favicon.ico` | `32×32`, `180×180`, multi-size ICO (`16,32,48`) |
| GitHub Social Preview | `assets/branding/social-preview-github.svg`, `.png` | `1280×640` repository social card |
| Bluesky / Link Preview Card | `assets/branding/social-card-bluesky.svg`, `.png` | `1200×675` (`16:9`) social post image |
| Square Social Card | `assets/branding/social-card-square.svg`, `.png` | `1080×1080` square avatar/post card |
| Concept Alternatives | `assets/branding/concepts/concept-{1,2,3}-*.svg` | Editable SVG exploration set |

---

## 2. Color Palette

| Role | Hex | Usage |
|---|---|---|
| Deep Navy / Canvas | `#0B1220` | Page background (dark mode), social card backdrop |
| Slate Container | `#0F172A` | Icon tile, diagram/chart panels |
| Elevated Border / Card | `#1E293B` / `#334155` | Cards, chip containers, subtle structural gridlines |
| Primary Cyan | `#38BDF8` / `#0EA5E9` / `#0284C7` | Forth stack bars, primary interactive accents, `Brain` wordmark accent |
| Intervention Amber | `#F59E0B` / `#FCD34D` | Apex intervention node, `DEFER` contract highlights, key callouts |
| Light Foreground | `#F8FAFC` / `#E2E8F0` | Primary text on dark surfaces |
| Muted Slate | `#94A3B8` / `#475569` | Secondary labels, taglines, baseline comparison bars |

---

## 3. Typography (Zero Paid / External Fonts)

- **Wordmark & Headings:** System geometric sans-serif stack (`'Helvetica Neue', Helvetica, Arial, sans-serif` in SVGs; `system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif` in CSS), weight `700`, tight tracking (`-0.5px`).
- **Tagline, Code & Telemetry:** System monospace stack (`Menlo, Monaco, Consolas, monospace` / `ui-monospace, SFMono-Regular, Menlo, monospace`).
- No commercial fonts, Google Fonts CDNs, or third-party font files are bundled or requested.

---

## 4. Usage & Clear-Space Rules

- Maintain at least `16px` (or `0.25×` icon width) clear space around the icon tile.
- Pair `forthbrain-logo-light.svg` with light backgrounds (`#FFFFFF` / `#F8FAFC`) and `forthbrain-logo-dark.svg` with dark backgrounds (`#0B1220` / `#0F172A`), using GitHub's `<picture>` `prefers-color-scheme` media tags in `README.md`.
- Do not stretch non-uniformly, recolor the amber intervention node to match the cyan stack bars, or add drop-shadow/3D bevel effects.
- Official tagline capitalization: **`The programmable neural computer.`**
- Official project capitalization: **`FORTHBrain`**.
