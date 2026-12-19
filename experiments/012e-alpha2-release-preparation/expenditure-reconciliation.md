# 012E — Expenditure reconciliation (cutoff `2026-12-19`)

The active ledger lives in `docs/development-costs.json` (byte-identical to
`site/data/development-costs.json`) and the human summary in
`docs/development-costs.md`.

## Arithmetic

| Step | Included metered AI (USD) | Note |
|---|---:|---|
| Pre-`008` cumulative snapshot (`001`–`007D`) | 86.45 | confirmed archived JSON; supersedes `72.94` |
| Tracked subtotal since `008E` through `011E` (prior ledger): `215.43 + 2.56 + 1.55 + 1.05` | 220.59 | previous active subtotal; not double-counted |
| `012C` recovery/evidence closeout — Kimi Pro Latest (`~moonshotai/kimi-pro-latest`) | 1.69 | owner-confirmed metered charge; new incremental entry |
| `012D` independent verification — MiniMax-M4 (`openrouter/minimax/minimax-m4`) | 2.54 | owner-confirmed metered charge; new incremental entry |
| **Tracked metered subtotal since `008E`** | **224.82** | `215.43 + 2.56 + 1.55 + 1.05 + 1.69 + 2.54` |
| **Documented non-overlapping metered AI lower bound** | **311.27** | `86.45 + 224.82` |
| Domain registration (`forthbrain.org`, 5-year Namecheap) | 67.40 | separate `infrastructure_domain` entry |
| **Documented combined expenditure subtotal** | **378.67** | `311.27 + 67.40` |

The combined additional confirmed `012C`/`012D` expenditure is `$4.23`, reconciled
without duplicate counting: neither charge had a prior ledger row.

## Explicit exclusions / non-monetized items

- **012A and 012B — local Qwen4-35B-A3B:** local `llama-server` inference; zero
  metered API fee; local hardware/electricity excluded.
- **012C implementation — OpenAI GPT-6.2 Astra (`openai/gpt-6.2-astra#high`):**
  recorded runtime provenance; subscription allowance consumption is not an
  established dollar expenditure and is not assigned a monetary value.
- **012E — DeepSeek Flash Latest (`~deepseek/deepseek-flash-latest`):** metered
  API session, but this harness exposes no reliable session-cost telemetry and no
  owner-supplied invoice figure was available at preparation time. The ledger
  carries a `reported_cost: null` / `verification_status: unknown` entry and does
  not include or estimate a dollar amount.
- **012A adversarial review:** subscription-based; no metered cost known; no
  figure invented. The review used a fictional Anthropic-researcher role-play
  framing; Anthropic did not commission, conduct, or participate.
- **Other exclusions:** unrecorded historical API windows (`008`–`008D`,
  `009I.6.R`), subscriptions/allowances, local compute, Apple M3 Max hardware,
  electricity, and human engineering time.

## Synchronized surfaces checked

- `docs/development-costs.json` / `site/data/development-costs.json` (byte-identical)
- `docs/development-costs.md`
- `README.md`, `docs/faq.md`, `site/index.html`, `site/faq.html`, `site/ai-development.html`
- `AI-DEVELOPMENT.md`
- `docs/releases/v0.1.0-alpha.2.md`, `docs/releases/github-release-v0.1.0-alpha.2.md`
- `docs/announcements/ready-to-post/*` and the owner-reviewed adversarial-review article

Verification is recorded in `final-validation.json` (`cost_ledger_arithmetic`).
