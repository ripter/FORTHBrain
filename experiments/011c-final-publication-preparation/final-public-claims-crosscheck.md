# FORTHBrain 011C — Final Public Claims & Expenditure Cross-Check

**Baseline truth sources:**
- [`../011a-public-release-engineering/authoritative-release-claims.md`](../011a-public-release-engineering/authoritative-release-claims.md)
- [`../011a-public-release-engineering/public-benchmark-results.md`](../011a-public-release-engineering/public-benchmark-results.md)
- [`docs/development-costs.json`](../../docs/development-costs.json)
- [`AI-DEVELOPMENT.md`](../../AI-DEVELOPMENT.md)

---

## 1. Benchmark Claims Parity

Checked across `README.md`, `docs/benchmarks.md`, `docs/faq.md`, `docs/releases/v0.1.0-alpha.1.md`, `docs/releases/github-release-v0.1.0-alpha.1.md`, `docs/announcements/*`, and `site/{index,benchmarks,faq}.html`:
- **27B best measured per engine (`{8, 10, 12, 16}` threads, `n=5` medians, CPU-only, opt-in `--gemm r002 --elem native` `B=8` vs pinned `llama.cpp` `fe14cad5` `repack=1`):**
  - Prefill: `20.43` / `19.25` tok/s (`12t`) vs `10.82` / `11.58` tok/s (`16t`) = **`1.66–1.89×` (`+66%–89%`)** — consistent everywhere.
  - Decode (`committed_fwd`): `4.044` / `4.004` tok/s (`10t`) vs `2.734` / `2.733` tok/s (`12t`) = **`1.47–1.48×` (`+47%–48%`)** — consistent everywhere.
- **Matched 10-thread RSS:** `27.72 GiB` (FORTHBrain) vs `52.47 GiB` (`llama.cpp repack=1`, `29.56 GiB` `repack=0`) — consistent everywhere.
- **Small-model counter-example (`Qwen3.5-0.8B` CARD prefill, `009I.6.R`):** pinned `llama.cpp` ~`3.4×` faster (`155.3` vs `45.3 tok/s`) — explicitly disclosed everywhere.
- **Prohibited claims:** `0` instances of unqualified `llama.cpp` superiority, vectorized SiLU/sigmoid claims, `008B` stale p-values, or implemented Metal/Qwen4/Brainware claims.

---

## 2. Expenditure & AI Disclosure Parity

- **AI metered API lower bound:** `$304.44` USD (`$86.45` pre-`008` + `$217.99` since `008E`).
- **Domain registration (`2026-12-14`, Namecheap, 5 years):** `$67.40` USD (`$66.40` + `$1.00` ICANN; domain privacy `$0.00`), separated from AI expenditure.
- **Combined documented subtotal:** `$371.84` USD (`is_complete_project_cost: false`), explicitly excluding unrecorded windows (`008`–`008D`, `009I.6.R`), subscriptions, local compute, hardware, electricity, and human time.
- **Verified model contributors:** `Gemini 4 Neon`, `Gemini 4 Carbon`, `Gemini 4 Hydrogen`, `DeepSeek V4/V4.1 Flash`, `OpenAI GPT-6.1 Terra`, `OpenAI GPT-6.2 Sol`, `MiniMax-M4`, and local `Qwen4-35B-A3B` (as reviewer only). No unverified contributors added.
