# FORTHBrain 011B — Independent Final Release Review Handoff

**Prepared for:** Independent final release reviewer & project owner  
**Target release candidate branch:** `release/v0.1.0-alpha.1` (local only)  
**Primary development branch:** `main` (preserved intact)

---

## Recommended Final Independent Review Scope

1. **Claims & numerical consistency:** Verify `README.md`, `site/*.html`, `docs/benchmarks.md`, `assets/charts/*.svg`, `docs/releases/v0.1.0-alpha.1.md`, and `docs/announcements/*` strictly match [`../011a-public-release-engineering/authoritative-release-claims.md`](../011a-public-release-engineering/authoritative-release-claims.md) and [`public-claims-crosscheck.md`](public-claims-crosscheck.md).
2. **AI contribution & expenditure audit:** Cross-check `AI-DEVELOPMENT.md`, `docs/development-costs.{md,json}`, `ai-contribution-evidence.md`, and `development-cost-reconciliation.md` for zero double-counting, accurate unrecorded-window disclaimers, and verified model citations.
3. **Privacy & export verification:** Confirm `privacy-audit.py` passes with zero sensitive literals committed, verify the owner-authorized mailmap/sanitized export mirror eliminates personal Gmail metadata before any push, and verify protected recovery drafts (`tests/qwen27b-{exec,generate}-009i2b.fs`) remain untracked and excluded.
4. **Archive & worktree integrity:** Re-run `verify-archive-integrity.py` against `9216312e3473c6376f7e85d7cde9bd4141e1b5fa` and confirm R002 worktree remains untouched at `0fc033800f7dcf74cbbf6a8e943dd3211779e384`.
5. **Clean-environment smoke check (if code or scripts change later):** Re-verify `tests/test_config_portability_011a.py` and quick-start commands from `README.md`.
