# FORTHBrain 011C — Independent Final Review Handoff (For Fresh MiniMax M4 Session)

**Reviewer:** MiniMax M4 (fresh independent session; **do not** push, tag remotely, modify DNS, or use Claude/Anthropic models)  
**Scope:** Verify publication safety, history equivalence, privacy, branding, domain/Pages config, expenditure reconciliation, and claims consistency directly against the actual repositories.

---

## 1. Exact Repository Locations & References

- **Sanitized publication repository:** `~/dev/FORTHBrain-public`
- **Original private archival repository (read-only reference):** `~/dev/FORTHBrain`
- **Archival pre-export bundle:** `~/dev/FORTHBrain/build/tmp/011c/archive-backup/forthbrain-canonical-pre-export.bundle` (SHA-256 `d18939348bc8dea479a5356cf4ac7965cab06f007a6ccc8ba484a1ec218ad323`)
- **Verified export pair (`history-equivalence-validation.json`):**
  - Original canonical `C_EXPORT`: `4f38d46225aefd8f511d465db5d5ec11309a2f92`
  - Sanitized public `P_EXPORT`: `77498c708fb83369a429968ad91b9ed2a0e01abc`
  - *(One synchronized Milestone 5 documentation commit sits immediately above `C_EXPORT` / `P_EXPORT` on both `main` and `release/v0.1.0-alpha.1` — check live `git rev-parse main` and `git rev-parse release/v0.1.0-alpha.1` in `~/dev/FORTHBrain-public`.)*
- **Intended public branches:** `main`, `release/v0.1.0-alpha.1` (synchronized at the exact same commit)
- **Intended release tag:** `v0.1.0-alpha.1` (**not yet created** — left as a final pre-push owner step contingent on this review passing)
- **Original-to-public commit mapping:** [`history-equivalence-validation.json`](history-equivalence-validation.json) (`220` commits up to `C_EXPORT`/`P_EXPORT`, plus Milestone 5 final commit)

---

## 2. Verification Checklist for MiniMax M4

1. **Privacy & Repository Isolation (`~/dev/FORTHBrain-public`):**
   - Run `python3 experiments/011c-final-publication-preparation/scripts/audit-public-privacy.py --repo ~/dev/FORTHBrain-public --ref release/v0.1.0-alpha.1` (and confirm `privacy_status == "A"`, `0` personal Gmail headers/blobs, `0` `/Users/<dev>` hits, `0` local hostnames, `0` unrelated desktop app/Downloads hits, `0` PNG metadata chunks, `0` secrets, `alternates_exists == false`, `0` backup/replace/stash refs, `0` `r001`/`r002` refs, `0` recovery drafts).
   - Confirm `git -C ~/dev/FORTHBrain-public remote -v` points solely to `git@github.com:ripter/FORTHBrain.git` and local Git config is `Chris Richards <121869+ripter@users.noreply.github.com>`.
2. **History Equivalence & Archive Integrity:**
   - Inspect [`history-equivalence-validation.json`](history-equivalence-validation.json) and [`git-metadata-remediation.md`](git-metadata-remediation.md); verify scientific results, numeric benchmarks, `LICENSE`, and `experiments/` conclusions were not altered by Category C sanitization.
   - Verify canonical `~/dev/FORTHBrain` retains `d0e4128766c981dbbb307cedd5a950c1a72058c0` and `9216312e3473c6376f7e85d7cde9bd4141e1b5fa` intact, `~/dev/.worktrees/FORTHBrain/r002` remains at `0fc033800f7dcf74cbbf6a8e943dd3211779e384`, and `tests/qwen27b-{exec,generate}-009i2b.fs` remain untracked and byte-identical.
3. **Approved Branding (`Colon Definition`):**
   - Verify `assets/branding/forthbrain-colon-definition.svg` is byte-identical to `assets/branding/concepts/forthbrain-colon-definition.svg`, and inspect `README.md` + `site/` derivatives (`docs/visual-identity.md`).
4. **Website, Workflow, Claims & Expenditure:**
   - Run `python3 experiments/011c-final-publication-preparation/scripts/validate-release-011c.py --repo ~/dev/FORTHBrain-public`.
   - Confirm `.github/workflows/deploy-pages.yml` deploys strictly `site/` on `release/v0.1.0-alpha.1` with least-privilege permissions and no tracking.
   - Cross-check all public `011A` benchmark claims (`1.66–1.89×` prefill, `1.47–1.48×` `committed_fwd` decode, `27.72` vs `52.47 GiB` RSS, `~3.4×` 0.8B counter-example) and cost disclosures (`$304.44` AI API + `$67.40` 5-year `forthbrain.org` domain = `$371.84` combined subtotal, `is_complete_project_cost: false`).
5. **Release Blockers & Proposed Command Review:**
   - Confirm remaining blockers documented in [`release-preflight.md`](release-preflight.md) and [`PUBLICATION-CHECKLIST.md`](../../PUBLICATION-CHECKLIST.md) accurately reflect account-level prerequisites (GitHub email privacy, empty `ripter/FORTHBrain` repo creation, Namecheap DNS/TXT verification, Pages/HTTPS post-push setup) and inspect the proposed atomic push command:
     ```sh
     git push --atomic origin \
       refs/heads/main:refs/heads/main \
       refs/heads/release/v0.1.0-alpha.1:refs/heads/release/v0.1.0-alpha.1 \
       refs/tags/v0.1.0-alpha.1:refs/tags/v0.1.0-alpha.1
     ```
