# FORTHBrain 011C — Publication Preflight & Final Push Command

> **EXECUTION STATUS: NOT YET APPROVED FOR EXECUTION**  
> Do **not** execute the publication push until ALL prerequisite gates below are complete:
> 1. Owner approves final branding, presentation, and release notes.
> 2. GitHub account email privacy (`Keep my email addresses private` + `Block command line pushes that expose my email`) is enabled and verified (`121869+ripter@users.noreply.github.com`).
> 3. Empty `ripter/FORTHBrain` GitHub repository is created (with no auto-generated README/license/history).
> 4. Independent final review by **MiniMax M4** passes (`independent-final-review-handoff.md`).
> 5. Namecheap account verification TXT record and DNS records (`namecheap-dns-setup.md` Phases A–B) are completed.
> 6. Local annotated release tag `v0.1.0-alpha.1` is created in `~/dev/FORTHBrain-public` **after** review passes.

---

## 1. Automated Preflight Verification Procedure

Run inside `~/dev/FORTHBrain-public` immediately before tagging and pushing:

```sh
cd ~/dev/FORTHBrain-public

# 1. Confirm current repo is the sanitized public repo (NOT canonical private archive)
git rev-parse --show-toplevel
git remote -v   # Must show: origin git@github.com:ripter/FORTHBrain.git
test ! -f .git/objects/info/alternates

# 2. Confirm repo-local public Git identity
git config --local user.name    # Expected: Chris Richards
git config --local user.email   # Expected: 121869+ripter@users.noreply.github.com

# 3. Confirm clean working tree and expected branch alignment
git status --short --branch     # Must be clean on main
test "$(git rev-parse main)" = "$(git rev-parse release/v0.1.0-alpha.1)"
git for-each-ref                # Must list ONLY refs/heads/main and refs/heads/release/v0.1.0-alpha.1 (plus tag once created)

# 4. Confirm full-history privacy audit Status A & presentation validation PASS
python3 experiments/011c-final-publication-preparation/scripts/audit-public-privacy.py --repo . --ref release/v0.1.0-alpha.1
python3 experiments/011c-final-publication-preparation/scripts/validate-release-011c.py --repo .
python3 -m unittest tests.test_config_portability_011a

# 5. Confirm target GitHub repository exists and is empty
gh repo view ripter/FORTHBrain --json isEmpty,isPrivate,url
```

---

## 2. Final Tag Creation & Proposed Atomic Publication Command

Once preflight passes and independent MiniMax M4 review approves:

```sh
cd ~/dev/FORTHBrain-public

# Create the annotated release tag on the exact reviewed commit
git tag -a v0.1.0-alpha.1 -m "FORTHBrain v0.1.0-alpha.1"

# Verify tag points to exact reviewed main/release commit
test "$(git rev-parse v0.1.0-alpha.1^{commit})" = "$(git rev-parse release/v0.1.0-alpha.1)"

# Single atomic push of ONLY the approved allowlisted references (no --all, --mirror, or --force)
git push --atomic origin \
  refs/heads/main:refs/heads/main \
  refs/heads/release/v0.1.0-alpha.1:refs/heads/release/v0.1.0-alpha.1 \
  refs/tags/v0.1.0-alpha.1:refs/tags/v0.1.0-alpha.1
```
