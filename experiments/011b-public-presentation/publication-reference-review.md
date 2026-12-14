# FORTHBrain 011B — Publication Reference & Ancestry Review

**Action taken:** Local analysis only. **No branches pushed, no tags created, no remote modified.**

---

## 1. Local & Remote Repository References

| Reference | Tip / Target | Ancestry & Privacy Notes |
|---|---|---|
| `refs/heads/main` | `011B` Milestone 5 tip (local) | Primary development branch; retains full development history (`215+` commits, contains Category D personal Gmail in commit headers). |
| `refs/heads/release/v0.1.0-alpha.1` | Created at reviewed `011B` `main` tip (local only) | Retains complete development ancestry from `main`. **BLOCKED FOR PUBLICATION** until Category D commit metadata is remediated. |
| `refs/heads/research/m3-max-optimization-r002` | `0fc033800f7dcf74cbbf6a8e943dd3211779e384` | Checked out in read-only worktree `/Users/<user>/dev/.worktrees/FORTHBrain/r002/`. Do **not** publish directly unless explicitly desired; contains R002 commits with same historical author email. |
| `refs/heads/research/numerical-fidelity-r001` | `ee7126f` | Retained R001 research branch (ancestor / merged history); contains historical author email. |
| `refs/remotes/origin/main` | `da846f3` (`codeberg.org/<redacted-handle>/FORTHBrain.git`) | Existing private/development remote configured locally. |
| Tags (`git tag -l`) | *(none)* | No release tag created in `011B` (`v0.1.0-alpha.1` tag awaits owner approval & privacy clearance). |

---

## 2. Publication Tooling Guardrails

1. **Never run `git push --all` or `git push --tags`:** Blindly pushing all refs would expose unrelated research branches (`r001`, `r002`), unapproved local refs, or un-sanitized history.
2. **Pushing a dedicated branch does not isolate its ancestors:** Pushing `release/v0.1.0-alpha.1` uploads the entire commit DAG reachable from its tip.
3. **Recommended publication procedure (only after owner remediation & authorization):** Export to a separate sanitized mirror, verify `privacy-audit.py --ref <sanitized-branch>` reports Status `A` (or owner-approved `B`), and push **only** the single explicitly named target branch and approved tag (`git push <public-remote> <sanitized-branch>:main` / `v0.1.0-alpha.1`).
