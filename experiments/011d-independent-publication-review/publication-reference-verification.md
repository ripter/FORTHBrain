# 011D — Publication Reference Verification

**Purpose:** Confirm that the sanitized public repository is fully independent of the original
private repository, that only the intended references exist, and that the original-to-public commit
mapping and its reports expose no private information.

---

## 1. Intended Publication References

| Reference | State at review | Intended for publication |
|---|---|---|
| `refs/heads/main` | `b1125bee8b68767a780e06926e232ba93b22080f` (pre-review) | Yes |
| `refs/heads/release/v0.1.0-alpha.1` | `b1125bee8b68767a780e06926e232ba93b22080f` (pre-review) | Yes |
| `refs/tags/v0.1.0-alpha.1` | **not created** (correctly deferred) | Yes, after owner approval |

`git for-each-ref` lists **only** the two branches. There are **0** tags.

---

## 2. Isolation Checks

| Check | Result |
|---|---|
| Shared Git object storage | **None** — public pack is a distinct file with link count 1; no hardlink or alternates sharing with the private repository |
| `.git/objects/info/alternates` | **Absent** |
| `objects/info/http-alternates` | Absent |
| Unsanitized ancestry | **None** — every public commit maps 1:1 to a sanitized original commit; no merge or cherry-pick from the private repository |
| `refs/original/*`, `refs/replace/*`, `refs/stash` | **0** |
| Research branches (`r001`, `r002`) | **Absent** |
| Remote-tracking refs | **0** (remote configured but never fetched) |
| Protected recovery drafts | **Absent** from the public repository (still untracked and byte-identical in the private repository) |
| Unreachable objects | **0** (`git fsck --unreachable` clean; single pack; `count: 0` loose objects) |
| Shallow clone / grafts | None |
| Installed hooks | **0** (only samples) |
| Reflogs | Only the public identity appears; no private identity |
| Remote | `origin` → `git@github.com:ripter/FORTHBrain.git` (fetch and push) |
| Repo-local identity | `Chris Richards <121869+ripter@users.noreply.github.com>` |
| Git config | No extra sections beyond `core`, `user`, `remote.origin` |

**Conclusion:** the public repository is a standalone repository. Nothing in the intended
publication operation can expose private history: the push sends only the three allowlisted refs,
requires no force, and carries no object that is not reachable from them.

---

## 3. Original-to-Public Commit Mapping

- The mapping in `experiments/011c-final-publication-preparation/history-equivalence-validation.json`
  contains **220** entries (original SHA → public SHA, author timestamp, subject, public author).
- **Every** public SHA resolves in the public repository and **every** original SHA resolves in the
  private repository (independently verified).
- **Privacy of the mapping and its reports:** the mapping file, the 011C reports, and the 011A/011B
  audit documents were scanned as ordinary blobs in the independent full-history privacy scan.
  They contain **no** private email address, OS account name, private hostname, legacy handle, or
  credential. Original commit SHAs are opaque identifiers and do not reveal private metadata.
- The mapping intentionally records only the **public** author identity for each commit.

---

## 4. Publication Command Review

The proposed command is correct for the actual repository and intended remote:

```sh
git push --atomic origin \
  refs/heads/main:refs/heads/main \
  refs/heads/release/v0.1.0-alpha.1:refs/heads/release/v0.1.0-alpha.1 \
  refs/tags/v0.1.0-alpha.1:refs/tags/v0.1.0-alpha.1
```

- It publishes exactly the three approved references and nothing else.
- It uses `--atomic`, so a partial publication cannot occur.
- It requires **no** force push: the remote repository must be empty (or in an explicitly approved
  state) before publication.
- The tag must be an **annotated** tag created in the public repository after this review, so that
  tagger metadata uses the repo-local public identity (see `final-publication-preflight.md`).

**Outstanding owner action:** the `ripter/FORTHBrain` GitHub repository does not yet exist. It must
be created **empty** (no auto-generated README, license, or `.gitignore`) before the push.

---

## 5. Note on Branch Alignment After This Review

This review commits verification evidence **only on `release/v0.1.0-alpha.1`**. `main` is therefore
left at the previously approved candidate commit and is an ancestor of the release branch. This is a
deliberate, non-destructive state:

- `git merge-base --is-ancestor main release/v0.1.0-alpha.1` → true.
- The owner may fast-forward `main` to the release commit at any time without force
  (`git push origin release/v0.1.0-alpha.1:main`), or leave `main` behind — both are valid, and the
  publication command in `final-publication-preflight.md` works in either case.
