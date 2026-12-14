# FORTHBrain 011C — Original Private History Preservation

**Canonical Private Archival Repository:** `~/dev/FORTHBrain`  
**Independent Pre-Export Archival Bundle:** `build/tmp/011c/archive-backup/forthbrain-canonical-pre-export.bundle`  
**Archival Bundle SHA-256:** `d18939348bc8dea479a5356cf4ac7965cab06f007a6ccc8ba484a1ec218ad323`

---

## 1. Preserved Canonical Repository State

The canonical repository `~/dev/FORTHBrain` was **never rewritten, rebased, squashed, or filter-rewritten**:

- **Starting `011C` `main` & `release/v0.1.0-alpha.1` commit:** `d0e4128766c981dbbb307cedd5a950c1a72058c0` (preserved verbatim in ancestry).
- **Technical `011A` baseline commit:** `9216312e3473c6376f7e85d7cde9bd4141e1b5fa` (preserved verbatim in ancestry).
- **Export commit (`C_EXPORT`):** `4f38d46225aefd8f511d465db5d5ec11309a2f92` (`main` and `release/v0.1.0-alpha.1`).
- **R002 research worktree (`~/dev/.worktrees/FORTHBrain/r002`):** Preserved completely untouched at `0fc033800f7dcf74cbbf6a8e943dd3211779e384`.
- **R001 research branch (`research/numerical-fidelity-r001`):** Preserved completely untouched at `ee7126ffc97a78f2714d97830705cdd1efee555a`.
- **Protected recovery drafts:** `tests/qwen27b-exec-009i2b.fs` (SHA-256 `14538532d98d0bccbf5ddc957b3b8dfca0fce7b03936aecf410cb96117645005`) and `tests/qwen27b-generate-009i2b.fs` (SHA-256 `4f91d6a682983a5c56a026b1bdca9576d96b332677395470504cc6a1abe2fde1`) remain byte-identical and untracked in `~/dev/FORTHBrain`.
- **Historical `experiments/` integrity (`archive-integrity.json`):** `2,600/2,600` baseline `011A` files and `2,621/2,621` baseline `011B` files remain 100% byte-identical in `~/dev/FORTHBrain`.

---

## 2. Verified Archival Bundle Contents

Created via `git bundle create ... --all` and verified via `git bundle verify`:
- `4f38d46225aefd8f511d465db5d5ec11309a2f92 refs/heads/main`
- `4f38d46225aefd8f511d465db5d5ec11309a2f92 refs/heads/release/v0.1.0-alpha.1`
- `0fc033800f7dcf74cbbf6a8e943dd3211779e384 refs/heads/research/m3-max-optimization-r002`
- `ee7126ffc97a78f2714d97830705cdd1efee555a refs/heads/research/numerical-fidelity-r001`
- `da846f3201be47561b40715b43b484be4ae579b1 refs/remotes/origin/main`
- `4f38d46225aefd8f511d465db5d5ec11309a2f92 HEAD`
- `0fc033800f7dcf74cbbf6a8e943dd3211779e384 worktrees/FORTHBrain-r002/HEAD`
