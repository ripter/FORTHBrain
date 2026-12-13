# 009I.6.R2 — Release Preparation Recommendations

**Reviewer:** Qwen4-35B-A3B (local). **Status:** recommendations only. Nothing here
authorizes publication, a release, a tag, a push, a license change, a production-default
change, or blocker fixes. This review did not modify production code, README, numerical
contracts, or execution defaults.

## 1. Overall assessment

**B — Specific claims require correction or additional qualification before release
preparation can produce publishable material.** The technical core (native kernels,
numerical parity, matched benchmark methodology, archive discipline) is independently
supported. The public surface (README figures, first-run path, test reproducibility,
model acquisition, claim wording) is not yet publishable. I concur with MiniMax's B
assessment and with all five of its blockers.

## 2. Recommended order of work for 011A (and predecessors)

Ordered by dependency, not effort:

1. **RB-2 — Gforth acquisition documentation.** Everything else depends on a newcomer
   being able to install the runtime. Small, bounded.
2. **RB-1 — no-build portable path.** Fix the loader fallback (or the docs + server
   portable mode) so the quick start works on a fresh clone. This is the first-run
   experience; it gates every demonstration.
3. **RB-5 — engine-only build documentation.** Document the script sequence and make
   `build-opt-007a.sh` skip gracefully without pinned GGML headers (it builds a
   competitor, not the engine).
4. **X1 — README correctness pass.** Replace the stale 27B figures (2.6 tok/s decode,
   0.87 tok/s prefill), the stale roadmap row, and the supported-matrix "about 1
   token/s" line with the current qualified numbers; document `/gemm`, `/elem`,
   `--gemm`, `--elem`, `FORTHBRAIN_GEMM`, `FORTHBRAIN_ELEM`. This is a publication gate,
   not polish.
5. **RB-3 — test-suite parameterization.** Env-var/config overrides for model and Gforth
   paths across the 32 Python files and the hard-coded `.fs` probes; keep `experiments/`
   untouched. Without this, no outsider can validate the "364/364" claim.
6. **RB-4 — activation example.** Port `examples/activation-research-demo.fs` to the
   current API using the archived feasibility probe as the basis; keep the 008 errata
   boundary in the example's comments.
7. **X3 — model acquisition decision (owner).** Document a source for the Qwen GGUFs or
   state "supplied separately" and re-scope demos to SmolLM2 where quality permits.
8. **Claims wording enforcement.** Apply the recommendations in
   `independent-public-claims-matrix.md` §1 (B1/B2 wording, thread-count and prompt-length
   qualifiers, historical-vs-current separation, the "bounded token sequences" rule for
   any llama.cpp numerical sentence). Consider a small review checklist or lint for
   claims containing "llama.cpp" + "identical/equivalent".
9. **Demonstrations.** Prepare A/B/C per `demonstration-readiness.md` (009I.6.R) with the
   RB fixes in place; smallest practical environment per demo: A = SmolLM2-135M portable
   or native; B = Qwen3.5-0.8B server + SillyTavern (or SmolLM2 for the connection path);
   C = SmolLM2 + the fixed activation example.
10. **Comprehensive publication audit (former 011A scope, refined).** See §4.
11. **Independent release-readiness re-review** after the above, then owner-authorized
    publication.

Optional, owner decision (carried from 009I.6.R, unchanged): making `--elem native` the
default for the two Qwen configurations. Evidence supports it; a default change should be
followed by a full broad regression under the new default. Not a blocker either way —
every published number simply names its flags.

## 3. Benchmark decisions needed before headlines are frozen

| Decision | Recommendation |
|---|---|
| Which llama.cpp figures | The 009I.6.R matched figures (B1), with both repack modes tabulated and every qualifier attached. Keep 73 %/46 % only as an explicitly dated historical row, or drop it. |
| Thread-count sweep | If the 2.2–2.3× figure is to be a headline, run llama.cpp W3 at 10/12 threads (and ideally 16) once, cheaply, so the "tested configuration" is defensible as near-best-case for llama.cpp. Not required if the qualifier "at 10 threads for both engines" is prominent. |
| Repetitions | llama.cpp W3 n=2 is thin. If re-measuring anyway (thread sweep), raise W3 to n≥5 on both sides. |
| Long-prompt check | One llama.cpp + FORTHBrain run at the 185-token card prompt would close the most obvious generalization question at trivial cost (minutes, not the full campaign). Recommended but optional. |
| 27B at owner context (16384) | Not needed for the preview headline; the benchmark ran at 4096 and says so. Defer. |
| Re-measurement host state | Any re-run should follow the 009I.6.R protocol: host gate, sequential heavy processes, snapshots, conservative ranges, and awareness that a preceding 55.8 GB process costs the native configurations 4–5 % for one subsequent run. |

## 4. Recommended scope for the comprehensive 011A publication audit

Carried from `preliminary-publication-audit.md` §8 with additions from this review:

1. Full-text review of `experiments/` for personal data, private prompts, third-party
   text (preliminary pattern scan was clean; full-text review still owed).
2. Owner decisions: `CLAUDE.md` / `.claude/settings.json` publication; commit author
   metadata (203 commits under owner identity incl. email, 2 under MiniMax identity);
   archive size (127 MiB working tree) vs hosting platform.
3. Developer-path parameterization verification after RB-3 (re-count tracked files;
   note the count grows with each new archive — target `tests/`, `tools/`, `backends/`
   only).
4. "Superseded results and corrections" index: 009I.5C contamination, R002.E/C retractions
   (E1/E2 bandwidth figures, SMMLA nw=10), 008B/008D activation errata, 009I.4D hardware
   line, README stale figures (fixed by X1), R001 accuracy-claim wording.
5. License confirmation (MIT + copyright line) and THIRD_PARTY_NOTICES accuracy at
   release time; the four unresolved distribution questions remain owner/legal items.
6. New: annotate or normalize the 009I.6.R JSON decode-convention fields (X2).
7. New: confirm no `.gguf`, weights, credentials or generated binaries are tracked at the
   release commit (re-run the publication-audit scans at the final commit).

## 5. What must NOT happen in release preparation

- No generalization of the 55-token benchmark beyond its stated configuration.
- No publication of 009I.5C contaminated timings or retracted R002 figures.
- No "bit-identical to llama.cpp" wording.
- No attribution of future capabilities (Metal, Qwen4, MoE, Brainware, training, tool
  calling, vision, MTP, concurrent Brains) to the current release.
- No history rewrite, no archive editing, no blanket staging, no push without explicit
  owner authorization.