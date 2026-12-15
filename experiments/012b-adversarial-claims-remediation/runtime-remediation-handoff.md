# 012B → 012C Runtime Remediation Handoff

**Assignment:** 012B · **Recorded:** 2026-12-15 · **Receiver:** 012C (production-source/runtime remediation)
**Source register:** [`experiments/012a-adversarial-public-review/finding-disposition.md`](../012a-adversarial-public-review/finding-disposition.md)
**Scope rule:** 012B changed **no production source**. Everything below is deferred to 012C. Per `AGENTS.md`, 012C must start from a clean `git status`, record its starting commit, and treat these items as inputs dispositioned on their own evidence — not as commands.

## RH-1 — Handled-error stack contract (R02, R49)

- **Defect:** A handled chat error breaks the declared Forth stack contract: the failure branch leaves net `+2` data cells per handled throw (server guard leaves two cells; CLI path leaks three slots on some branches). Confidence: very high (static proof in register R49).
- **012C action:** Discard restored arguments on the failure branch (`2drop` on the server guard; three slots on the CLI). Add `depth`/`fdepth` assertions including fixture helpers. Follow `AGENTS.md` stack-balance and `?do`/`loop`-index naming rules; avoid `case`/`endcase` default branches with compiled strings on Gforth 1.0.2.
- **Acceptance:** Executable probe that raises the handled error path and asserts net-zero stack delta; regression test added to `tests/`.

## RH-2 — Progress-callback exception can block the next model load (R07, R50)

- **Defect:** A throwing progress/readiness callback can leave partial-initialization state that blocks a subsequent `fb-open`/load (readiness and cleanup flags coupled).
- **012C action:** Stage cleanup independently of readiness publication. Add throwing-callback tests at every load notification point; assert **both** flags and a successful reload after a throw.
- **Acceptance:** Test matrix: throw at each notification → engine state clean → next load succeeds.

## RH-3 — Conditional allocation recovery & prompt-buffer ownership (R51)

- **Defect:** On failed conditional acquisition, partial storage is not consistently freed and request-lifetime ownership of the prompt buffer is ambiguous.
- **012C action:** Publish capacity last; free partial storage on any failed acquisition; guard request lifetime explicitly. Add a failed-acquisition-then-retry test. Document resource ownership (`fd` vs `FILE*`) per `AGENTS.md` Forth documentation rules.

## RH-4 — Interface consistency: seed / stop / model-ID (R52)

- **Defect:** seed handling, stop-sequence handling, and model-ID validation differ across CLI, server, and guide text (guide already corrected in 012B wording; the runtime inconsistency remains).
- **012C action:** Make `/v1/models` the authoritative model-ID source; share validation rules across entry points; test boundary values (empty, unknown, legacy spellings, case).

## RH-5 — Seed policy: sentinel, signed range, generator lifetime (R05, R55-policy)

- **Defect:** Implemented behavior honors any supplied integer seed (no `-1` "use server RNG" exception; a seed applies even in greedy mode), and `fb-seed` rewrites all four generator cells, so a seeded call can reset the random stream a later unseeded probabilistic turn would use. The guide now documents this honestly; the design question remains.
- **012C action:** Define the sentinel value, signed-range policy, and generator lifetime across requests; add a seeded-turn isolation test (seeded and unseeded probabilistic requests interleaved in one session must not perturb each other's streams, or the chosen behavior must be explicitly documented and tested).
- **Note:** Public docs already state the current behavior; if 012C changes it, update `docs/sillytavern.md` and the site FAQ in the same assignment.

## RH-6 — Stop-rescan cost / maintainability (R54)

- **Defect:** Stop-sequence matching rescans from a fixed origin each step (algorithmic cost; impact unmeasured — do not claim a performance number without measurement).
- **012C action:** Separate match cursor with `max-stop-length - 1` overlap. Measure before/after only if a benchmark is authorized; otherwise record the algorithmic argument.

## Low priority — N01 runner sign convention

- `directional_consistency` in the 008 held-out runner used the primary arm's (negative) sign convention, so `0.0` for `frozen_opposite` means `32/32` opposite-direction shifts. Fix the runner convention (or rename the field) and record a supersession map. Public wording already corrected in 012B (`docs/research-index.md`, correction matrix §2 N01).

## Ground rules for 012C

- One assignment per RH item where practical; commit each verified milestone explicitly (`AGENTS.md`).
- Verify runtime assumptions with minimal executable probes; never infer a runtime defect from an application failure without controlled reproduction.
- Do not rerun the 011A benchmark suite for these items; recalculation from archived raw rows is sufficient for any claims work.
- Preserve all prior experiment archives byte-for-byte; corrections are additive.