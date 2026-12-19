# 012D — Independent runtime verification

**Assignment:** 012D · **Branch:** `development/012-adversarial-review-remediation`
**Reviewed range:** `b661e97204ec6fcd0fd4b25917cc95a8d9e5f4b4` (`012B` completion) → `cc808d004197e76ec23077a29c81604976ab3f74` (starting `HEAD`)
**Runtime model:** MiniMax-M4 (`minimax/minimax-m4`, provider `openrouter`), not a Claude/Anthropic model; no subagents, no local model advisor.
**Environment:** Apple M3 Max (arm64, 128 GiB), Gforth 1.0.2 arm64 (`gforth-fast`), `TERM=xterm-256color`, `OPENBLAS_NUM_THREADS=1`, `FORTHBRAIN_LIBDIR=$PWD/build`, `XDG_CACHE_HOME=$PWD/build/tmp/012d/cache` (a copy of `build/gforth-cache-009`; the deliberate cold-cache attempt is described in `regression-coverage-analysis.md`).

## 1. Method

Verification was performed by reading every production hunk of the `012C` diff, then
by a small set of decisive executable probes run against **both** the pre-remediation
source (`b661e97`, extracted with `git archive` into `build/tmp/012d/before-<rev>/`)
and the current source. The probes are raw evidence under
[`raw/probes/`](raw/probes/); the drivers are in this directory's `probes/`.

| Probe | Instrument | Purpose |
|---|---|---|
| `tests/stack-012c.fs` | 012C fixture | handled-exception data/FP stack delta (RH-1) |
| `tests/callback-012c.fs` | 012C fixture | ten progress-callback throw boundaries (RH-2) |
| `tests/allocation-012c.fs` | 012C fixture | sampler + request-buffer acquisition failures (RH-3) |
| `tests/stops-012c.fs` | 012C fixture | metered `SEARCH` haystack length, stop bounds, model-ID boundaries (RH-4/RH-6) |
| `probes/seed-stream.fs` (012C) | 012C probe | four-cell RNG stream across one seeded request (RH-5) |
| `probes/stranded-load.fs` | **012D new** | mapping/readiness state after an interrupted load and after a retry (RH-2) |
| `probes/independent-contracts.fs` | **012D new** | seed/stop/ownership boundaries the 012C fixtures do not reach (D1–D6) |

Two 012D-authored probes are used where the 012C fixtures do not reach the boundary
under test; the 012C instruments are reused only where they measure state directly
(stack depth, RNG cells, `SEARCH` byte counts, allocation counters, ownership pointers).

## 2. Before/after probe matrix (measured, not asserted)

| Probe | Source | Observation | Verdict |
|---|---|---|---|
| `stack-012c.fs` | `b661e97` | `HTTP 2 0` then `CLI 5 0` per round → **+2** cells per handled HTTP rejection, **+3** per failed CLI load, FP delta 0; aborts `handled exception changed stack depth` | defect reproduced |
| `stack-012c.fs` | HEAD | `HTTP 0 0` / `CLI 0 0` for all three rounds; exit 0 | corrected |
| `callback-012c.fs` | `b661e97` | aborts at the first boundary: `reload delta 2 0` (two leaked cells per cold load) | defect reproduced |
| `callback-012c.fs` | HEAD | all ten boundaries: code `-7111`, `failure delta 0 0`, `reload delta 0 0`, `generated delta 0 0`; reload + generation succeed | corrected |
| `stranded-load.fs` | `b661e97` | `-7111`, `ready=0`, **`mapped=-1`**, live `map-addr`; retry rejected: `brain: a Brain is already open (close first)` | defect reproduced |
| `stranded-load.fs` | HEAD | `-7111`, `ready=0`, `mapped=0`, `map-addr=0`, `logits=0`; retry returns 0, `ready=-1`, generation yields 3 samples | corrected |
| `seed-stream.fs` | `b661e97` | `explicit preserved stream: 0` (request seed perturbed the shared stream); aborts | defect reproduced |
| `seed-stream.fs` | HEAD | `explicit preserved stream: -1`; exit 0 | corrected |
| `allocation-012c.fs` (scratch) | `b661e97` | aborts `incomplete sampler storage` with backtrace at `src/sampler.fs:114` | defect reproduced |
| `allocation-012c.fs` (scratch) | HEAD | boundaries 1/2/3: `-7112`, `acquired == released`, `cap 0` | corrected |
| `stops-012c.fs` | `b661e97` | `bytes submitted: 8256`; `overlong startup rejected: 0` (silently accepted) | both defects reproduced |
| `stops-012c.fs` | HEAD | `bytes submitted: 506`; `overlong startup rejected: -1` | corrected |
| `independent-contracts.fs` | HEAD | D1–D6 all pass; exit 0 | new boundaries hold |

The before-tree diagnostic code for the retry (`-2077`) differs from the 012C transcript
(`-2081`) only because Gforth allocates exception numbers sequentially per session; the
message and behavior are identical.

## 3. Finding-by-finding verification

### RH-1 / R02, R49 — handled-error stack contract

*Source:* `tools/server/api.fs` (`api-chat-guarded`, `api-chat-json`, `api-request`,
accept loop), `tools/cli/cli.fs` (`cli-load-with`), `tests/stack-012c.fs`.
*Independent verification:* before/after measurement (table above); source read of
every discard site.
*Result:* the server `2drop` (`api-chat-guarded`), the outer `2drop`
(`api-chat-json`), the `drop` (`api-request`) and the accept-loop `nip` each sit
**inside the throw branch only** (`errc 0<> if …`), which is correct because `CATCH`
restores the argument cells only when an exception propagates. `cli-load-with` binds the
code with `{ errc }`, discards the same three slots with `2drop drop`, and keeps the
diagnostic.
*Sufficiency:* sufficient for the named paths. A successful request still consumes its
arguments, so no drop is added on the success path.
*Remaining limitation:* the outer HTTP guard, the transport guard and the accept-loop
path are **source-confirmed plus measured through `api-chat-json` only**; no probe drives
`api-serve` with a throwing request handler. The `+2` measurement is specific to the
handled chat rejection. `catch-load2`/`catch-load3` in `tests/load-catch.fs` correctly
never dereference the restored slots.

### RH-2 / R07, R50 — progress-callback interruption

*Source:* `forthbrain.fs` (`(fb-open)`, `fb-init-mapped`, `fb-init-generation`,
`fb-load`, `fb-load-swap`), `tests/callback-012c.fs`, `tests/model-lifecycle-010a1.fs`,
`tests/model-admission-*.fs`; new probe `probes/stranded-load.fs`.
*Independent verification:* the new probe isolates the state that 012C's own one-liner
reproduced, on the swap path (`fb-load-swap`, throw at `PROGRESS-LOAD` `done=1`):
before → mapping stranded and next load rejected; after → mapping, mapping address,
logit buffer and readiness all cleared and the next load plus generation succeed.
The 012C ten-boundary matrix (notification phases 0…4, metadata and both tensor loops,
preflight and swap) also passes at HEAD with zero stack delta at every stage.
*Result:* rollback is complete and ordering is correct: `ml-record-loaded` and
`1 fb-ready !` precede the final `PROGRESS-LOAD 4 4` notification, and the failure path
resets readiness, the experimental flag and model identity before attempting
`pool-destroy` and `brain-close`. The `pool-destroy` invocation is stack-safe in both
outcomes: on success `drop` removes the flag `fb-run-word?` leaves, on throw `2drop`
removes the restored name cells.
*Sufficiency:* sufficient for callback throws at every published notification point,
for both the "preserve the incumbent" (scratch-preflight) and "clean unloaded state"
(swap) contracts.
*Remaining limitation:* no OS-level `munmap`/`free` failure was injected; cleanup-error
suppression and the original-diagnostic priority are source-confirmed only. A throw
inside the cleanup word itself (`brain-close`) is swallowed in favor of the original
error — intentional, but untested.

### RH-3 / R51 — conditional allocation recovery and prompt-buffer ownership

*Source:* `src/sampler.fs` (`sampler-allocate`, `sampler-ensure-cap`),
`tools/server/api.fs` (`gq-prompt`, `gq-ids`, guard-level frees),
`tools/cli/cli.fs` (`cli-copy-tokenized`, `cli-tokenize-message`).
*Independent verification:* before/after scratch boundaries; my new D4 check
(post-tokenization `context_length_exceeded` rejection) confirms `gq-prompt` and
`gq-ids` are both zero afterwards, i.e. the new guard-based ownership releases storage
on a throw path the 012C fixtures do not exercise. Pointer-level assertions (exact
addresses, acquired/released counts, `samp-cap`, all three sampler pointers) detect a
published-capacity-without-storage bug: that is exactly what the before-run trips.
*Result:* `sampler-ensure-cap` now frees, allocates under `CATCH`, frees partial storage
and rethrows, and publishes capacity last. The server owns exactly two request-local
blocks through module variables that the single guard clears on every exit (success,
handled error, unexpected error, transport-dead early exit). The CLI frees its temporary
ID buffer in `cli-tokenize-message`'s caller on growth failure.
*Sufficiency:* sufficient for the three sampler and two request-buffer acquisitions.
*Remaining limitation:* boundary 3 of `allocation-012c.fs`'s request loop is vacuous —
the fixture arms a two-acquisition window while iterating three boundaries, so the third
case is an ordinary successful request. This matches 012C's own wording ("two
request-buffer acquisitions") and does not weaken the two real boundaries. The HTTP
ownership slots assume one controller; concurrent requests are not supported and not
tested. No system-wide OOM was induced and none is claimed.

### RH-4 / R52 — interface consistency (stop bounds and model ID)

*Source:* `tools/server/api.fs` (`valid-stop-length?`, `cfg-set-stop`,
`api-stop-parse`, `api-apply-default-stops`, `api-fill-alias`).
*Independent verification:* D3 in my probe (nine stop strings → 400, empty array → 400,
65-byte stop → 400, eight admitted) and `stops-012c.fs`'s alias block (legacy spelling,
case-mismatch and empty ID → 404; canonical ID reaches the messages check → 400).
*Result:* startup and HTTP now share one `1 FB-MAX-STOP-LEN 1+ within` predicate and the
same eight-stop cap; before the change the startup path silently ignored overlong values.
Model-ID handling needed no runtime change: `/v1/models` already published the canonical
case-sensitive ID and requests compare against it exactly.
*Behavior change worth documenting:* an invalid `--stop` or `--seed` value (CLI or
environment) now **throws at configuration time** instead of being silently ignored.
This is the intended "share validation rules" behavior, but it is a startup-visible
change for users who previously passed an overlong stop or a malformed seed.
*Remaining limitation:* none material. Legacy model spellings still return 404 by
design; no alias canonicalization was added.

### RH-5 / R05, R55-policy — seed sentinel, signed range, generator lifetime

*Source:* `tools/server/json.fs` (`decimal-cell?`, `jp-parse-number`, `jn-int64`),
`tools/server/api.fs` (`gq-samp-snapshot`, `gq-samp-restore`, `api-apply-sampling`,
request parsing), `src/sampler.fs`.
*Independent verification:* the fixtures assert on the four-cell RNG stream and on
exact sampled IDs (never on generated text), which I re-ran; my probe adds wrong-typed
and out-of-range seeds end-to-end.
*Result (contract verified):* omitted, `null` and `-1` continue the ongoing stream
(`jn-absent?` treats a JSON null as absent, so `seed: null` never reaches `jn-int64`);
any other accepted signed 64-bit integer is request-local — the stream is saved before
`fb-seed`, restored on every exit, and a repeated seeded request reproduces identical
sampled IDs; explicitly seeded requests leave the unseeded stream unadvanced;
`9223372036854775807` and `-9223372036854775808` are accepted and three out-of-range
literals are rejected before `>number` can wrap (the ≤19-significant-digit bound);
fractional and string seeds are rejected before generation and their diagnostics map to
HTTP **400**; cancellation, injected exceptions and greedy-plus-seed all restore the
stream.
*Sufficiency:* sufficient. A design improvement over the pre-012C restore is confirmed:
`gq-samp-restore` reinstalls the exact prior `op-select-token` and scalar parameters
instead of rebuilding a greedy/probability sampler, so a custom sampler installed with
`sampler-use` survives a request.
*Remaining limitation:* `fb-seed` itself still rewrites all four generator cells (the
documented direct interface). Rejections leave the sampler device state untouched, but a
request that fails *after* sampling applies restores the RNG, so a partially generated
seeded request contributes no draws to the ongoing stream — by design.

### RH-6 / R54 — stop rescan cost

*Source:* `tools/server/api.fs` (`gq-scan-stops`, `gq-search-from`, per-request reset).
*Independent verification:* measured `SEARCH` input before (8,256 bytes) and after
(506 bytes) with the metered instrument; arithmetic derived independently —
old `from = max(0, min(flushed, olen))` with `flushed = 0` on buffered responses yields
`Σ k = 128·129/2 = 8256`; new `from = max(0, olen − maxlen + 1)` yields
`1 + 2 + 3 + 125·4 = 506`.
*Result:* **the 8,256 → 506 haystack-byte reduction is independently confirmed.** This
is search-input length, not wall-clock, and no timing claim is made or implied. The
earliest-match / longest-match-on-tie logic is unchanged and remains correct because the
cursor can never move past the earliest position at which a match ending in new bytes
could start. The two cases 012C added to the 010B.2 fixture (`at_beginning`,
`utf8_at_end`) guard exactly that boundary, and the paired streaming/buffered tests
pass in my broad run.
*Additional precision:* on streaming responses the old start position
(`gq-flushed`) already equalled `olen − (maxlen − 1)`, so the improvement is specific
to buffered (non-streaming) responses. The old behaviour on buffered responses was to
rescan the entire accumulated output on every append.
*Remaining limitation:* algorithmic only; no benchmark was authorized or run.

### N01 / R56 — held-out sign convention

*Source:* `bench/run-activation-research.py` (report key and summary reader),
`docs/research-index.md`.
*Independent verification:* `experiments/012c-…/probes/held_out_direction.py`
recomputed from archived rows: primary arm 32 negative / 0 positive →
`fraction_matching_primary_direction = 1.0`; opposite arm 0 negative / 32 positive →
`0.0`; identity arm 0/0 → `0.0`. Read of the diff confirms a rename with an unchanged
calculation and no new statistic.
*Result:* the historical `directional_consistency` for `frozen_opposite` (0.0) and the
superseding field carry the same value and meaning; the rename resolves the sign
convention that made `0.0` look like "no effect".
*Remaining limitation:* no activation research was rerun (correctly, per the handoff).

## 4. Additional 012C corrections reviewed

| Change | Independent verification | Result |
|---|---|---|
| `src/model-load.fs` `ml-strip-ws` | old loop pushed the `u 0>` flag per iteration and read `a c@` past the string end; new loop consumes the flag and exits on the first non-blank byte. Confirmed by the before-run `+2` reload delta. | correct, necessary |
| `src/model-load.fs` `ml-path-stat` | `file-status` returns `( x ior )`; old code tested `ior` with `0<>` and leaked `x`; `nip` fixes the leak. | correct |
| `src/model-load.fs` `ml-expand-path` (`~` alone) | old `hu ml-path-buf 512 ml-copy` supplied three arguments to a four-argument word (`src-a src-u dst max`); new `ha hu ml-path-buf 512` matches `ml-copy`. | correct — a real latent crash, not cosmetic |
| `src/architectures.fs` `arch-source-abs` | `get-dir` returns `( buffer length )`; new `nip` binds the length and stops leaking the buffer address. | correct |
| `tools/cli/cli.fs` prompt lifetime | `msg free throw` added after tokenization; temporary ID buffer ownership moved to `cli-tokenize-message`. | correct |
| `tools/server/api.fs` `api-apply-strict` | removed `else drop` after `find-name 0=`; the old branch dropped a cell that `0=` had already consumed (underflow). | correct — matches the archived first-broad failure |
| `tools/server/api.fs` request guard | accept-loop `nip` and `api-request` `drop` retain the diagnostic and discard the restored descriptor slot. | correct |
| 13 public history pins | each new pin exists and equals the 011C `commit_mapping` public SHA of the original private SHA (13/13). | correct, verified against `experiments/011c-final-publication-preparation/history-equivalence-validation.json` |
| `tests/test_009i5a_acceptance.py` fixture path | substitutes only the model pathname, keeps the archived fixture's relative depth and kernel assertions. | correct; note it writes a transient temporary file into `build/tmp/012c/` (created and removed per run) |
| `tests/test_qwen_loading_010a.py` 27B class guard | converts a class-setup **error** (model load before the per-test guards) into method-level skips when the 27B file is absent; matches the `require_qwen27b` convention used elsewhere. | acceptable, but see `regression-coverage-analysis.md`: it changes how a missing prerequisite is reported |
| `tests/test_server_streaming_fixtures_010b2.py` | per-request `0 gq-search-from !` and two new stop boundary cases. | correct |

## 5. Not verified

* Real OOM behaviour, OS-level free/unmap failure.
* `api-serve` accept-loop error path and the outer transport guard by execution
  (source-confirmed only).
* Multi-request concurrency (the request ownership slots assume one controller).
* The `27B` model lifecycle at any boundary (deferred: see `numerical-equivalence-results.json`).
* Wall-clock effect of the stop-cursor change (explicitly out of scope).
