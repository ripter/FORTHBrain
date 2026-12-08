# 010A — User-facing execution configuration

## 1. The user-facing controls

| Command | What it controls | Default | Notes |
|---|---|---|---|
| `/workers N` | native worker count (1–32) | 1 | pool created at load when N>1 |
| `/batch N` or `/batch seq` | requested prefill batch size | 1 | engine clamps to validated ranges; batch gate may fall back (documented per model) |
| `/context N` | next load's context capacity (1–4096) | 2048 | applies at the next `/load` |
| `/portable` | portable Forth execution | — | |
| `/native` | compatible native backend | auto (native when available) | |
| `/thinking on\|off` | serializer thinking mode (capability-gated) | model-dependent | Qwen serializers |
| `/stats on\|off` | progress + performance statistics | terminal-dependent | |
| `/reuse on\|off` | incremental state reuse | on | |
| `/profile precision\|reference` | Qwen numerical profiles | precision | reference is portable-only |
| `/strict [N]` | **qualified strict-parity kernels** (010A) | stock | see below |
| `/ops` | show the active numerical bindings | — | verifies the selection |

Nothing about these controls requires architecture-specific or experimental
Forth names. The legacy `forthbrain-use-native`, `forthbrain-parallel-on`,
`forthbrain-use-r002-strict` and `forthbrain-parallel-r002-strict` words
remain available through `/forth` for advanced Forth access, and individual
operations can still be replaced at the defer boundaries.

## 2. Qualified optimized kernel selection (/strict)

The integrated strict-parity BF16/FP16 kernels (009I.5B, R002.C Step 2)
remain an explicit execution-configuration choice; production defaults are
unchanged. The smallest sensible ordinary-user exposure is the `/strict`
command:

- `/strict` — select the strict-parity kernels in single-worker mode
  (`forthbrain-use-r002-strict`).
- `/strict N` — select them in an N-worker pool
  (`forthbrain-parallel-r002-strict N`).

Policy decisions (documented):

1. **Defaults are untouched.** `/load` applies the same backend selection as
   before; `/strict` is always an explicit user choice. The 009I.5B
   isolation rule still applies: only the two op GEMV bindings (single
   mode) or the two pool GEMV slots (pooled mode) change, the contract
   records are republished, and the batch gate/signature machinery is
   untouched.
2. **Strict is a native variant.** `/strict` implies native execution:
   when no Brain is loaded it records the choice (and stores the worker
   count via `fb-set-workers`); when a Brain is loaded it selects native
   first and then applies the strict kernels. `/portable` and `/native`
   explicitly return to the stock binding families (which clears the
   strict selection).
3. **After a load the selection is re-applied** when strict is active and
   the effective execution family is native (post-load `cli-apply-strict`).
4. **`/workers N` while strict is active** re-applies the strict selection
   at the new worker count.
5. **Reference profile** (`/profile reference`) is portable-only and
   refuses `/strict` rather than mixing profiles.
6. **Verification** is by `/ops` (the live bindings, e.g.
   `op-matvec-bf16 -> r002-bf16-f2-pw-ldnp`) and by the byte-parity evidence
   in the 009I.5B archives; 010A re-verified byte parity of the strict
   selection within the durable suites (contract tests in
   `tests/test_009i5b_acceptance.py` remain in the broad regression).
7. **No automatic tuning** and no new numerical profiles or accumulation
   semantics were added.

## 3. Batched prefill via env or commands

Either the commands above or the existing environment variables
(`FORTHBRAIN_WORKERS`, `FORTHBRAIN_BATCH_SIZE`) configure the engine at load
time. The durable real-model suites exercise the environment form; the CLI
transcript exercises the command form. Effective batch and fallback are
reported per run (`/stats`, `fb-last-effective-batch`).

## 4. Portable vs native, statistics, incremental reuse

Unchanged from the documented behavior: `/portable`, `/native`, `/stats`,
`/reuse`, `/profile`. The 27B practical guidance remains: `/workers 10`,
bounded `/max-tokens`, `/thinking off` where available.
