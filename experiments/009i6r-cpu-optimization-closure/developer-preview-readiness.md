# 009I.6.R — Developer Preview Technical Readiness (bounded assessment)

**Scope.** Is the repository at `b986f5661a6c65921f27caec1127ef951031f41b` technically suitable
for an early public developer preview? This review performed a clean-clone build and smoke
test on the tested host and a source-level review of installation, configuration, tests and
documentation. No fix was implemented. The subsequent 011A assignment performs release
preparation.

**Model used:** MiniMax-M4 (`openrouter/minimax/minimax-m4`); no Claude/Anthropic model or subagent.

## 1. Clean-clone build and smoke test (performed)

`git clone` of the committed repository into `build/tmp/009i6r/fresh-clone`
(HEAD `b986f5661a6c65921f27caec1127ef951031f41b`; `logs/fresh-clone-head.txt`), SmolLM2-135M
copied into `build/models/` (its SHA-256 matches the README digest `bcc3af28…`), then:

| Step | Result | Log |
|---|---|---|
| `bench/build-q4_0-q8_0.sh`, `bench/build-gemv-q4_0-q8_0.sh`, `bench/build-parallel-gemv.sh`, `bench/build-attn-007d.sh`, `backends/apple-arm64/build.sh` | rc=0 each; 23 dylibs produced | `logs/fresh-clone-build.log`, `logs/fresh-clone-dylibs.txt` |
| `bench/build-opt-007a.sh` | **rc=1** — the engine libraries (`libforth_q8_0`, `libforth_q4_1`, `libforth_quantize`) are produced, then the script fails compiling `reference/ggml-opt-driver.c` (`'ggml.h' file not found`) because the pinned GGML headers are absent | `logs/fresh-clone-build.log` |
| `bench/build.sh` | rc=0; adds `libforthneon.dylib`, which the native binding chain requires | `logs/fresh-clone-build2.log` |
| Portable CLI, **no build at all**, `FORTHBRAIN_PORTABLE_CORE=1` | **Works**: model loads, `backend: PORTABLE / CPU`, reply generated | `logs/fresh-clone-cli-portable.log` |
| CLI default (auto), no build, cold `libcc` cache | **Fails**: `load failed: libtool link failed` (`ld: library 'forth_q4q8' not found`); no portable fallback | `logs/fresh-clone-cli-auto-coldcache.log`, `logs/fresh-clone-cli-auto-nolibdir.log` |
| Server `--backend portable`, no build, cold cache | **Fails**: rc=1, `ld: library 'forth_q4q8' not found … libtool link failed` | `logs/fresh-clone-server-portable-coldcache.log`, `logs/fresh-clone-server-portable-nolibdir.log` |
| Partial build (no `libforthneon`), native CLI | **Fails**: `ld: library 'forthneon' not found` | `logs/fresh-clone-cli-native.log` (first run) |
| Complete engine build, native CLI with `/elem native` | **Works**: `backend: NATIVE / NEON`, `/ops` shows `op-rmsnorm -> rms-norm-f32-forth-neon`, `op-silu-mul -> silu-mul-f32-forth-neon`, `op-vec-add -> vec-add-f32-forth-neon`; reply generated | `logs/fresh-clone-cli-native.log` (second run) |
| Complete engine build, server `--backend portable`, cold cache | **Works**: `/health` `status: ok`; chat completion returns text; `x_fb.replayed: true` | `logs/fresh-clone-server-portable-fullbuild.log`; `logs/server-portable-smoke-health.json`, `logs/server-portable-smoke-chat.json` |
| Durable model-free contract test `tests/elem-contract-009i6.fs` | **PASS** | `logs/fresh-clone-elem-contract.log` |
| `examples/activation-research-demo.fs` | **Fails**: `Undefined word cgen-fmt-buf` (removed engine internals) | `logs/fresh-clone-activation-demo.log` |

The complete documented path (`sh bench/build-all.sh`, which fetches and builds the pinned
`llama.cpp` reference first) was **not** run in the clone because it needs network access and
CMake; its engine-only equivalent was run instead.

## 2. Release blockers

| ID | Finding | Evidence | Why it blocks a developer preview |
|---|---|---|---|
| RB-1 | **Without a native build, the documented portable paths fail.** The server's `--backend portable` mode and the CLI's default (auto) mode both attempt to link the native binding libraries and abort with `libtool link failed` when they are absent; the CLI does not fall back to portable. The README states that native libraries are "optional for `smollm2` portable execution" and that the CLI "falls back to portable execution and prints a warning". Only `FORTHBRAIN_PORTABLE_CORE=1` (CLI) works with no build. | §1 rows 4–6 | This is the first thing a new developer meets: clone, follow the portable quick start, and nothing loads. Either the loader must tolerate missing native libraries and fall back, or the documentation and the server's portable mode must be corrected. |
| RB-2 | **Gforth 1.0.2 is a requirement with no acquisition path.** The README names it; the tested installation is a local build under `/Users/<user>/local/gforth-1.0.2`. There are no install or build instructions. | README "Requirements"; `which gforth` | Nothing runs without it. |
| RB-3 | **The test suite is tied to the developer's machine.** 32 of 66 `tests/test_*.py` files and 63 files under `tests/` contain `/Users/<user>` paths; several hard-code model paths with no override. | `preliminary-publication-audit.md` §2 | "Reproducible tests" cannot be claimed until the suite is parameterized or a documented test configuration is provided. |
| RB-4 | **The runnable activation example is broken at HEAD.** `examples/activation-research-demo.fs` references removed engine internals (`cgen-fmt-buf`, `GEN-FMT-CAP`, `chat-format-smollm2`). The capability itself works through the current API (see `demonstration-readiness.md`). | §1 last row; `logs/activation-feasibility.log` | Demonstration C has no working script. |
| RB-5 | **The engine-only build sequence is undocumented and one script fails without the pinned GGML source.** `bench/build-opt-007a.sh` exits 1 on `reference/ggml-opt-driver.c`; `bench/build.sh` (which builds the required `libforthneon.dylib`) is not mentioned in the README's build section. | §1 rows 1–2 | A developer who builds only what the README names gets a native library set that cannot load. |

## 3. Required documentation

| ID | Item |
|---|---|
| RD-1 | `/gemm`, `/elem`, `--gemm`, `--elem`, `FORTHBRAIN_GEMM`, `FORTHBRAIN_ELEM` and the recommended configuration are absent from the README. |
| RD-2 | The README's 27B performance sentence ("about 2.6 tokens/s … prefill about 0.87 tokens/s") and the roadmap row ("R002 hardware optimization next") are stale. |
| RD-3 | Python dependencies: `numpy` is listed, `requests` (required by the server tests) is not; there is no requirements file. |
| RD-4 | Model acquisition: SmolLM2 has a pinned URL and digest (verified); the Qwen GGUFs have names, sizes and digests only (both digests verified in this review). |
| RD-5 | The exact native build sequence for the engine, the role of `bench/build-all.sh` (network + CMake for the pinned `llama.cpp` reference) and the `FORTHBRAIN_LIBDIR` / `XDG_CACHE_HOME` environment. |
| RD-6 | Run everything from the repository root (009I.5B.R documented a libcc failure when a probe is started from `tools/`). |
| RD-7 | How to describe the two historical native-execution limitations (see §5). |
| RD-8 | The `libcc` cache notice and cold-cache behaviour. |
| RD-9 | Port conventions (default 18632; the owner's `llama-server` uses 8080). |
| RD-10 | A known-limitations section for the alpha (see §4). |

## 4. Known alpha limitations (to state, not to fix)

1. Apple ARM64 macOS only (tested: M3 Max, macOS 27.2.1, Gforth 1.0.2 arm64). Other
   operating systems, CPUs and Forth runtimes are unvalidated.
2. CPU only; no GPU acceleration.
3. Portable execution is much slower than native; portable 27B prefill is impractical.
4. The 27B configuration executes the 64-layer text trunk only (no MTP block, no vision).
5. One architecture package per process; one generation at a time (single-flight server); no
   concurrent Brains.
6. No security or hostile-input audit; the server is loopback-only and has no authentication.
7. SmolLM2 has no batched prefill; long 27B prefills take minutes on CPU (13–19 tok/s).
8. Cross-engine numerical equivalence with `llama.cpp` is established only for bounded greedy
   token sequences (13- and 55-token prompts), not at logit level.
9. The pooled elementwise wrappers are not reentrant (protected by the non-reentrant pool lock).
10. The historical worker-mismatch and wider-module native-loading limitations (§5).
11. Benchmark sensitivity: a large preceding process (55.8 GB) left the host in a state that
    cost the native 27B configurations 4–5 % in the next run.

## 5. How to describe the two historical native-execution limitations

The archives call them the "intermittent worker-slice mismatch" and the "wider-module native
SIGILL limitation". Suggested developer-preview wording:

> **Historical native-execution limitations (unresolved).** Two issues were recorded during the
> 2026 research cycle and have not been root-caused or reproduced on demand: (1) an invocation
> probe of the pooled worker path intermittently counted fewer kernel calls than expected
> (7 of 8 and 4 of 8 against 8 workers; 009I.5B.R); and (2) loading the wider native module
> chain failed inside Gforth's `libcc` under some invocation conditions — recorded as a
> "SIGILL" risk in the early archives and observed in 009I.5B.R as an `Invalid memory address`
> abort when a probe was started from the wrong working directory, which is avoided by running
> from the repository root. Neither was observed in the 364-test broad regression, the 39-test
> focused regression, or in the runs performed for the 009I.6.R review. No reproducer exists
> for either.

## 6. Optional improvements

* Make the native backend loader skip libraries that cannot be linked and fall back to
  portable (fixes RB-1 at the source).
* An engine-only build script and a `requirements.txt` (RB-3, RB-5, RD-3).
* A `tests/` configuration module with environment overrides (RB-3).
* Generic Gforth discovery in `tools/server/run-server.sh` and `backends/apple-arm64/build.sh`
  (remove the developer-path fallbacks).
* Replace `examples/activation-research-demo.fs` with a current-API example (RB-4); the
  review's `probes/009i6r-activation-feasibility.fs` is a starting point.
* Decide whether `--elem native` becomes the default for supported Qwen configurations
  (`execution-defaults-recommendation.md` §3).
* Capture resident memory in FORTHBrain benchmarks; automate `n ≥ 5` repetitions.

## 7. Future development (not alpha scope)

Apple Metal GPU acceleration (R003); Qwen4 and MoE architectures; additional model expansion;
Brainware; training or adaptive learning; tool calling; vision; MTP/speculative decoding;
concurrent Brains; other Forth runtimes and hardware.

## 8. Verdict

The engine **builds and runs from a fresh checkout on the tested host** once Gforth 1.0.2 is
available and the complete engine build has been run: portable CLI, native CLI with
`/elem native`, the durable contract test and the standalone server all worked in the clean
clone. The repository is **not yet ready for an unassisted new developer** because of RB-1
(no-build portable paths fail), RB-2 (no Gforth acquisition path), RB-3 (developer-bound
tests), RB-4 (broken activation example) and RB-5 (undocumented engine-only build). These are
bounded engineering and documentation items, not architectural problems.
