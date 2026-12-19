# R003.B/C resumable checkpoint

Starting commit: `fecb0cc3d6678d5c0aaa6aa5c9d10096a5c3f840`
Branch/worktree: `research/metal-r003`, `~/dev/.worktrees/FORTHBrain/r003/`

## Completed commits

- M1 `0a7e809` — R003.A control, SIMD and fused2-order Metal projection benchmark; batches 1/2/4/8; real and larger synthetic tensors; single- and eight-worker CPU comparisons; raw evidence.
- M2 `6548bf8` — opt-in experimental hybrid backend, persistent GPU weight/scratch resources, lifecycle hooks, CPU-only defaults, Metal state-reuse disablement.
- M3 `99fda09` — real Qwen3.5-0.8B generation and complete-logit evidence. The rejected SIMD candidate failed the fixed scaled-relative gate; fused2-order Metal matched all 248,320 native logits bitwise in the archived comparison.
- M4 `85416a7` — `make metal-chat`, OpenAI-compatible `--backend metal`, streaming/cancellation tests, and focused regressions.
- M5 `112a0dc` — bounded whole-model performance and memory comparison, including the native-R002 control.

The final validation suite has 15 focused regressions, including adversarial Q8_0 bytes. No push, tag,
merge, publication, or main/private-repository modification is part of this work.

## Try the working prototype

```bash
cd ~/dev/.worktrees/FORTHBrain/r003
make metal-chat
```

Greedy mode is selected initially. Useful commands: `/max-tokens 16`, `/stats on`,
`/temperature 0.8`, `/seed 12345`, `/new`, `/quit`.

```bash
./tools/server/run-server.sh \
  --model qwen35-0.8b --backend metal --workers 8 --batch 8 \
  --context 4096 --port 18632 --log-stats
```

Metal accelerates only the 93 Q8_0 projection tensors (374,341,632 bytes as
shared GPU weight buffers). All other model operations remain on CPU. The
current experimental contract deliberately falls back to effective prefill
batch 1 and disables incremental state reuse. The configured `--batch 8` is
accepted but does not claim Metal batch eligibility.

## Resume measurement/validation

```bash
make -C experiments/r003bc-first-hybrid-inference test
make -C experiments/r003bc-first-hybrid-inference server-test
make -C experiments/r003bc-first-hybrid-inference projection-measure
make -C experiments/r003bc-first-hybrid-inference model-measure
make -C experiments/r003bc-first-hybrid-inference verify-archives
make -C experiments/r003bc-first-hybrid-inference verify-processes
```

Benchmarks run sequentially and use `build/tmp/r003bc/pids/` ownership records.
Never run a second large-model benchmark concurrently with the model-measure
driver. The owner's existing inference processes must not be terminated.

## Failed candidates / harness findings retained

- The SIMD reduction improved several GPU-execution measurements but failed the
  predeclared complete-model scaled-relative gate (0.134925 > 0.05). Its raw
  projection rows, generation log, logits and comparison JSON are archived.
- The fused2-order candidate is the integrated replacement: exact SDOT lane
  ordering, even/odd FMA accumulation and pairwise reduction. It passes the
  unchanged whole-model gates; no general strict-parity registration is made.
- Development probes caught and fixed runtime include-path resolution, Forth
  Value-versus-Variable reads, a reuse-flag stack underflow, an accidental extra
  worker-count cell, and a timer-local initialization error. Final focused tests
  require data/float stack balance and zero live Metal buffers.
- An invalid-K CPU fallback attempt was rejected: Q8_0 K must be a positive
  multiple of 32. The backend now throws before output mutation; it does not
  invoke a native kernel outside that precondition.

## Resource cleanup

Generated libraries, caches and disposable probes remain under ignored
`build/` and `build/tmp/r003bc/`. Raw evidence supporting claims is promoted to
`evidence/`. The worktree should remain active for owner experimentation;
historical archives and the R003.A implementation are unchanged.
