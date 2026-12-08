010A.2 evidence manifest (non-self-referencing)

This manifest deliberately does NOT list itself, so `shasum -a 256 -c` verifies
clean. Verification command:

    cd experiments/010a2-model-lifecycle-closure/evidence && shasum -a 256 -c sha256.sum

Contents
  f1-closure-010a2.out           independent F1 closure probe transcript (V0-V6)
  f2-smollm2-010a2.out           independent F2 admission probe, SmolLM2-135M
  f2-qwen35-010a2.out            independent F2 admission probe, Qwen3.5-0.8B + 27B predicate
  indep-a-010ar-repro-010a2.out  recovered 010A.R probe re-run against the corrected engine (trimmed)
  indep-a-010ar-baseline.out     the original 010A.R probe run against the pre-correction engine (trimmed)
  gforth-case-repro.out          minimal reproduction of the reported Gforth 1.0.2 defect (rc=139)
  gforth-case-shapes.out         bounded mechanism probe: which default-branch shapes are safe
  focused-durable-tests.out      27 focused durable tests, OK (exit 0)
  f1-baseline-logits.bin         SmolLM2 logits before the failed replacement (196,608 B)
  f1-recovered-logits.bin        SmolLM2 logits after recovery (byte-identical to the baseline)
  f2-baseline-logits.bin         SmolLM2 logits before the F2 rejections (196,608 B)
  f2-after-logits.bin            SmolLM2 logits after all F2 rejections (byte-identical to the baseline)

Note on the two `indep-a-010ar-*` transcripts: both runs emit a ~3.8 kB
dictionary-dump line (a pre-existing artifact of that probe, present in the
original 010A.R log as well). Lines longer than 300 characters are elided in the
archived copies and marked; every assertion and marker line is retained verbatim.
The untrimmed logs remain under build/tmp/010a2/logs/repro.out and
build/tmp/010ar/logs/indep-a.out (both gitignored temporary artifacts).
