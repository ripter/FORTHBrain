# Preserved failed / exploratory attempts

Raw failed attempts are retained here (never deleted or rewritten):

1. `focused-regressions-transient-sigkill.log` — first full focused-regression
   run after the final production wiring; `tests.test_metal_q8_projection_r003g2b`
   failed because the `gforth-fast` child for `qualify-q8opt-units.fs` was
   SIGKILLed (returncode -9) in the shared-host session. The same test passed
   standalone immediately and the complete runner passed on rerun
   (`../focused-regressions-g2d.json`: 32/32 targets, 76 tests, all_ok=true).
2. `server-08b-prefix-mismatch/` — bounded exploratory 0.8B server probe run
   before the final 27B server demonstration. `/health`, banner, non-stream and
   SSE worked with `rec_kernel=opt`, but the growing conversation step reported
   `replay=prefix-mismatch reused=0` (the 0.8B server rendered 46 prompt tokens
   after a 21-token turn-1 prompt rather than reusing a prefix). This occurs
   before/independently of the gating kernel selector and is not used as a
   0.8B reuse claim; the 27B server demonstration
   (`../cli-server/server-27b-graph4-recopt.json`) verifies incremental reuse,
   edited-prefix mismatch, cancellation and recovery end-to-end. The raw JSON
   also predates the driver's saved `turn1` field (`ok:false` in that file is
   the reuse assertion; all other recorded steps are raw).
