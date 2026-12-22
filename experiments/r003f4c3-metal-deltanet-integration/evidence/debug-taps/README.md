# Block-0 token-0 tap value comparison (supplemental traceability)

`debug-tap-compare.fs` overrides the portable CPU op defers with capturing
wrappers, runs a graph=3 token on Qwen3.5-0.8B, then compares each graph=3 tap
observation slot bit-for-bit against the captured CPU incumbent values:
all 8 linear taps (`PRE-CONV`, `POST-CONV`, `BETA`, `SSM-G`, `SSM-QK`,
`SSM-ATTN`, `SSM-NORM`, `SSM-GATED`) reported `diffs=0`, `first=-1`.
Raw log: `debug-tap-08b.log`. The formal qualification in
`../graph3-interactions/taps-custom-*.log` covers observation, interventions,
custom wrappers, signatures and cleanup on both models.
