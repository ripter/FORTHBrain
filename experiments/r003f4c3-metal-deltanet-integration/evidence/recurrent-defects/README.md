# MiniMax-discovered DeltaNet guard defect fixtures

- `small-subnormal-residue.bin`: archived F1 fixture copied byte-for-byte from
  `experiments/r003f4c2-metal-deltanet-qualification/evidence/counterexample-fixture.bin`
  (subnormal `x^2` residue flushed by DAZ/FTZ; recovered guard certified a
  22-ulp wrong output and corrupted state).
- `signed-zero.bin`: deterministic `signed_zero` fixture regenerated from the
  archived R003.F.4C.2 campaign definition (`campaign.py`, seed 108) for durable
  regression of the F2 order-dependent signed-zero defect.

Durable test `tests/test_metal_deltanet_conv1d_r003f4c3.py` runs both through
the production `metal/kernels.metal` shader (`ssm_delta_f32_exact`) and requires
0 output/state diffs, repeatability, and balanced stacks. Raw archived R4C2
campaign rerun against this shader is in `../delta-campaign-new-kernel.{json,log}`.
