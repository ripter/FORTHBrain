# Target 27B readiness

## Scope

The Qwen3.8-27B Q8_K_XL Brain was inspected only through existing metadata and
synthetic arithmetic. It was **not executed** in this assignment, and no model
was downloaded.

- Path: `/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf`
- Size: `31,457,991,680` bytes
- SHA-256: `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`

## What improved

1. **Correct convolution dimension and layout.** The corrected tools use
   `conv_dim = 2*n_k*s_k + n_v*s_k`. The synthetic 27B convolution shape
   (`conv_dim = 10240`, kernel 4) matches the corrected oracle exactly, including
   history rollover.
2. **48:16 recurrent expansion.** Synthetic `n_v=48`, `n_k=16`, `s_k=128` runs
   match the corrected oracle exactly over multiple steps.
3. **Modulo head mapping confirmed from pinned source.** Pinned llama.cpp uses
   `iq1 = iv1 % neq1` and `ik1 = iv1 % nek1`; this is the same mapping as
   `h % n_k`. The prior 009H.1 report deferred this confirmation.
4. **Q8 scratch requirement.** The 009HR.1 corrected formula gives
   `ceil(5120/32)*34 = 18,496` bytes for the 27B worst case
   (`d_model=5120`, `d_ff=17408`, `conv_dim=10240`, `value_dim=6144`).
5. **Recurrent state and convolution history tolerances** are unchanged and the
   0.8B sampled layers pass with substantial margin.

## What is still not established

- Any actual 27B forward pass, layer output, recurrent state, logit or generation.
- Runtime memory capacity and allocation behavior with the real 27B weights.
- Whole-model numerical parity against pinned llama.cpp.
- Long-context behavior and KV/recurrent state interaction.
- 27B end-to-end latency and worker scaling.
- A validated numerical acceptance plan for 27B that is separate from the 0.8B
  tolerances.
- The intermediate-hidden observation at position 2 and the extended 19-position
  acceptance failures are unresolved on the 0.8B model; these should not be
  assumed to disappear at 27B.

## Verdict

The arithmetic prerequisites are stronger than at 009H.1, but the target is **not
ready for a complete 27B execution claim**. The 27B guard should remain until:

1. the remaining 0.8B numerical acceptance questions are bounded and either
   fixed or explicitly accepted;
2. a 27B-specific numerical and memory acceptance plan is written;
3. a single controlled 27B metadata/limited-layer probe is authorized.

This assignment does not authorize or perform that probe.
