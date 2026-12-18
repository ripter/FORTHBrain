# Server RNG lifetime

JSON `seed` is a signed 64-bit integer on the supported 64-bit runtime. Missing, null, and −1 share the ongoing stream. All other values in [−9223372036854775808, 9223372036854775807] select a request-local stream. Fractional numbers and out-of-range integers are rejected. The sampler takes a 64-bit bit pattern; the signed JSON interval covers every bit pattern once, with all-ones reserved as the sentinel. The direct Forth `fb-seed` remains unchanged.

`--seed` and `FORTHBRAIN_SEED` initialize the ongoing stream; −1 leaves it alone. A seeded request saves the four live generator cells immediately before reseeding and restores them at guard exit, including on generation errors and cancellation. An unseeded request retains draws already consumed. Greedy mode consumes none. The guard restores the exact selection XT and all three sampler parameters without invalidating cached logits.
