# Worker fixture and native stability

The `009I.5A.1` allocation correction in
`tests/pool-exception-safety-009i4r3.fs` is valid. `M=65`, `K=128` and a
34-byte Q8_0 block require `65 * (128 / 32) * 34 = 8,840` weight bytes.
The historical allocation was 2,210 bytes; initializing 260 blocks and
reading four per row exceeded it by 6,630 bytes. The corrected weight buffer
exactly covers the initialized and consumed bytes. The separate activation
buffer already had four blocks, and the output allocations include their
existing canaries. The fixture assertions and kernel are unchanged.

The corrected test passed through the prior retry assertion with the fresh
private native libraries. The worker-side exception probe and partition
compatibility controls also passed. The production 0.8B worker reuse probe
retained reuse under compatible aligned worker counts and invalidated
under the different partitioner.

The failing assertion in the older archive was in the one-worker controller
retry. The under-allocation could contaminate adjacent buffers even there;
it does not establish the actual history of the mismatching bytes. The
unchanged minimal worker-side throw probe is positive evidence only for its
own load order. The historical intermittent mismatch and SIGILL risk under
the wider module layout remain unresolved. This assignment did not run an
unbounded worker-stability investigation.
