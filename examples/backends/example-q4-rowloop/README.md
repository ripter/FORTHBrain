# Independent example backend

This package demonstrates the contributor interface: it supplies one valid
Q4_0 × Q8_0 GEMV candidate through `backend-register`, is discovered from
metadata, explicitly loaded, validated against the portable reference, and
benchmarked by the existing autotuner. It is intentionally not faster than the
built-in fused kernels and is expected to be rejected by measured selection.
