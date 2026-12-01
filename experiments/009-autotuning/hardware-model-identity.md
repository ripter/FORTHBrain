# Hardware and Model Identity (Experiment 009)

## Measured host identity

The autotuner measures identity at run time through OS facilities and the loaded
GGUF metadata; it does not assume support for untested hardware.

| Field | Measured value | Source |
|---|---|---|
| Hardware ID | `Darwin_arm64_Apple_M3_Max_16_gforth_1.0.2_arm64` | `uname`, `sysctl`, `gforth --version` captured by `at-hw-build` |
| OS / platform | Darwin arm64, macOS 27.2.1 (kernel 27.2.0) | `uname`, `sw_vers` |
| CPU | Apple M3 Max | `sysctl -n machdep.cpu.brand_string` |
| Logical cores | 16 | `sysctl -n hw.ncpu` |
| Memory | 137,438,953,472 bytes | `hw.memsize` (environment record) |
| Forth runtime | Gforth 1.0.2 arm64 | `gforth --version` |

**Assumption, not a measurement:** Apple ARM64 provides NEON/`SDOT` and the
Forth-authored native libraries used here. No other CPU, OS, or architecture was
tested. Hardware identity mismatches are rejected by the profile loader rather
than treated as compatible.

## Measured Brain identity

| Field | Measured value |
|---|---|
| Path | `build/models/SmolLM2-135M-Instruct-Q4_0.gguf` |
| SHA-256 | `bcc3af2849ad6095af57e9b5cd43775256efdc66e306acb529172f92d0c04b03` |
| GGUF source revision | `09816acd5d99df7be770d85ea30822623dab342c` (Bartowski Q4_0 quantization) |
| Architecture | `llama` |
| Block count | 30 |
| Embedding length | 576 |
| Feed-forward length | 1536 |
| Attention heads / KV heads / head dim | 9 / 3 / 64 |
| Vocabulary size | 49,152 |
| Context length | 8,192 |
| Tensor count | 272 |
| File size | 91,893,088 bytes |

Forth-side identity string:

```
llama|L30|d576|ff1536|nh9|nkv3|hd64|vocab49152|ctx8192|nt272|bytes91893088|mapgen1
```

The SHA-256 is measured with the system `shasum` utility and stored in the
profile. The structural identity is generated in Forth from GGUF metadata. A
profile is rejected if hardware, structural Brain identity, checksum, version,
candidate names, quantizer names, worker count, or validation status do not
match/validate.

## Implementation identity

The profile records the selected implementation names, not raw execution tokens
or pointers:

- `gemv-q4-q8-forth-fused4`
- `gemv-q8_0-q8_0-forth-fused2`
- `gemv-q4_1-q8_1-forth-fused4`
- `causal-gqa-attn-cached-neon-gqa3`
- `quantize-f32>q8_0-forth-neon`
- `quantize-f32>q8_1-forth-neon`
- `workers=4`, `spin=5000`

## Scope

Only the Apple M3 Max host and the SmolLM2-135M Q4_0 Brain above are claimed.
This is not a general hardware abstraction layer and does not establish support
for other CPUs, GPUs, models, or quantizations.
