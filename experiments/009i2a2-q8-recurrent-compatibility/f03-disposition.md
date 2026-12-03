# F03 Disposition (009I.2A.2)

**Disposition: F03 remains unresolved.**

## Bounded 0.8B 19-Position Diagnostic Comparison

Using the existing 0.8B 19-position workload (`experiments/009h1-native-recurrent/tools/rmsnorm-19-009h1.fs` token sequence against `build/scratch-009h/discrepancy/llama_cap19/result_output.bin`):

| Configuration | Top-1 | Top-5 | Max Abs | Min Cosine | Abs > 0.5 positions | Cos < 0.9995 positions |
|---|---:|---:|---:|---:|---|---|
| Portable default (`009HR.2`) | 19/19 | 18/19 | 0.820072 | 0.998079 | 6, 9, 10 | 6, 8, 10 |
| Portable + GGML RMSNorm (`009HR.2`) | 19/19 | 18/19 | 0.765183 | 0.998924 | 6, 9, 10 | 6, 10 |
| GGML RMSNorm + GGML Q8 GEMV (diagnostic) | 19/19 | 18/19 | **0.635135** | 0.998517 | **9, 10** | **10** |

The newly identified Q8_0 FP32-accumulation difference reduces peak 19-position logit `max_abs` from `0.765` to `0.635` and eliminates the position-6 `> 0.5` and `< 0.9995` breaches, but positions 9 and 10 still exceed `0.5` and position 10 still falls below `0.9995`. No F03 acceptance criteria were relaxed, and F03 is not claimed resolved.
