# Next Experiment

Stage D remains stopped under the fixed unscaled `2e-3` absolute bound due to 1-ULP `fp16(d)` scale-boundary flips in `gated` (`final_output`) at Layer 30 token 4 (`2.38e-3`) and Layer 62 token 7 (`1.03e-2`), originating from `1e-10` binary64-vs-FP32 differences in `q35r-delta` amplified `~1000x` by `ssm_norm`.

A separately scoped follow-up should choose between:
1. Adding an explicit selectable FP32-matched `op-ssm-delta` contract (`ssm-delta-f32-ggml`) if bit-identical Stage-D reproduction against `llama.cpp` is required, **or**
2. Predeclaring a depth/dynamic-range-aware Stage-D acceptance plan (since relative error is `<= 3.7e-5` and cosine is `>= 0.99999985`, and `fp16` Q8_0 scale steps are inherently `~1e-3` relative).
