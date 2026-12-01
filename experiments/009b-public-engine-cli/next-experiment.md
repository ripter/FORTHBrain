# Next Experiment

1. Establish a modular model-architecture boundary so SmolLM2-specific
   tokenizer/chat/metadata assumptions move behind an architecture package; the
   CLI then consumes generic engine words.
2. Add an independently loadable second architecture path toward Qwen3.8-27B text
   generation, with explicit compatibility checks and no CLI branches for model
   math.
3. Keep the public engine and CLI separation: applications load only the engine
   and optional capabilities they need.
4. Retain the simple correct conversation rebuild strategy until a verified
   prefix-reuse path is demonstrated; do not trade correctness for speculative
   cache reuse.
5. Preserve Experiment 009's negative optimization result and the 009B application
   evidence unchanged.
