# Experiment 007B — Reproducible Autoregressive Text Generation Examples

All outputs below were generated using FORTHBrain's pure-Forth tokenizer, Forth-authored
ARM64 NEON+SDOT complete-model forward pass (uncached), pure-Forth sampler, and incremental
UTF-8 decoder on `SmolLM2-135M-Instruct-Q4_0.gguf`.

## chat_france_capital
- **Mode**: `chat` | **Sampler**: `greedy` | **Prompt tokens**: `37` | **Generated tokens**: `24`
- **Prompt**: `What is the capital of France?`
- **FORTHBrain output**: `The capital of France is Paris. It is a city that has been a beacon of culture, history, and innovation for`
- **Pinned `llama.cpp` greedy output**: `The capital of France is Paris. It is a city that has been a beacon of culture, history, and innovation for`
- **Exact token match**: `True` (matching prefix `24/24`)

## raw_france_capital
- **Mode**: `raw` | **Sampler**: `greedy` | **Prompt tokens**: `5` | **Generated tokens**: `16`
- **Prompt**: `The capital of France is`
- **FORTHBrain output**: ` the capital of the United States. The capital of France is the capital of the`
- **Pinned `llama.cpp` greedy output**: ` the capital of the United States. The capital of France is the capital of the`
- **Exact token match**: `True` (matching prefix `16/16`)

## chat_count_1_to_5
- **Mode**: `chat` | **Sampler**: `greedy` | **Prompt tokens**: `38` | **Generated tokens**: `16`
- **Prompt**: `Count from 1 to 5.`
- **FORTHBrain output**: `1. 1. 2. 3. 4. 5`
- **Pinned `llama.cpp` greedy output**: `1. 1. 2. 3. 4. 5`
- **Exact token match**: `True` (matching prefix `16/16`)
