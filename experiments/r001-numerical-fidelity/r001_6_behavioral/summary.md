# Milestone R001.6 — Behavioral Significance Summary

## Experimental Setup (Predeclared Before Evaluation)
- **Prompt suite (`prompt_suite.json`)**: 5 prompts spanning simple conversation (`p1`), factual QA (`p2`: `"Paris"`), arithmetic (`p3`: `"1591"`), programming (`p4`: `s[::-1]`), and a 45-token technical continuation (`p5`).
- **Sampling**: Deterministic greedy decoding (`temperature = 0`, `argmax`), `max_new_tokens = 16` (0.8B) / `12` (27B), `thinking = false`, stop on `<|im_end|>` (`248046`).
- **Reference**: CPU-only pinned `llama.cpp` (`fe14cad5`, `LLAMA_GEN_STEP=1`, 1 thread).

## Results — Qwen3.5-0.8B (All 5 Predeclared Prompts)

| Prompt | Category | `llama.cpp` Output (Obj) | FORTHBrain `precision` (Match / TV / max `|ΔlogP|`) | FORTHBrain `refcompat` (Match / TV / max `|ΔlogP|`) |
|---|---|---|---|---|
| `p1` (13 tok) | Conversation | `'Hello! How can I help you today? 😊'` | **Exact match** / `9.49e-3` / `4.97e-2` | **Exact match** / `3.06e-3` / `3.55e-2` |
| `p2` (24 tok) | Factual (`Paris`) | `' Paris'` (**PASS**) | **Exact match** (**PASS**) / `1.90e-2` / `3.22e-2` | **Exact match** (**PASS**) / `2.83e-2` / `2.37e-1` |
| `p3` (28 tok) | Arithmetic (`1591`) | `'1051'` (FAIL) | **Exact match** (FAIL) / `1.38e-2` / `4.67e-2` | **Exact match** (FAIL) / `1.12e-2` / `3.08e-2` |
| `p4` (27 tok) | Programming (`[::-1]`) | `'s[::-1]'` (**PASS**) | **Exact match** (**PASS**) / `8.61e-3` / `9.69e-2` | **Exact match** (**PASS**) / `6.56e-3` / `5.80e-2` |
| `p5` (45 tok) | Open continuation | `' the risk of overflow. However, the IEEE 754 standard does not'` | Diverges step 1 (`' the number of bits...'`) / `1.22e-2` / `9.77e-2` | Diverges step 3 (`' the risk of underflow...'`) / `7.92e-3` / `6.64e-2` |

## Results — Qwen3.8-27B Bounded Check (3 Objective Prompts)

| Prompt | Category | `llama.cpp` Output (Obj) | FORTHBrain `precision-fast` (`bf16-preserve`, Match / TV) | FORTHBrain `009I.2B.4-hybrid` (`bf16-ref`, Match / TV) |
|---|---|---|---|---|
| `p2` (24 tok) | Factual (`Paris`) | `'Paris'` (**PASS**) | **Exact match** (**PASS**) / `4.71e-3` | **Exact match** (**PASS**) / `3.66e-3` |
| `p3` (28 tok) | Arithmetic (`1591`) | `'1591'` (**PASS**) | **Exact match** (**PASS**) / `5.53e-6` | **Exact match** (**PASS**) / `1.99e-6` |
| `p4` (27 tok) | Programming (`[::-1]`) | ```` '```python\ns[::-1]\n```' ```` (**PASS**) | **Exact match** (**PASS**) / `2.64e-2` | **Exact match** (**PASS**) / `2.69e-2` |

## Scientific Interpretation (Exploratory — Not a Statistical Intelligence Claim)
1. **High-margin / objective tasks show zero behavioral divergence**: Across all 4 chat prompts on 0.8B (4/4 exact token-for-token matches) and all 3 objective prompts on 27B (3/3 exact token-for-token matches, 3/3 objective pass vs 2/3 on 0.8B), precision-preserving and reference-compatible modes produce identical greedy answers and identical objective scores.
2. **Low-margin open-ended continuations can branch**: On the 45-token open-ended technical continuation (`p5`, 0.8B), `refcompat` tracks `llama.cpp` closer in distribution (`TV 7.92e-3` vs `1.22e-2`, diverging at step 3 on `'overflow'` vs `'underflow'`, whereas `precision` diverges at step 1 on `'risk'` vs `'number'`). Both continuations are fluent and semantically coherent; reference agreement does not equate to higher answer quality.
3. **Confident predictions exhibit tiny distribution divergence**: On 27B `p3_arithmetic` (`37 * 43 = 1591`), where the model assigns near-1.0 probability mass to the correct digits, `TV` drops to `5.53e-6` (`precision-fast`) and `1.99e-6` (`hybrid`).
4. **Scope caveat**: This 5-prompt / 3-prompt evaluation provides exploratory behavioral evidence confirming H6; it does not establish statistically powered claims about general model intelligence.
