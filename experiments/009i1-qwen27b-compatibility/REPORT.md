# Experiment 009I.1 — Qwen3.8-27B compatibility foundations

- **Starting commit:** `73cab21278a74be298352cb11341a62da6452f4a`
- **Implementation commits:** `6d9a5d7ebffec812128a1d335a5329e3049ed9a5`,
  `f54777b`
- **Archive commit:** `a0f88d8` (the contract, evidence and acceptance plan)
- **Final commit:** the commit containing this report
- **Model assistant used:** DeepSeek Flash Latest (`openrouter`,
  `~deepseek/deepseek-flash-latest`); no Claude or Anthropic model was used
- **Target (metadata and isolated tensors only):**
  `/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf`,
  31,457,991,680 B, SHA-256
  `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`
- **Executed reference:** `Qwen3.5-0.8B-UD-Q8_K_XL.gguf`,
  1,186,443,520 B, SHA-256
  `167183aecc0735359970e977c21a88c7d69112be06aa5d2df27c0d2a23662805`
- **Reference source:** llama.cpp `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3`
- **Development duration:** approximately 45 minutes
- **Scope:** compatibility foundations only. No target transformer layer was
  executed; the public 27B guard remains enabled.

**Result: complete for the scoped prerequisites.** The exact target profile is
recognized by an opt-in validator, Q8_0 embedding rows decode correctly, the
64-layer text trunk is separated from the trailing MTP block, the untied BF16
vocabulary projection is validated on real target weights, target-shaped
allocations and failure cleanup are measured, and the target recurrent
dimensions and `48:16` modulo head mapping are independently verified. The
model is ready for the staged first-block comparisons in
[next-experiment.md](next-experiment.md), not for general 27B support.

---

## 1. Starting state and model identity

The working tree was clean at the expected commit. Both model SHA-256 values
were recomputed from the files and matched the reported identities; the target
file size matched exactly.

The actual GGUF metadata and tensor directory were read independently of the
Forth parser by `tools/extract_target_profile.py`. The resulting profile is
`target-model-profile.json`; the full 866-tensor directory is
`tensor-inventory.json`.

| Identity | Value |
|---|---|
| Architecture | `qwen35` |
| GGUF | v3, alignment 32, 51 KV entries, 866 tensors |
| File / tensor payload | 31,457,991,680 B / 31,446,994,944 B |
| Header + alignment | 10,996,736 B |
| `block_count` / `nextn_predict_layers` | 65 / 1 |
| Executable trunk | 64 layers |
| Full attention | `3,7,11,...,63` (16) |
| Recurrent | 48 layers |
| Hidden / FFN | 5,120 / 17,408 |
| Query / KV heads | 24 / 4 |
| Head length | 256 |
| Vocabulary | 248,320 |
| Recurrent | `s_k=128`, `n_k=16`, `n_v=48`, conv 10,240, kernel 4 |
| RoPE | dim 64, sections `[11,11,10,0]`, base 1e7 |
| Embedding | Q8_0 `[5120,248320]`, row 5,440 B |
| Output | BF16 `[5120,248320]`, row 10,240 B, untied |
| Output norm | F32 `[5120]` |
| MTP | `blk.64`, 15 tensors |
| Chat template | 9,993 B, SHA-256 `12827f24...aadce`, exact repo match |

Size reconciliation is explicit in
[target-compatibility-contract.md](target-compatibility-contract.md#8-size-reconciliation):
the old "26.29 GB" is decimal GB of all Q8_0 tensors, while "32 GiB" is the
binary KV payload at the advertised 262,144 context. The advertised context is
not a validated runtime capacity.

## 2. Implemented compatibility changes

### Q8_0 input embedding

- `q35m-type-embeddable?` now includes Q8_0 (type 8).
- `q35m-init` checks rank 2, `K == hidden_size`, row count, Q8_0 `K % 32 == 0`,
  checked row size `K/32*34`, and exact tensor extent `rows * row_bytes`.
- `q35m-decode-row` dispatches F32/F16/BF16/Q8_0; Q8_0 reuses the existing
  architecture-independent `dequant-q8_0-row` primitive.
- `q35m-embedding` validates the token ID, computes the row address from the
  validated stride, and decodes into the F32 activation representation.

### Text trunk / MTP separation

- `q35-n-layer-all` stores `block_count`; `q35-n-nextn` stores the optional
  `nextn_predict_layers`; `q35-n-layer` is the executable trunk.
- `q35-check-mtp-block` validates the actual dense full-attention MTP form and
  the four NextN tensors.
- `q35-check-nextn-placement` rejects NextN tensors inside the trunk, missing
  declared MTP tensors, and extra NextN blocks.
- `q35-block-token`, `q35r-block-token` and `q35m-layer` reject blocks outside
  the trunk. MTP is excluded from tensor validation, KV/recurrent state and
  execution.

### Untied BF16 projection

- `output.weight` is checked as rank 2, `K=5120`, `M=248320`; the profile
  validator requires BF16 storage and the exact byte extent.
- `q35m-logits-bytes` returns the checked full-vocabulary size (993,280 B).
- The isolated probe confirms `out_tid != tok_tid`, `tied=0`, and dispatch to
  `gemv-bf16-f32`; no tied-embedding fallback is possible for this profile.

### Target profile validation and public guard

- `q35m-target-27b-profile?` / `q35m-validate-target-27b` validate the exact
  metadata, tokenizer arrays, schedule, MTP block and tensor contracts without
  reading weight payloads or allocating state.
- `architectures/qwen35/arch.fs` still accepts only the 0.8B configuration. The
  27B target is **not** publicly registered.

### Accounting

- Added `q35-scratch-bytes`, `q35r-scratch-bytes`, `q35m-alloc-bytes`,
  `q35m-block-scratch-bytes`, `q35m-recurrent-scratch-bytes`.
- The historical `q35m-mem-bytes` value is retained for 009G.2 compatibility;
  the corrected total is reported separately.
- An initial double count of the attention score buffer was found and removed
  (scores were in both the KV figure and the block-scratch figure).

## 3. Numerical validation outcomes

Acceptance criteria were fixed in the test before evaluating target rows and
weights.

### A. Input embedding — pass

| Check | Result |
|---|---|
| Actual rows: 0, 1, 760, 3841, 13477, 37550, 33075, 248044, 248046, 248055, 248319 | 11/11 bit-identical to independent Python decode |
| Row offsets | exactly `token_id * 5440` |
| Synthetic two-block row | bit-identical; includes zero, negative and positive lanes |
| Invalid IDs `-1`, `248320`, `1000000000` | all raise before a read |
| Numerical max abs | 0.0 |
| Byte agreement | exact for every sampled row |

### F. Untied BF16 vocabulary projection — pass (isolated)

| Check | Result |
|---|---|
| Final RMSNorm vs independent double-precision reference | bit-identical, max abs 0.0 |
| Full 248,320 logits vs independent BF16 row projection | bit-identical, max abs 0.0 |
| Cosine | 1.0 (reported as 0.9999999999999999 by floating reduction) |
| Top-1 | 98709, exact |
| Top-5 set | exact |
| Output type / shape | BF16 `[5120,248320]` |
| Tied fallback | none (`out_tid=0`, `tok_tid=2`) |

This is a bounded isolated workload on real target weights, not a complete
model run.

### Recurrent geometry and mapping — pass

| Check | Result |
|---|---|
| Target geometry | 48 value heads, 16 key heads, state 128 |
| One portable DeltaNet step | output and state bit-identical to independent sequential reference |
| Mapping `h mod 16` | bit-identical |
| Alternative `h mod 4` | differs by 1.5742308497428894 max abs |

### Text trunk / MTP — pass

| Check | Result |
|---|---|
| Trunk / all / MTP | 64 / 65 / 1 |
| Full / recurrent | 16 / 48 |
| MTP tensors | 15 |
| Direct `blk.64` full-attention call | rejected |
| Direct `blk.64` recurrent call | rejected |
| Inconsistent metadata fixtures | all four rejected before kernel entry |

## 4. Allocation and memory results

Only 128 and 512 token capacities were actually allocated; larger values are
calculated.

| Context | Actual allocation | Calculated | Legacy reported | Omitted scratch |
|---:|---:|---:|---:|---:|
| 128 | 174,849,600 B | 174,849,600 B | 173,713,920 B | 1,135,680 B |
| 512 | 225,188,928 B | 225,188,928 B | 224,053,248 B | 1,135,680 B |
| 4,096 | — | 695,022,656 B | — | 1,135,680 B |
| 16,384 | — | 2,305,881,152 B | — | 1,135,680 B |
| 32,768 | — | 4,453,692,480 B (4.148 GiB) | — | 1,135,680 B |
| 262,144 advertised | — | 34,523,051,072 B (32.152 GiB) | — | not validated |

Recurrent state alone is 156,893,184 B (149.625 MiB): 5,898,240 B convolution
history plus 150,994,944 B DeltaNet state. KV payload is 131,072 B per
position, plus the position table and score scratch.

The widest Q8 scratch consumer is `ffn_down` at `K=17408`, requiring 18,496 B;
the allocated scratch is exactly 18,496 B.

All allocations released cleanly: ready false, all model/recurrent/KV pointers
zero. Ten injected partial-allocation failures each produced a nonzero
exception, ready/valid false, all pointers zero, depth 0, and an immediate
successful retry.

## 5. Regression and archive integrity

| Suite | Tests | Outcome |
|---|---:|---|
| New 009I.1 compatibility suite | 9 | pass (7.089 s) |
| 0.8B complete model (009G.2) | 12 | pass (195.736 s) |
| 009HR.1 remediation | 10 | pass |
| 009HR.2 numerical validation | 4 | pass (combined 110.508 s) |
| Broad discovery | **184** | **pass (805.469 s)** |

The broad baseline was 175 tests; the 9 new tests bring it to 184. No existing
tolerance was relaxed. The 0.8B path still selects and initializes, with 24
trunk layers, 6 full-attention layers and 18 recurrent layers.

All 672 pre-existing experiment files are byte-identical to the starting commit
(`mismatches: []`); the combined digest under the documented record format is
`88e226938dba6f0fc30895cf7706183f5e35c1582b9ffc0da2ccdd9bad3beb0e`.

## 6. Remaining blockers and limits

1. No target transformer layer has been executed. The next milestone is the
   first recurrent and full-attention block comparisons.
2. The public 27B guard remains enabled; there is no public 27B Brain.
3. MTP and speculative decoding are not implemented or executed.
4. F03 remains unresolved. The 0.8B 19-position failures are preserved as
   baseline evidence and are not reinterpreted.
5. The advertised 262,144 context is not validated; only 128 and 512 were
   actually allocated. Multiworker and non-portable target execution are
   outside the claim.
6. No target-native SSM comparison was made; portable target dimensions and
   mapping were verified. Native/portable target equivalence is a later gate.

## 7. Proposed acceptance gates

The staged A–I plan is in
[numerical-acceptance-plan.md](numerical-acceptance-plan.md). It defines
embedding, first recurrent block, first full-attention block, middle/late
blocks, complete single-token trunk, complete vocabulary projection, short
multi-token state, incremental replay, and independent generation, with
separate local and accumulated bounds, margin-aware top-token comparisons, and
explicit stop conditions.

## 8. Deliverables

| File | Contents |
|---|---|
| `target-model-profile.json` | Machine-readable exact profile |
| `tensor-inventory.json` | All 866 tensors with dims/type/bytes/offset |
| `target-compatibility-contract.md` | Profile, tensor, tokenizer and MTP contract |
| `embedding-correctness-results.json` | 11 real rows + synthetic block evidence |
| `text-trunk-validation-results.json` | Separation and inconsistent-metadata results |
| `output-projection-results.json` | Norm and untied BF16 logits evidence |
| `allocation-validation-results.json` | Accounting, release and injected failures |
| `memory-accounting.json` | Categories and representative contexts |
| `recurrent-mapping-validation.md` | Target geometry and modulo mapping |
| `recurrent-mapping-results.json` | Bit-equality measurements |
| `numerical-acceptance-plan.md` | Staged A–I gates and stop conditions |
| `regression-results.json` | Broad and focused outcomes |
| `archive-integrity.json` | Pre-existing archive byte check |
| `investigation-log.md` | Chronology, failed attempts and corrections |
| `next-experiment.md` | Bounded first-block milestone |
| `tools/` | Independent extraction, accounting, collection and archive tools |

## 9. Reproduction

```sh
# identity, profile and inventory (re-hashes the full target)
python3 experiments/009i1-qwen27b-compatibility/tools/extract_target_profile.py \
  /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf \
  experiments/009i1-qwen27b-compatibility

# isolated compatibility suite
python3 -m unittest -v tests.test_qwen27b_compatibility_009i1

# measured archives
python3 experiments/009i1-qwen27b-compatibility/tools/collect_results.py
python3 experiments/009i1-qwen27b-compatibility/tools/memory_accounting.py
python3 experiments/009i1-qwen27b-compatibility/tools/archive_integrity.py
```

## 10. Completion statement

The target compatibility foundations are independently validated: exact
identity, Q8_0 embedding, 64/1 trunk/MTP separation, untied BF16 projection,
target-shaped allocation and cleanup, and target recurrent geometry/mapping.
The model is ready for staged experimental layer execution. It is not ready
for general 27B support, and this experiment makes no such claim.
