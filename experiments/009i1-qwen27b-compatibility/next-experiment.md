# Next experiment — first target block comparisons

**Milestone:** compare one recurrent block (`blk.0`) and one full-attention
block (`blk.3`) against pinned CPU llama.cpp using actual target predecessor
activations. Keep public 27B execution disabled. Do not run the complete 64-layer
trunk in this milestone.

## Required reference captures

Use pinned llama.cpp `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3` with a fixed
teacher-forced prefix long enough to:

- cross more than one convolution window (`kernel=4`, so at least 6 tokens);
- write multiple KV slots for the full-attention block;
- provide the actual input to each selected block, not an embedding substituted
  at a later layer.

Record CPU options, thread count, numerical mode, model SHA-256, token IDs,
positions and cache/state lengths before running.

## Stage B — `blk.0` recurrent

Compare:

- attn-norm output;
- `attn_qkv`, `attn_gate`, `ssm_beta`, `ssm_alpha` projections;
- sigmoid beta, softplus gate, convolution output and committed history;
- per-head L2 q/k, DeltaNet output, gated output, `ssm_out`;
- residual, post-attention norm, FFN gate/up/SwiGLU/down, block output;
- recurrent state and convolution history at `t=N` and after the next step.

Use the stage-B ceilings in `numerical-acceptance-plan.md`. Run portable and
native SSM on identical buffers and require bit equality separately from the
llama.cpp comparison.

## Stage C — `blk.3` full attention

Compare:

- attn-norm, Q/gate split, per-head Q/K RMSNorm, RoPE phases and rotated Q/K;
- K/V slot writes and position table;
- causal GQA scores, softmax, gated attention, output projection;
- residual, post-attention norm, FFN, block output.

Use the stage-C ceilings. Require exact cache-slot bytes for the same operation.

## Stop and archive

Stop at the first failing boundary: profile/tensor mismatch, missing predecessor
capture, non-finite value, state/history/position accounting mismatch,
portable/native SSM disagreement, or a predeclared bound failure. Archive the
first failing tensor and do not adjust the gate after observing the result.

A successful B/C milestone justifies a separate decision about a short
multi-token trunk run; it does not establish 27B support or complete-model
numerical parity.
