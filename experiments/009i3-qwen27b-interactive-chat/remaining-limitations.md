# Remaining limitations

- Experimental text-only execution for the validated 27B tensor and metadata
  profile. The text trunk uses 64 layers; the trailing MTP block and vision
  projector are outside this configuration. One architecture package can
  be selected per process.
- The CLI serializes and re-prefills the conversation each turn. Its existing
  message and prompt buffer limits and 4096-token engine capacity apply even
  though the GGUF advertises a larger context. `/context N` takes effect on
  the next load. `/new` clears recorded turns.
- Reference-compatible operation bindings are portable and intended for the
  tested numerical workloads. The short native conversation is usability
  evidence, not a numerical comparison with llama.cpp.
- Historical [Stage D](../009i2a2-q8-recurrent-compatibility/stage-d-disposition.md)
  and [Gate E](../009i2b3-qwen27b-multi-token/REPORT.md) remain failed under
  their original criteria. Remaining multi-token numerical discrepancies
  are preserved alongside the successful representative-block and
  position-zero [R001 evidence](../r001-numerical-fidelity/REPORT.md).
- Pure Forth F03 remains at 16/19 under the unchanged criteria. The
  host-libm F03 diagnostic reached 19/19; it is not an engine profile.
