# 009I.3A.1 — Remaining Limitations

1. **Historical text above the active prompt during terminal width narrowing**:
   `cli-ui-render` tracks and re-layouts the active `fb> ` prompt, multi-line wrapped input buffer, and popup menu whenever `cols` or `rows` changes (`SIGWINCH`). Earlier conversation lines already committed above `Prompt Row 0` are left to the host terminal emulator's own scrollback/reflow policy rather than cleared or reprinted in an alternate screen buffer, preserving inline terminal scrollback history by design.
2. **Grapheme clusters with zero-width joiners (ZWJ emoji sequences)**:
   Display-column clipping (`cli-type-clip`) and line-wrap coordinates (`+x-lines+rest`) use Gforth's `xc-width` codepoint widths (ASCII, accented UTF-8, and East Asian wide characters). Multi-codepoint ZWJ emoji sequences whose terminal rendering differs from the sum of individual codepoint widths may shift cursor column placement on that line.
3. **Directory completion candidate cap**:
   `cli-path-complete` caps directory entries at `CLI-MAX-CAND` (64 candidates) in filesystem `read-dir` order; typing an additional prefix character narrows large directories immediately.
4. **Experimental Qwen3.8-27B throughput**:
   No numerical kernels or model architectures were modified in 009I.3A.1; 27B CPU/NEON inference speeds and explicit per-load `/load-experimental-27b` guards remain unchanged from 009I.3 / 009I.3A.
