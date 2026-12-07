\ Run as gforth -e "$(cat path/to/this-file)" from the checkout root
\ with FORTHBRAIN_LIBDIR set. This preserves cwd-relative include resolution.
." start " .s cr
require src/model-portable.fs
." model-portable " .s cr
require src/interactive-parallel.fs
." interactive-parallel " .s cr
require src/kernel-contract.fs
." kernel-contract " .s cr
require src/arm64/bind-q8_0-q8_0.fs
." bind-q8 " .s cr
require src/arm64/bind-q4_1-q8_1.fs
." bind-q41 " .s cr
require src/arm64/bind-quantize.fs
." bind-quantize " .s cr
require src/pool-state.fs
." pool-state " .s cr
require src/model-native.fs
." model-native " .s cr
bye
