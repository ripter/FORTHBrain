# Forth ownership and native execution

`src/dot-product.fs` defines portable `dot-f32` and `dot-f32-ptr ( x-addr y-addr n -- ) ( F: -- result )`. Both read binary32 inputs with `sf@` and multiply/accumulate in Gforth's binary64 floating stack. The pointer variant advances local addresses. Neither is a NEON implementation.

`src/arm64/generate.fs` is the *numerical source* of `dot_forth_neon`. The Forth word `line ( c-addr u -- )` prints one assembly line; `emit-kernel ( -- )` calls it with explicit instruction strings and is invoked when the source is interpreted. This is **textual assembly generation**, not a composable instruction-word assembler or native JIT. The Forth source chooses four independent vector accumulators (`v0`–`v3`), 16 elements per iteration, `ld1` loads for x and y, four `fmla.4s`, vector additions and pairwise horizontal reduction, then `fmul`/`fadd` for 0–15 scalar tail elements. It chooses FP32 accumulation and returns +0 for n=0. There is no C numerical code in this route.

`sh bench/build.sh` invokes `gforth src/arm64/generate.fs > build/dot-forth-neon.s`, then Apple Clang assembles `build/dot-forth-neon.o` and links `build/libforthneon.dylib`. Clang/as/ld, macOS dylib loading, and Gforth are external dependencies. The generated assembly is left in ignored `build/`; the archived disassembly in `../001-dot-product/native-code-disassembly.txt` shows, for example:

```asm
ld1   {v4.4s, v5.4s, v6.4s, v7.4s}, [x0], #64
ld1   {v16.4s, v17.4s, v18.4s, v19.4s}, [x1], #64
fmla  v0.4s, v4.4s, v16.4s
fmla  v1.4s, v5.4s, v17.4s
fmla  v2.4s, v6.4s, v18.4s
fmla  v3.4s, v7.4s, v19.4s
```

The ABI is `float dot_forth_neon(const float *x, const float *y, size_t n)`: on Apple ARM64, x0/x1/x2 carry the two addresses and count, s0 carries the binary32 result. The code uses only caller-saved x0–x2 and SIMD v0–v7/v16–v19; it does not alter SP or callee-saved registers. The caller owns readable contiguous 4-byte-aligned input buffers. No extra 16-byte alignment is required; zero and nonmultiples of 16 are handled.

`src/arm64/bind.fs` uses existing Gforth `libcc`: `add-libpath` via `FORTHBRAIN_LIBDIR`, `add-lib forthneon`, and `c-function dot-forth-native dot_forth_neon a a u -- r`. Here `r` is a Gforth floating-stack value converted from the C `float` return. `libcc` generates minimal ABI glue at binding time; it does **not** implement the arithmetic. Python `ctypes` calls the dylib directly for native timing. `bench/timer.c` is C timing/dispatch infrastructure, while `reference/dot-product.c` contains independent C competitors. These are distinct from the Forth numerical kernel.

Changing the kernel means editing the Forth generator, emitting assembly again, assembling/linking and loading a rebuilt dylib. The installed Gforth ARM64 assembler source contains no usable instruction definitions. Gforth's dynamic superinstructions do not make this generated kernel interactively replaceable. No executable-memory permission change, custom assembler, JIT, or Gforth fork was used.
