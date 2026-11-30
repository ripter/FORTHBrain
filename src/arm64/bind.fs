\ Optional Gforth-interface probe. libcc generates only ABI glue; numerical
\ computation remains in the Forth-generated assembly dylib.
require libcc.fs
c-library fb-native
\c #include <stddef.h>
\c extern float dot_forth_neon(const float *, const float *, size_t);
s" FORTHBRAIN_LIBDIR" getenv add-libpath
s" forthneon" add-lib
c-function dot-forth-native dot_forth_neon a a u -- r
end-c-library
