\ Test helpers for void operations. F: -- . CATCH restores stack depth,
\ not argument values; never dereference or free its restored slots.
: catch-load2 ( a u xt -- code )
  catch dup if { errc } 2drop errc then ;
: catch-load3 ( a u n xt -- code )
  catch dup if { errc } 2drop drop errc then ;
