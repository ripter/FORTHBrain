\ This source must never be loaded on the Apple ARM64 target.
." INCOMPATIBLE_BACKEND_EXECUTED" cr
s" build/backend-incompatible-executed.flag" w/o create-file throw
  dup >r s" incompatible backend executed" rot write-file throw r> close-file throw
: incompatible-candidate ( W x y M K -- ) 2drop 2drop ;
' incompatible-candidate s" incompatible.x86.candidate" s" gemv.q4_0.q8_0" s" x86_64" 0 backend-register drop
