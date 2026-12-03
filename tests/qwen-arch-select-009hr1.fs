\ Experiment 009HR.1 — failed architecture lookup must not change the selected ID.

require ../forthbrain.fs

: .flag ( f -- ) if 1 . else 0 . then ;
s" fixture" arch-load-package ." LOAD_FIXTURE=" .flag cr
." BEFORE=" arch-selected-id type cr
s" missing" arch-load-package ." LOAD_MISSING=" .flag cr
." AFTER=" arch-selected-id type cr
." PRESERVED=" arch-selected-id s" fixture" str= .flag cr
arch-free
." ARCH_SELECT_DONE=1" cr
bye
