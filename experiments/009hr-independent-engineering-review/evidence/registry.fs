require ../../../src/architectures.fs
s" fixture" arch-load-package drop
." selected_before=" arch-selected-id type cr
s" missing" arch-load-package ." unknown_found=" . cr
." selected_after=" arch-selected-id type cr
bye
