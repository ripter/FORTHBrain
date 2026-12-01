\ 009A — discovery and compatibility without loading executable source.
require ../src/backends.fs
: .flag ( f -- ) if 1 . else 0 . then ;
: show-pkgs backend-catalog-count 0 do
    ." PKG=" i backend-package-id type
    ." ARCH=" i backend-package-arch type
    ." OS=" i backend-package-os type
    ." COMPAT=" i backend-package-compatible? .flag cr
  loop ;
: incompat-idx s" incompatible-x86" backend-find-package ;
: incompat-compat incompat-idx dup 0< if drop 0 else backend-package-compatible? .flag then ;
backend-catalog-load
." CATALOG_COUNT=" backend-catalog-count . cr
show-pkgs
." INCOMPAT_DISCOVERED=" incompat-idx 0>= .flag cr
." INCOMPAT_COMPAT=" incompat-compat cr
s" incompatible-x86" backend-load Value incompat-ok
." LOAD_INCOMPAT=" incompat-ok .flag cr
." COUNTER_AFTER_INCOMPAT=" backend-count . cr
." DISCOVERY_OK" cr
bye
