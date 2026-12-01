\ FORTHBrain activation-instrumentation contract.
\
\ The public engine always exposes safe no-op cleanup words. An architecture
\ package that supports activation observation may replace these deferred words
\ with its own implementation after it is selected.

Defer act-restore
Defer act-obs-free

: act-noop ( -- ) ;
' act-noop is act-restore
' act-noop is act-obs-free
