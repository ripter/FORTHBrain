# Incompatible example package

Its metadata declares x86_64/Linux, so the Apple ARM64 host must reject it from
metadata alone. `backend.fs` contains an observable marker and a candidate
registration; the test verifies that this source is never executed and that the
marker file is not created.
