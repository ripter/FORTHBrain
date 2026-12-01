# Apple ARM64 backend package

Registers the existing Forth-authored ARM64/NEON/SDOT implementations already in
`src/` against stable operation contracts. This package is compatible only with
arm64 Darwin + Gforth + 64-bit cells. Loading it loads the existing model/native
dependency stack via `requires` in `backend.meta`. It does not apply any operation.
