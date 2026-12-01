# Portable Backend Package Format (Experiment 009A)

## Layout

```
backends/<package-id>/
  backend.meta        # non-executable declarative metadata
  backend.fs          # executable Forth registration/implementation source
  README.md           # contributor notes (recommended)
  tests/              # optional focused tests
  LICENSE             # package license (metadata also records it)
```

The package may provide one operation or several. It does not need to implement
an entire inference backend.

## backend.meta keys

```
package_id=<stable package id>
package_version=1
arch=<arm64|x86_64|any|...>
os=<Darwin|Linux|any|...>
runtime=<gforth|any|...>
cell_bits=<32|64|any>
abi=<forth|libcc|neon+sdot|...>
capabilities=<comma-separated, may be empty>
requires=<comma-separated dependency source paths>
marker=<word that indicates dependencies are already present>
source=backend.fs
license=MIT
provides=<comma-separated operation ids>
```

`requires` and `marker` let a package avoid re-initializing dependencies already
loaded by the core. Dependency paths are interpreted relative to the repository
root by the loader.

## Catalog

`backends/catalog.txt` is a data index of package directories:

```
backends/apple-arm64
backends/portable
examples/backends/example-q4-rowloop
examples/backends/incompatible-x86
```

Adding a package means adding its directory to this data file, not editing the
neural core. The catalog distinguishes built-in packages from examples by path
only; no remote installation or download is implemented.

## Registration source

`backend.fs` is plain Forth. A minimal registration is:

```forth
' my-gemv s" vendor.operation.variant" s" gemv.q4_0.q8_0" s" any" 5 backend-register
```

Optional descriptor setters may refine version, formats, alignment, scratch, and
validation method after `backend-register` (the last candidate index is kept in
the registry). Implementations must use an existing operation contract; a package
must not reimplement the neural execution core.

## Compatibility and trust

- Metadata is checked before source is executed. Incompatible packages are never
  compiled, initialized, or dynamically linked.
- `backend.fs` is executable source and requires trust; profiles are data and are
  not executable.
- A package's entry point is not run during discovery or compatibility checking.
- Loading never automatically replaces an active operation.

## Discovering/loading from Forth

```forth
require src/backends.fs
backend-catalog-load
backend-catalog-show
s" example-q4-rowloop" backend-load .
backend-show
```

The autotuner uses the same registry:

```forth
require src/autotune.fs
at-register-defaults
0 at-bench-kind
0 at-select-kind
```

## Reusable vs board-specific code

Instruction-set implementations (for example NEON Q4_0 GEMV) are reusable across
boards with that ISA and ABI. Board-specific configuration (memory sizes, core
counts, filesystem paths, linker flags) belongs in a board/runtime package, not
in the numerical operation. A Raspberry Pi contributor can add a Linux ARM64
package without editing Apple `build/*.sh` files.
