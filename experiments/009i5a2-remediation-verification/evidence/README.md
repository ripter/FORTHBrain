# Evidence index

Raw text logs are retained, including unsuccessful attempts. The files
ending in `.rc` hold subprocess exit statuses where captured. A zero harness
status for a probe that deliberately exercised a bad configuration does not
mean the adverse configuration passed.

| Evidence | What it contains |
|---|---|
| `initial-*.log`, `depth-boundaries.log`, `minimal-origin.log`, `trace-*.log`, `pre-fix-order-*.log`, `fixed-*.log` | Model-free reproduction, original declaration boundaries, historical and fixed controls, layer order, both engines and separate caches. |
| `current-before-targeted.log`, `current-after-targeted.log`, `baseline-relocated-targeted.log` | Paired regression controls under matching freshly built native libraries; the historical relocation control uses private reference dependencies. |
| `contract-adverse-run6.log` | Real production acceptance, including 186 rowloop entries and changed logits for the mixed record. Earlier gate harness logs remain: an unopened model did not bind the actual architecture, and duplicate relative/absolute module loads invalidated the gate's incumbent control. |
| `pool-adverse-run3.log`, `zero-alignment-*.log` | Reused raw/inline ABI/canary probe with adverse restrictions and checked/fast permissive alignment controls. The first pool probe's malformed sentinel was corrected and the earlier logs retained. |
| `stale-*-run2.log` | Same-binary or separate-process replay controls, including historical stale reuse. Initial compile failures from referring to native words before model open are retained in the earlier `stale-*.log` files. |
| `archived-verify-after-run2.log`, `focus-*.log` | Repeated preceding remediation reproduction and existing focused worker/kernel suites. The preceding run's native backend load failure is retained. |
| `parity-*.log`, `incumbent-parity.json` | Incumbent captures (effective batch, bindings, sample IDs, hashes, byte comparisons); native 27B forced-decode coverage and independent 0.8B serial reference. Unfinished 27B serial sanity attempt is retained. |
| `native-and-reference-build.json`, `runtime-provenance.log`, `reference-loader.log`, `broad-environment.log` | Native and comparison binary identities, compiler and libcc config, actual reference loader paths, and broad-run environment. |
| `broad-regression.log` | One full discovery after stabilizing the regression environment. Previous failed broad runs remain in `009i5a1-contract-safety-remediation/evidence/`. |
