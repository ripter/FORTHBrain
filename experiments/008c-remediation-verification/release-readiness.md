# Release-readiness recommendation

**NOT READY due to identified unresolved blockers.** This recommendation concerns a narrowly labeled experimental scientific/numerical preview and the integrity of its reproduction workflow, not production, security, or legal approval.

## Smallest release prerequisites

1. **Protect historical evidence by default.** Redirect all active historical benchmark runners to a non-archive output directory by default or supply and document an equally safe guarded invocation. Explicitly warn that historical archive scripts such as `008b-review-remediation/statistical-correction.py` write into their own archive and must be run in a disposable export or via a safe wrapper. Verify the relevant commands leave tracked archive hashes unchanged.
2. **Prevent unsupported new criterion results.** In the active 008 research runner, remove or clearly mark the `all_5_criteria_met` field and related “predeclared” success interpretation as unverified unless the specified correction is genuinely performed under a fully specified design. Correct the first two 008B erratum t-test values in a **new** linked erratum; do not alter historical 008B evidence.
3. **Make the Q8_1 domain and public claim truthful.** Resolve the accepted tiny-scale `1e-37` counterexample either in behavior or by explicitly documenting the accepted non-GGML-equivalent corner and removing the universal byte-identity claim. Add a regression covering portable/native and the pinned reference; do not weaken the existing correctness tests or silently redefine supported behavior. The original 2048/NaN rejection should remain covered.
4. **Correct prefix reporting.** Link a new erratum explaining that `51/56` is the sum of prefixes, not a known count of matching historical positions. If citing our current replay, label `55/56` as the fresh positional result. Also clarify that the native selector preserves unrelated custom operations and avoid extrapolating “unconditional” label bias beyond tested task frames.

The changes above are targeted corrections, not a request for additional optimization, a new behavioral campaign, or a wholesale repository refactor. A later reviewer should rerun the focused tests and verify archive hashes.

## Explicitly separate assessments

* **Scientific:** scoped task-logit intervention effects are demonstrated; semantic specificity, general capability, and preregistered all-five compliance are not established.
* **Numerical:** the tested ordinary Q8_1 cases, overflow/NaN rejection, portable cache, and restoration pass. Universal accepted-domain GGML byte parity does not.
* **Reproducibility:** a local-dependency clean build passed, but older benchmark output defaults remain unsafe. The network-fetch path, fresh model download, other hosts and architectures were not independently tested.
* **Licensing:** `THIRD_PARTY_NOTICES.md` identifies unresolved Gforth GPL/image, transitive notice and model-redistribution questions. Obtain appropriate review for the actual distribution form; technical success is not legal clearance.
* **Security and production:** explicitly not assessed. No claim of security audit or production readiness is made.
