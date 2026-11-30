# FORTHBrain research rules

Keep portable numerical kernels in Forth. Forth-authored assembly or machine code is allowed; C/C++ numerical implementations are independent competitors only. Python is for independent validation and orchestration. Identify and separate minimal interoperability infrastructure. Do not wrap a C kernel as a Forth kernel, fork Gforth, or implement a compiler. Preserve raw measurements and failed attempts; never relax correctness for a candidate. Compare identical input buffers, numerical modes, cache conditions, and threading. No GPU, model loader beyond scoped experiment requirements, Brainware, or general tensor library.

Do not use Claude/Anthropic models for this project. Local model advisors, if available, must not run concurrently with timing and must not alter correctness criteria or other users' services.

## Mandatory Git policy

Before beginning any new implementation task:
- Inspect the current Git status and working-tree changes.
- Commit the completed previous experiment if it has not already been committed.
- Verify that the previous experiment's deliverables are preserved and record the starting commit hash.
- Do not commit unrelated user changes, credentials, private configuration, model weights, or unnecessary generated binaries.

At the completion of an assignment:
- Run the relevant correctness tests and verify all earlier experiment archive checksums remain unchanged.
- Commit all completed experiment source, documentation, tests, and archived evidence.
- Report the starting and final commit hashes and verify the working tree is clean (except any explicitly documented unrelated user changes).
- Do not leave a completed experiment uncommitted.
- Do not publish or push to a remote repository without explicit user authorization.
