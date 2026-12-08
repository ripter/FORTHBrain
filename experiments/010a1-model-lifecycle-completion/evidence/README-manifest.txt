010A.1 evidence manifest — non-self-referencing by design (finding F7).

Verify with:

    cd experiments/010a1-model-lifecycle-completion/evidence
    shasum -a 256 -c sha256.sum

Every listed file must report OK. The manifest (this file and
`sha256.sum`) intentionally does not list itself, so `shasum -c` verifies
cleanly — unlike the historical 010a manifest whose self-entry can never
verify (the documented command for that archive is in
`../archive-integrity.json`).
