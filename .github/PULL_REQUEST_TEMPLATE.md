## Summary

Describe the change, affected files, and whether this is a documentation fix, code change, or archived experiment (`experiments/<id>/`).

## Verification

- [ ] Checked `tests/test_config_portability_011a.py` (no developer home paths outside `experiments/`)
- [ ] Preserved historical `experiments/` archives unmodified (any corrections issued as additive errata)
- [ ] Kept `tests/qwen27b-exec-009i2b.fs` and `tests/qwen27b-generate-009i2b.fs` untracked and untouched
- [ ] Verified stack balance (`depth=0`, `fdepth=0`) and relevant tests for any Forth changes
- [ ] Checked that no personal emails, credentials, or private paths were introduced

## AI Assistance & Cost Disclosure

- **AI models used (if any):** <!-- e.g., none / model name + role; confirm AGENTS.md model policy respected -->
- **How results were verified independently:** <!-- commands, tests, or oracle checks actually run -->
- **Optional expenditure note:** <!-- omit private account/billing details -->
