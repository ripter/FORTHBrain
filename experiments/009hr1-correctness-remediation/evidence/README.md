# Evidence index

| Artifact | Produced by | Purpose |
|---|---|---|
| `public-state-remediation.log` | `tests/qwen-remediation-009hr1.fs` | F01/F02/F05/F06 public state transactions and accessor bounds |
| `exception-propagation.log` | `tests/qwen-exception-009hr1.fs` | original exception identity and stack depth for recurrent and attention failures |
| `scratch-arithmetic.log` | `tests/qwen-scratch-009hr1.fs` | Q8 scratch formula, checked dimensions and invalid-dimension rejection |
| `focused-remediation.log` | `python3 -m unittest -v tests.test_009hr1_remediation` | focused Python acceptance tests, including independent native references |
| `broad-regression.log` | `python3 -m unittest discover -v -s tests -p 'test_*.py'` | repository-wide regression discovery |
| `archive-integrity.json` | `tools/archive-integrity.py` | 610 historical files and 30 stored 009H.1 hashes verified against Git |

The JSON deliverables in the parent directory are generated from these logs by
`tools/collect-results.py` where applicable.
