# Regression evidence

- `focused.log` — focused 009I.3A/engine/CLI regression, final code.
- `broad-unittest.log` — full `python3 -m unittest discover -s tests -p
  'test_*.py' -v` run on the final code.
- `broad-started.txt` — UTC start timestamp for the broad run.

`regression-results.json` contains parsed counts, durations, log SHA-256
digests, archive-integrity results and the development clock.
