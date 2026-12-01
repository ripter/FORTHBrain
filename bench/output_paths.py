"""Shared archive-safe output-path policy for active FORTHBrain runners and tests.

By default, all active benchmark, research, and test entry points write newly
generated outputs under the ignored `build/` tree rather than into immutable
historical `experiments/` archives.

Explicit opt-in:
  Set `FORTHBRAIN_UPDATE_ARCHIVES=1` to target `experiments/<experiment_slug>`
  when intentionally regenerating an archive in a controlled workflow.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
UPDATE_ENV_VAR = "FORTHBRAIN_UPDATE_ARCHIVES"


def resolve_output_dir(experiment_slug: str, category: str = "bench-runs") -> Path:
    """Resolve output directory under build/<category>/<slug> unless opt-in is set."""
    if os.environ.get(UPDATE_ENV_VAR) == "1":
        return ROOT / "experiments" / experiment_slug
    return BUILD / category / experiment_slug
