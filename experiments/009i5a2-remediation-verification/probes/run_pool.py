"""Reuse the independent 009I.5A.R raw/inline canaries with adverse dispatch cases."""

import argparse
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    args = parser.parse_args()
    root = args.checkout.resolve()
    scratch = root / "build/tmp/009i5a2"
    scratch.mkdir(parents=True, exist_ok=True)
    original = root / "experiments/009i5ar-contract-architecture-review/probes/pool.fs"
    prefix = original.read_text().split(": restrictions ( -- )", 1)[0]
    prefix = prefix.replace("require ../../../src/", f"require {root}/src/")
    combined = scratch / "pool-probe.fs"
    combined.write_text(prefix + (HERE / "pool-restrictions.fs").read_text())
    return subprocess.run(
        ["gforth-fast", "forthbrain.fs", str(combined)], cwd=root, timeout=60
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
