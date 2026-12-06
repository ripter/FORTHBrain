"""Run independent production/pool probes and bounded regression controls."""

import json
import os
from pathlib import Path
import subprocess
import sys

from run_model import BASE, GFORTH, MODELS, ROOT, TEMP, prepare


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "evidence"
FLAKE = "tests/pool-exception-safety-009i4r3.fs"


def run(name, command, *, cwd=ROOT, limit=40, **overrides):
    env = {k: v for k, v in os.environ.items() if not k.startswith("FORTHBRAIN_")}
    env.update(
        FORTHBRAIN_LIBDIR=str(cwd / "build"),
        XDG_CACHE_HOME=str(TEMP / "cache"),
        TERM="xterm-256color",
        PYTHONDONTWRITEBYTECODE="1",
        OPENBLAS_NUM_THREADS="1",
        REVIEW_MODEL=str(MODELS / "Qwen3.5-0.8B-UD-Q8_K_XL.gguf"),
        **overrides,
    )
    try:
        process = subprocess.run(
            command, cwd=cwd, env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, timeout=limit,
        )
        status, log = process.returncode, process.stdout
    except subprocess.TimeoutExpired as error:
        status, log = "timeout", error.stdout or b""
    (TEMP / f"logs/{name}.log").write_bytes(log)
    print(f"{name}: {status}", flush=True)
    return status


def main():
    prepare()
    results = {}
    for name in ("pool", "production", "lifecycle"):
        extra = {"FORTHBRAIN_PORTABLE_CORE": "1"} if name == "lifecycle" else {}
        results[name] = run(name, [GFORTH, "forthbrain.fs", str(HERE / f"{name}.fs")], **extra)

    # Test compiled permissive dispatch on both engines without loading native code.
    text = (
        "require ./src/kernel-contract.fs "
        ": sample kernel-contract-q8 2 8 32 16 contract-check-dispatch ; "
        "' sample catch . cr bye"
    )
    for executable in (GFORTH, str(Path(GFORTH).with_name("gforth"))):
        name = Path(executable).name
        results[f"zero-align-{name}"] = run(f"zero-align-{name}", [executable, "-e", text])

    for name, script in (
        ("archived-b1", "experiments/009i5a/tools/009i5a-acceptance-b1.fs"),
        ("archived-bcd", "experiments/009i5a/tools/009i5a-acceptance-bcd.fs"),
        ("worker-throw", "tests/pool-worker-exception-009i4r3.fs"),
        ("partition-compat", "tests/pool-partition-compat-009i4r3.fs"),
        ("qwen-worker-reuse", "tests/qwen35-worker-reuse-009i4r3.fs"),
    ):
        results[name] = run(name, [GFORTH, script])

    for version, cwd in (("start", BASE), ("final", ROOT)):
        for attempt in range(1, 3):
            name = f"flake-{version}-original-{attempt}"
            results[name] = run(name, [GFORTH, FLAKE], cwd=cwd, limit=15)
        # Correct only the under-allocation in a temporary test copy. Load the
        # same modules from the respective checkout by making requires absolute.
        text = (cwd / FLAKE).read_text()
        assert text.count("M-ROWS 34 * allocate") == 1
        text = text.replace("M-ROWS 34 * allocate", "M-ROWS K-ROWS 32 / * 34 * allocate")
        text = text.replace("require ../", f"require {cwd}/")
        control = TEMP / "scratch" / f"fixture-sized-{version}.fs"
        control.parent.mkdir(exist_ok=True)
        control.write_text(text)
        name = f"flake-{version}-sized-control"
        results[name] = run(name, [GFORTH, str(control)], cwd=cwd, limit=15)

    ARCHIVE.mkdir(exist_ok=True)
    (ARCHIVE / "focused-exit-status.json").write_text(json.dumps(results, indent=2) + "\n")
    return any(results[name] != 0 for name in ("pool", "production", "lifecycle"))


if __name__ == "__main__":
    sys.exit(main())
