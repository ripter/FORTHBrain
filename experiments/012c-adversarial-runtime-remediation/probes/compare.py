"""Compare full vectors in sequential, fresh Gforth processes at both revisions.

From the repo root, set FORTHBRAIN_SMOLLM2 and FORTHBRAIN_QWEN35_08B to the
local files, build the native libraries, and run python3 <this script>.
"""
import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import tarfile

ROOT = Path.cwd()
TMP = ROOT / "build/tmp/012c"
START = "b661e97204ec6fcd0fd4b25917cc95a8d9e5f4b4"
PROBE = Path(__file__).with_name("parity.fs").resolve()
BASE = TMP / "baseline-source"
RUN = runpy.run_path(str(ROOT / "tools/bench-pids.py"))["run_recorded"]


def snapshot():
    paths = ["forthbrain.fs", "src", "architectures", "backends", "chat"]
    data = subprocess.check_output(["git", "archive", START, *paths])
    BASE.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        archive.extractall(BASE, filter="data")
    # The macOS install names are relative to build/, even with an absolute
    # libdir setting. Use the same generated kernels in both directories.
    (BASE / "build").mkdir(exist_ok=True)
    for lib in (ROOT / "build").glob("libforth*.dylib"):
        shutil.copy2(lib, BASE / "build" / lib.name)


def capture(checkout, tag, model, mode, model_path):
    path = TMP / f"{model}-{mode}-{tag}.bin"
    env = dict(os.environ, MODE=mode, MODEL_FILE=model_path, CAPTURE=str(path),
               FORTHBRAIN_LIBDIR=str(checkout / "build"),
               XDG_CACHE_HOME=str(TMP / ("cache-" + tag)))
    cmd = [env.get("FORTHBRAIN_GFORTH") or shutil.which("gforth-fast"),
           "forthbrain.fs", str(PROBE)]
    rc, text = RUN(cmd, cwd=checkout, env=env, pid_dir=TMP / "pids",
                   timeout=1200, task=f"parity-{model}-{mode}-{tag}")
    print(tag, model, mode, "exit", rc, flush=True)
    if rc:
        raise RuntimeError(text.replace(str(Path.home()), "<home>"))
    print("\n".join(line for line in text.splitlines() if " used=" in line))
    return path.read_bytes()


def main():
    snapshot()
    rows = []
    for model, key, width in [("smollm2", "FORTHBRAIN_SMOLLM2", 49152),
                              ("qwen08b", "FORTHBRAIN_QWEN35_08B", 248320)]:
        for mode in ("native", "optimized", "portable"):
            before, after = [capture(repo, tag, model, mode, os.environ[key])
                             for repo, tag in [(BASE, "before"), (ROOT, "after")]]
            size = 4 * width
            if len(before) != 4 * size or len(after) != 4 * size:
                raise ValueError("expected four complete vocabulary vectors")
            for index, phase in enumerate(("prefill", "decode", "continuation", "edit")):
                a = before[index*size:(index+1)*size]
                b = after[index*size:(index+1)*size]
                rows.append(dict(model=model, mode=mode, phase=phase, bytes=size,
                                 baseline_sha256=hashlib.sha256(a).hexdigest(),
                                 candidate_sha256=hashlib.sha256(b).hexdigest(),
                                 differing_bytes=sum(x != y for x, y in zip(a, b))))
    (TMP / "parity.json").write_text(json.dumps(rows, indent=2) + "\n")
    if any(row["differing_bytes"] for row in rows):
        raise SystemExit("logit mismatch; retain binaries for investigation")


if __name__ == "__main__":
    main()
