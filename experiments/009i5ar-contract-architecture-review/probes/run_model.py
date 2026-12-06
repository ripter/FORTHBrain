"""Reproduce bounded logit captures and paired timings using a Git source snapshot."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[3]
TEMP = ROOT / "build/tmp/009i5ar"
BASE = TEMP / "baseline"
START = "b7306a1ed8b55ca5b3c46dd99f9ad08db29a638d"
GFORTH = os.getenv("GFORTH_FAST", "gforth-fast")
MODELS = Path(os.getenv("REVIEW_MODELS", str(Path.home() / "dev/localGGUF")))


def prepare():
    for directory in (BASE / "build", TEMP / "logs", TEMP / "captures"):
        directory.mkdir(parents=True, exist_ok=True)
    snapshot = TEMP / "baseline-source.tar"
    with snapshot.open("wb") as archive:
        subprocess.run(
            ["git", "archive", START, "forthbrain.fs", "architectures",
             "backends", "src", "tests/pool-exception-safety-009i4r3.fs"],
            cwd=ROOT, stdout=archive, check=True,
        )
    subprocess.run(["tar", "-xf", snapshot, "-C", BASE], check=True)
    for library in (ROOT / "build").glob("libforth*.dylib"):
        shutil.copy2(library, BASE / "build" / library.name)


def run(label, version, mode, prompt="w2", size="08b", hook=False, action="capture"):
    cwd = BASE if version == "start" else ROOT
    filename = (
        "Qwen3.8-27B-UD-Q8_K_XL.gguf" if size == "27b"
        else "Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("FORTHBRAIN_")}
    env.update(
        XDG_CACHE_HOME=str(TEMP / "cache"),
        TERM="xterm-256color",
        OPENBLAS_NUM_THREADS="1",
        REVIEW_MODEL=str(MODELS / filename),
        REVIEW_MODE=mode,
        REVIEW_SIZE=size,
        REVIEW_PROMPT=prompt,
        REVIEW_HOOK=str(int(hook)),
        REVIEW_ACTION=action,
        REVIEW_PREFILL=str(TEMP / f"captures/{label}-prefill.bin"),
        REVIEW_DECODE=str(TEMP / f"captures/{label}-decode.bin"),
    )
    if mode == "native":
        env["FORTHBRAIN_LIBDIR"] = str(cwd / "build")
    else:
        env["FORTHBRAIN_PORTABLE_CORE"] = "1"
    log = TEMP / f"logs/{label}.log"
    with log.open("wb") as output:
        result = subprocess.run(
            [GFORTH, "forthbrain.fs", str(Path(__file__).with_name("model.fs"))],
            cwd=cwd, env=env, stdout=output, stderr=subprocess.STDOUT, timeout=180,
        )
    print(f"{label}: {result.returncode}", flush=True)
    if result.returncode or b"MODEL_REVIEW_OK" not in log.read_bytes():
        raise SystemExit(log)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["capture", "timing", "force-step"])
    args = parser.parse_args()
    prepare()
    if args.phase == "timing":
        for index, version in enumerate(("start", "final", "final", "start")):
            run(f"timing-{index}-{version}", version, "native", action="timing")
    elif args.phase == "force-step":
        for version in ("start", "final"):
            run(f"{version}-forced-27b-long32", version, "native",
                prompt="long32", size="27b", action="force-step")
    else:
        for version in ("start", "final"):
            for mode in ("native", "portable", "serial"):
                run(f"{version}-{mode}-08b-w2", version, mode)
            run(f"{version}-hook-08b-w2", version, "native", hook=True)
            run(f"{version}-native-08b-long32", version, "native", prompt="long32")
        run("final-native-27b-long32", "final", "native", prompt="long32", size="27b")
        run("final-native-27b-w2", "final", "native", size="27b")
