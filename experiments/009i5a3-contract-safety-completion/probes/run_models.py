"""Capture full production logits in byte-matched before/after environments."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

REUSED = Path("experiments/009i5ar-contract-architecture-review/probes")
MODELS = {
    "08b": "Qwen3.5-0.8B-UD-Q8_K_XL.gguf",
    "27b": "Qwen3.8-27B-UD-Q8_K_XL.gguf",
}
CASES = (
    ("08b", "w2", "native", False, "capture"),
    ("08b", "long32", "native", False, "capture"),
    ("27b", "w2", "native", False, "capture"),
    ("27b", "long32", "native", False, "capture"),
    ("27b", "long32", "native", False, "force-step"),
    ("08b", "w2", "native", True, "capture"),
    ("08b", "w2", "portable", False, "capture"),
    ("08b", "w2", "serial", False, "capture"),
)


def run(root, output, tag, case):
    size, prompt, mode, hook, action = case
    model = Path.home() / "dev/localGGUF" / MODELS[size]
    prefill = output / "captures" / f"{tag}-prefill.bin"
    decode = output / "captures" / f"{tag}-decode.bin"
    env = {key: value for key, value in os.environ.items() if not key.startswith("FORTHBRAIN_")}
    env.update(
        TERM="xterm-256color", OPENBLAS_NUM_THREADS="1",
        XDG_CACHE_HOME=str(root / "build/tmp/009i5a2/regression-cache"),
        REVIEW_MODEL=str(model), REVIEW_SIZE=size, REVIEW_PROMPT=prompt,
        REVIEW_MODE=mode, REVIEW_HOOK=str(int(hook)), REVIEW_ACTION=action,
        REVIEW_PREFILL=str(prefill), REVIEW_DECODE=str(decode),
    )
    if mode == "native":
        env["FORTHBRAIN_LIBDIR"] = str(root / "build")
    else:
        env["FORTHBRAIN_PORTABLE_CORE"] = "1"
    log = output / "logs" / f"{tag}.log"
    with log.open("wb") as stream:
        subprocess.run(["gforth-fast", "forthbrain.fs", str(REUSED / "model.fs")],
                       cwd=root, env=env, stdout=stream, stderr=subprocess.STDOUT,
                       timeout=500, check=True)
    return read_capture(output, tag, case)


def read_capture(output, tag, case):
    size, prompt, mode, hook, action = case
    text = (output / "logs" / f"{tag}.log").read_text()
    assert "MODEL_REVIEW_OK" in text
    effective = 1 if mode == "serial" or hook else 8
    fallback = "hook-active" if hook else "batch-size-1" if mode == "serial" else "none"
    workers = (10 if size == "27b" else 8) if mode == "native" else 1
    prefill_info = next(line for line in text.splitlines() if line.startswith("PREFILL "))
    decode_info = next(line for line in text.splitlines() if line.startswith("DECODE "))
    assert f"workers={workers} " in prefill_info
    assert f"eff={effective} " in prefill_info and f"fallback={fallback} " in prefill_info
    assert "compatible=1" in prefill_info
    prompt_tokens = 32 if prompt == "long32" else 13
    greedy_eog = size == "27b" and prompt == "long32" and action == "capture"
    decode_steps = 1 if action == "force-step" else 0 if greedy_eog else 7
    assert f"committed={prompt_tokens} " in prefill_info
    assert f"committed={prompt_tokens + decode_steps} " in decode_info
    vectors = {phase: (output / "captures" / f"{tag}-{phase}.bin").read_bytes()
               for phase in ("prefill", "decode")}
    assert (vectors["prefill"] == vectors["decode"]) == greedy_eog
    return vectors, (prefill_info, decode_info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "current", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--baseline-evidence", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    for directory in ("logs", "captures"):
        (output / directory).mkdir(parents=True, exist_ok=True)
    result = {}
    for case in CASES:
        label = "-".join((*case[:3], "hook" if case[3] else case[4]))
        if args.baseline_evidence:
            before, obs_before = read_capture(args.baseline_evidence, f"baseline-{label}", case)
        else:
            before, obs_before = run(args.baseline.resolve(), output, f"baseline-{label}", case)
        after, obs_after = run(args.current.resolve(), output, f"current-{label}", case)
        vectors = {}
        for phase in ("prefill", "decode"):
            a, b = before[phase], after[phase]
            assert len(a) == len(b) == 248320 * 4
            diff = sum(x != y for x, y in zip(a, b, strict=True))
            vectors[phase] = {
                "bytes": len(a), "different_bytes": diff,
                "before_sha256": hashlib.sha256(a).hexdigest(),
                "after_sha256": hashlib.sha256(b).hexdigest(),
            }
            if case[2] == "native" and not case[3] and case[4] == "capture":
                legacy = args.baseline / "experiments/009i5a/evidence/pre-change" / f"{case[0]}-{case[1]}-{phase}.bin"
                vectors[phase]["equals_009i5a_archive"] = b == legacy.read_bytes()
                assert vectors[phase]["equals_009i5a_archive"], (case, phase)
            assert diff == 0, (case, phase, diff)
        result[label] = {"before": obs_before, "after": obs_after, "vectors": vectors}
        (output / "model-captures.json").write_text(json.dumps(result, indent=2) + "\n")
        print(label, "both vectors identical", flush=True)


if __name__ == "__main__":
    main()
