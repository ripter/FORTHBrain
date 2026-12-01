#!/usr/bin/env python3
"""Compare pinned reference cached/uncached token IDs for the 007C chat fixture."""
import json
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "build/models/SmolLM2-135M-Instruct-Q4_0.gguf"
TOOL = ROOT / "build/llama-capture-tok-gen"
TEMP = "/private/var/folders/7q/gswjs6k54fx6y9pk9kj4vksm0000gn/T/opencode"


def call(*args):
    return subprocess.run([str(TOOL), *map(str, args)], check=True,
                          capture_output=True, text=True, timeout=60).stdout


def ids(output, prefix):
    return [int(s) for line in output.splitlines() if line.startswith(prefix)
            for s in line[len(prefix):].split(",") if s]


def main():
    with tempfile.TemporaryDirectory(prefix="008c-gen-", dir=TEMP) as td:
        p = Path(td)
        (p / "sys").write_text("You are a helpful AI assistant named SmolLM, trained by Hugging Face")
        (p / "user").write_text("What is the capital of France?")
        prompt = ids(call("--chat", MODEL, p / "sys", p / "user", 1), "CHAT_IDS=")
        cached = ids(call("--gen", MODEL, 1, 24, 0, "-", *prompt), "GEN_IDS=")
        uncached = ids(call("--gen", MODEL, 1, 24, 1, "-", *prompt), "GEN_IDS=")
        assert len(cached) == len(uncached) == 24
        prefix = next((i for i, (x, y) in enumerate(zip(cached, uncached)) if x != y), 24)
        matches = sum(x == y for x, y in zip(cached, uncached))
        result = {
            "fixture": "chat_france_capital",
            "model": "SmolLM2-135M-Instruct-Q4_0.gguf",
            "reference_threads": 1,
            "reference_cached_ids": cached,
            "reference_uncached_ids": uncached,
            "matching_prefix": prefix,
            "matching_positions": matches,
            "mismatch_positions_zero_based": [i for i, (a, b) in enumerate(zip(cached, uncached)) if a != b],
            "forth_comparison_basis": "Existing targeted test independently asserts Forth cached IDs equal reference uncached IDs on this fixture.",
            "note": "A 19-token matching prefix is not the same as 19 matching positions; later positions may match.",
        }
        assert prefix == 19
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
