#!/usr/bin/env python3
"""R003.G.2A — verify model identities for whole-model qualification."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EV = EXP / "evidence"
MODELS = {
    "27b": {
        "path": Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf",
        "expected_size": 31457991680,
        "expected_sha256": "af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377",
    },
    "08b": {
        "path": Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf",
        "expected_size": None,
        "expected_sha256": None,
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main() -> int:
    EV.mkdir(parents=True, exist_ok=True)
    out = {}
    ok = True
    for tag, info in MODELS.items():
        p = info["path"]
        size = p.stat().st_size
        sha = sha256_file(p)
        size_ok = info["expected_size"] is None or size == info["expected_size"]
        sha_ok = info["expected_sha256"] is None or sha == info["expected_sha256"]
        magic = p.open("rb").read(4)
        out[tag] = {
            "path": str(p),
            "size": size,
            "sha256": sha,
            "gguf_magic": magic.decode("latin1"),
            "expected_size": info["expected_size"],
            "expected_sha256": info["expected_sha256"],
            "size_ok": bool(size_ok),
            "sha256_ok": bool(sha_ok),
        }
        ok = ok and size_ok and sha_ok and magic == b"GGUF"
    doc = {"models": out, "all_ok": bool(ok)}
    (EV / "model-identity.json").write_text(json.dumps(doc, indent=2) + "\n")
    print(json.dumps(doc, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
